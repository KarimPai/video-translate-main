"""Japanese Haas ASR served by an owned speech.cpp HTTP server.

Haas is a Japanese-only FastConformer model. Audio is sent as WAV to the
OpenAI-compatible ``/v1/audio/transcriptions`` endpoint. No language tagging
is needed — Haas transcribes only Japanese.
"""
from __future__ import annotations

import io
import logging
import re
import threading
import time
import unicodedata
import wave
from collections import deque
from itertools import pairwise
from pathlib import Path

import httpx
import numpy as np

from ..config import AsrConfig
from ..runtime_diagnostics import update_metrics
from ..speech_server import (
    SpeechCppServer,
    SpeechServerError,
    resolve_speech_executable,
)
from ..text_filter import trim_repetition_tail
from ..windows_subprocess import check_running
from .context_echo import speech_key
from .quality_guard import transcript_problem

log = logging.getLogger(__name__)

_JAPANESE_SCRIPT = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")

# Haas is Japanese-only, yet engine revs can elicit short English noise
# words such as "ugh yeah", "phew", or elongated "yeaaah". These standalone
# phonetic guesses are not Japanese subtitles. Preserve mixed Japanese text.
_ENGINE_REV_LATIN = re.compile(
    r"(?:ye+a+h+|ye+a+|ya+h+|u+g+h+|u+h+|p+h+e+w+|w+h+e+w+|o+o+f+)",
    re.IGNORECASE,
)
# A standalone katakana cheer may be genuine speech. Use VAD evidence and
# repetition timing before rejecting it; do not blanket-ban イェー.
_ENGINE_REV_KATAKANA = re.compile(r"(?:イ[ェエ](?:ー{1,3}イ?|イ)){1,5}")


class HaasError(RuntimeError):
    """The Haas ASR server failed repeatedly; translation cannot continue."""


def wav_bytes(audio: np.ndarray, *, normalize: bool = True, max_gain: float = 2.5) -> bytes:
    """Convert float32 mono 16 kHz audio to WAV bytes."""
    value = np.asarray(audio, dtype=np.float32)
    if value.ndim != 1 or not np.isfinite(value).all():
        raise ValueError("ASR requires finite mono float32 audio at 16000 Hz")
    value = np.clip(value, -1, 1)
    if normalize and value.size:
        power = value * value
        rms = float(np.sqrt(np.mean(power)))
        starts = np.arange(0, value.size, 160)
        frame_power = np.add.reduceat(power, starts) / np.minimum(160, value.size - starts)
        active_rms = float(np.sqrt(np.max(frame_power)))
        # Cap gain at 2.5× to avoid amplifying game engine noise into speech.
        # Require active_rms >= 0.006 (not 0.001) so that very quiet rumble is
        # not boosted.  Genuine Japanese speech typically has active_rms > 0.01.
        if active_rms >= 0.006 and rms < 0.02:
            gain = max(1.0, min(max_gain, 0.02 / rms, 0.95 / float(np.max(np.abs(value)))))
            value = value * gain
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(np.ascontiguousarray(value * 32767, dtype="<i2").tobytes())
    return buffer.getvalue()


def is_english_engine_interjection(text: str) -> bool:
    """Only whole-utterance engine-like interjections, never Japanese dialogue."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    normalized = re.sub(r"[!！?？.,。、…〜～\s]+", " ", normalized).strip()
    words = normalized.split()
    return bool(words) and len(words) <= 8 and all(
        _ENGINE_REV_LATIN.fullmatch(word) for word in words
    )


def is_katakana_engine_interjection(text: str) -> bool:
    """Uncertain standalone イェー-type output, not normal dialogue."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"[!！?？.,。、…〜～\s]+", "", normalized)
    return bool(normalized and _ENGINE_REV_KATAKANA.fullmatch(normalized))


def is_japanese_text(text: str) -> bool:
    """Check if text contains Japanese script characters."""
    return bool(_JAPANESE_SCRIPT.search(text))


# A clean decode this long after the last restart clears the restart budget.
_RESTART_STABLE_S = 120.0


def _acquire_until(lock: threading.Lock, deadline: float) -> bool:
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        if lock.acquire(timeout=min(remaining, 0.05)):
            return True


class HaasASR:
    """Japanese ASR via the owned speech.cpp HTTP server."""

    def __init__(self, cfg: AsrConfig, context: str = "") -> None:
        self.cfg = cfg
        # The speech.cpp Haas HTTP route accepts WAV only; context hints are unsupported.
        self.context = ""
        self.supports_context_biasing = False
        self._context_warning_logged = bool(context.strip())
        if self._context_warning_logged:
            log.warning("Haas ASR ignores configured context: speech.cpp has no verified Haas prompt support")
        self._recent: deque[str] = deque(maxlen=cfg.recent_context_lines)
        self._accepted_keys: deque[str] = deque(maxlen=32)
        self.last_match_score = 0.0
        self.last_raw_transcript = ""
        self.last_rejection: str | None = None
        self._state_lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._recovery_lock = threading.Lock()
        self._generation = 0
        self._closed = False
        self._failures = 0
        self._restarts = 0
        self.last_timing: dict | None = None
        self._recent_engine_interjections: deque[float] = deque(maxlen=8)

        # --speech-server / asr.speech_server_path overrides the shared server_path.
        executable = resolve_speech_executable(cfg.speech_server_path or cfg.server_path or None)
        device = "gpu" if cfg.cuda_device >= 0 else "cpu"
        log.info("Haas speech.cpp executable: %s", executable)

        model_name = cfg.model_path.strip() or "haas-ja-v1.0"
        if model_name.lower().endswith(".gguf"):
            checkpoint = Path(model_name).expanduser().resolve()
            if not checkpoint.is_file():
                raise HaasError(f"Configured Haas GGUF does not exist: {checkpoint}")
            model_name = str(checkpoint)
        focus_path = None
        if cfg.haas_focus_voice_path:
            focus_path = Path(cfg.haas_focus_voice_path).expanduser().resolve()
            if not focus_path.is_file() or focus_path.suffix.casefold() not in (".wav", ".gguf"):
                raise HaasError(f"Haas focus voice needs an existing WAV/GGUF: {focus_path}")
        self.server = SpeechCppServer(
            model_name=model_name,
            executable=executable,
            device=device,
            threads=cfg.threads,
            startup_timeout_s=cfg.startup_timeout_s,
        )
        self.server.keywords = tuple(cfg.haas_keywords)
        self.server.noise_reduction = cfg.haas_noise_reduction
        self.server.transcript_mode = cfg.haas_transcript_mode
        self.server.chunk_size_ms = cfg.haas_chunk_size_ms
        self.server.right_context_ms = cfg.haas_right_context_ms
        self.server.focus_voice_path = focus_path
        try:
            self.server.start()
            # Warmup with silent audio to reserve encoder workspace (reduced for faster startup)
            warmup_s = 2.0
            self.server.transcribe(
                wav_bytes(np.zeros(int(16000 * warmup_s), np.float32)),
                timeout=cfg.startup_timeout_s,
            )
            check_running()
        except BaseException:
            self.close()
            raise
        update_metrics(workers={"asr": f"ready ({Path(model_name).name})"})
        log.info("Haas %s ready (pid=%s, device=%s, keywords=%d, enhancement=%s)",
                 model_name, self.server.process.pid, device, len(cfg.haas_keywords),
                 cfg.haas_noise_reduction or "off")

    def set_context(self, context: str) -> None:
        """Explicitly report unsupported context hints instead of pretending to apply them."""
        with self._state_lock:
            if context.strip() and not self._context_warning_logged:
                self._context_warning_logged = True
                log.warning("Haas ASR name/context hints are unsupported by this speech.cpp endpoint")

    def cancel_pending(self) -> None:
        with self._state_lock:
            self._generation += 1
            self.last_raw_transcript = ""
            self._recent.clear()
            self._accepted_keys.clear()
            self._recent_engine_interjections.clear()

    def remember(self, text: str) -> None:
        """Bias the next decode toward continuity with recently accepted speech."""
        with self._state_lock:
            self._recent.append(text[-120:])
            self._accepted_keys.append(speech_key(text))

    def forget(self) -> None:
        with self._state_lock:
            self._recent.clear()
            self._accepted_keys.clear()
            self._recent_engine_interjections.clear()

    def reject_utterance(self, text: str, utt) -> str | None:
        """Acoustic-context gate for Haas's engine-rev-as-'yeah' false positives.

        Haas lacks calibrated word confidence: a text-only classifier cannot
        identify engine audio. Never suppress an ordinary Japanese sentence;
        reject only short isolated cheer-like hypotheses when evidence is
        speculative or when they recur abnormally within a few seconds.
        """
        if is_english_engine_interjection(text):
            return "haas_non_japanese_engine_interjection"
        if not is_katakana_engine_interjection(text):
            return None
        if utt.probe or (utt.vad_confidence is not None
                         and utt.vad_confidence < 0.65):
            return "haas_weak_katakana_interjection"
        now = float(utt.start_s)
        with self._state_lock:
            recent = self._recent_engine_interjections
            # A reset/seek clears history. Also clear on backward timestamps.
            if recent and now < recent[-1]:
                recent.clear()
            while recent and now - recent[0] > 7.0:
                recent.popleft()
            repeated = bool(recent and now - recent[-1] <= 7.0)
            recent.append(now)
        if repeated:
            return "haas_repeated_engine_interjection"
        return None

    def transcribe(self, audio: np.ndarray, probe: bool = False, *,
                   deadline: float | None = None) -> str:
        return self._decode(audio, probe, self.cfg.response_timeout_s, deadline=deadline)

    def recover_context_echo(self, audio: np.ndarray, probe: bool, vad_confidence: float | None,
                             timeout: float, *, deadline: float | None = None) -> str:
        """Decode identical PCM without hints/history. Retain a spoken list if corroborated."""
        with self._state_lock:
            self.last_raw_transcript = ""
            self.last_rejection = None
        duration_s = len(audio) / 16000
        if not len(audio):
            return ""
        deadline = min(deadline, time.monotonic() + timeout) if deadline is not None else (
            time.monotonic() + timeout
        )
        if deadline <= time.monotonic() or not _acquire_until(self._inference_lock, deadline):
            self.last_rejection = "error"
            return ""
        try:
            wav = wav_bytes(audio, normalize=not probe)
            if self._closed:
                return ""
            if not self.server.alive():
                self._restart("server exited", deadline=deadline)
            try:
                text, timing = self.server.transcribe_with_timing(
                    wav, timeout=max(0.0, deadline - time.monotonic()),
                    **({"use_keywords": False} if self.cfg.haas_keywords else {}),
                )
            except (httpx.HTTPError, SpeechServerError, TimeoutError, ValueError) as exc:
                if self._closed:
                    return ""
                return self._failed(exc, deadline=deadline)
            if time.monotonic() >= deadline:
                self.last_rejection = "error"
                return ""
        finally:
            self._inference_lock.release()
        http_s = timing.get("http_request_s", 0.0)
        if http_s > 2.0:
            log.warning(
                "Haas stall (context echo): duration=%.1fs, http=%.3fs",
                duration_s, http_s
            )
            update_metrics(counters={"asr_stall_count": 1})
        text = " ".join(unicodedata.normalize("NFC", text).split())
        text = trim_repetition_tail("".join(c for c in text if unicodedata.category(c) != "Cc"))
        if not text:
            self.last_rejection = "no_speech"
            return ""
        if is_japanese_text(text):
            return text
        self.last_rejection = "not_japanese"
        return ""

    def recover_dialogue(self, audio: np.ndarray, text: str, *, probe: bool,
                         vad_confidence: float | None, deadline: float,
                         cancelled=lambda: False) -> str:
        """One bounded alternate decode pass on high-confidence VAD-positive audio.

        Never retry noise probes, language/quality/blocklist rejections or
        transport failures. Keep the original candidate if recovery is weak.
        """
        if (not self.cfg.haas_dialogue_recovery or probe or vad_confidence is None
                or vad_confidence < 0.65 or cancelled()):
            return text
        duration = len(audio) / 16000
        chars = len(_JAPANESE_SCRIPT.findall(text))
        empty = not text and self.last_rejection == "no_speech"
        sparse = bool(text and duration >= 6 and 0 < chars <= max(1, int(duration / 3)))
        if not (empty or sparse) or not 0.8 <= duration <= 20:
            return text
        end = min(deadline, time.monotonic() + 5.0)
        if end <= time.monotonic():
            return text
        original = (self.last_raw_transcript, self.last_rejection, self.last_timing)
        with self._state_lock:
            generation = self._generation
        # Balanced, nonoverlapping windows: avoid duplicate audio or unbounded
        # retries. For short failures change padding/normalization instead.
        parts = max(1, int(np.ceil(duration / 5.0)))
        boundaries = np.linspace(0, len(audio), parts + 1, dtype=int)
        candidates = []
        complete = True
        log.info("Dialogue recovery start: duration=%.2fs vad=%.3f reason=%s parts=%d",
                 duration, vad_confidence, "empty" if empty else "sparse", parts)
        for left, right in pairwise(boundaries):
            if cancelled() or time.monotonic() >= end or generation != self._generation:
                complete = False
                break
            chunk = audio[left:right]
            # Change the acoustic presentation without aggressive amplification.
            # Stronger gain is bounded and only applied to qualifying quiet speech.
            rms = float(np.sqrt(np.mean(chunk * chunk)))
            normalize = rms < 0.02
            if parts == 1:
                chunk = np.pad(chunk, (1600, 1600))
            result = self._decode(chunk, False, max(0.0, end - time.monotonic()),
                                  deadline=end, normalize=normalize, max_gain=4.0)
            log.info("Dialogue recovery part %.2f-%.2fs rms=%.5f chars=%d reason=%s",
                     left / 16000, right / 16000, rms,
                     len(_JAPANESE_SCRIPT.findall(result)), self.last_rejection)
            if result and is_japanese_text(result):
                candidates.append(result)
            if self.last_rejection == "error":
                complete = False
                break
        recovered = " ".join(candidates)
        recovered_chars = len(_JAPANESE_SCRIPT.findall(recovered))
        # Do not swap a valid original for a lone unrelated fragment merely
        # because it is longer. Multiple windows or retained original text
        # supply a conservative (not accuracy-verified) improvement signal.
        original_key = speech_key(text)
        recovered_key = speech_key(recovered)
        improved = (recovered_chars > 0 if empty else
                    recovered_chars >= max(chars + 3, chars * 2)
                    and (len(candidates) >= 2 or bool(original_key and original_key in recovered_key)))
        if (complete and improved and not cancelled()
                and generation == self._generation
                and not transcript_problem(recovered, duration)
                and not any(word in recovered for word in self.cfg.blocklist)):
            self.last_raw_transcript = recovered
            self.last_rejection = None
            log.info("Dialogue recovery accepted: original_chars=%d recovered_chars=%d",
                     chars, recovered_chars)
            return recovered
        if generation == self._generation:
            self.last_raw_transcript, self.last_rejection, self.last_timing = original
        log.info("Dialogue recovery retained original: original_chars=%d recovered_chars=%d",
                 chars, recovered_chars)
        return text

    def _decode(self, audio: np.ndarray, probe: bool, timeout: float,
                *, deadline: float | None = None, normalize: bool | None = None,
                max_gain: float = 2.5) -> str:
        deadline = min(deadline, time.monotonic() + timeout) if deadline is not None else (
            time.monotonic() + timeout
        )
        with self._state_lock:
            generation = self._generation
            self.last_raw_transcript = ""
            self.last_rejection = None
            self.last_match_score = 0.0
        duration_s = len(audio) / 16000
        if duration_s > 60:
            raise ValueError("ASR utterance exceeds 60 seconds; check VAD segmentation")
        if not len(audio):
            return ""
        prep_start = time.monotonic()
        if normalize is None:
            normalize = not probe and self.cfg.haas_normalize_audio
        wav = wav_bytes(audio, normalize=normalize, max_gain=max_gain)
        prep_time = time.monotonic() - prep_start
        started = time.monotonic()
        if not _acquire_until(self._inference_lock, deadline):
            self.last_rejection = "error"
            return ""
        try:
            if generation != self._generation or self._closed:
                return ""
            check_running()
            if not self.server.alive():
                self._restart("server exited", deadline=deadline)
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self.last_rejection = "error"
                    return ""
                text, timing = self.server.transcribe_with_timing(wav, timeout=remaining)
            except (httpx.HTTPError, SpeechServerError, TimeoutError, ValueError) as exc:
                if self._closed:
                    return ""
                return self._failed(exc, deadline=deadline)
            if time.monotonic() >= deadline:
                self.last_rejection = "error"
                return ""
        finally:
            self._inference_lock.release()
        self._failures = 0
        self._note_stable_decode()
        with self._state_lock:
            if generation != self._generation:
                return ""
            self.last_raw_transcript = text
        text = " ".join(unicodedata.normalize("NFC", text).split())
        text = trim_repetition_tail("".join(c for c in text if unicodedata.category(c) != "Cc"))

        problem = (("haas_non_japanese_engine_interjection"
                    if is_english_engine_interjection(text) else None)
                   or ("no_speech" if not text else None)
                   or ("truncated" if not text and duration_s > 0.5 else None)
                   or transcript_problem(text, duration_s)
                   or ("blocklist" if any(word in text for word in self.cfg.blocklist) else None))

        if problem:
            self.last_rejection = problem
            if self.cfg.haas_dialogue_recovery and problem == "no_speech":
                log.info("Dialogue empty decode: duration=%.2fs rms=%.5f peak=%.5f raw=%r",
                         duration_s, float(np.sqrt(np.mean(audio * audio))),
                         float(np.max(np.abs(audio))), self.last_raw_transcript[:160])
            log.debug("Discarding ASR output (%s): %s", problem, " ".join(text[:200].split()))
            return ""
        elapsed = time.monotonic() - started
        http_s = timing.get("http_request_s", 0.0)
        total_s = timing.get("total_s", 0.0)
        self.last_timing = timing
        if http_s > 2.0:
            log.warning(
                "Haas stall detected: duration=%.1fs, prep=%.3fs, http=%.3fs, total=%.3fs, rtf=%.2f",
                duration_s, prep_time, http_s, total_s, total_s / max(duration_s, 1e-3)
            )
            update_metrics(counters={"asr_stall_count": 1})
        update_metrics(
            stages={"asr_s": round(elapsed, 3), "asr_rtf": round(elapsed / max(duration_s, 1e-3), 3)},
            counters={"asr_http_total_s": round(http_s, 3)},
        )
        return text

    def _failed(self, exc: Exception, *, deadline: float | None = None) -> str:
        self.last_rejection = "error"
        log.warning("ASR request failed: %s", exc)
        if not self.server.alive():
            try:
                self._restart(str(exc), deadline=deadline)
            except (HaasError, SpeechServerError, TimeoutError) as restart_exc:
                log.warning("Haas recovery failed before deadline: %s", restart_exc)
        return ""

    def note_utterance_failure(self) -> None:
        """Count one exhausted utterance, not each request retry for it."""
        self._failures += 1
        if self._failures >= 3:
            raise HaasError("Haas-ja-v1.0 failed three consecutive utterances")

    def _note_stable_decode(self) -> None:
        """Forgive old restarts once the server has decoded cleanly for a while.

        The restart cap exists to stop a crash loop, not to make the third
        isolated crash hours into a stream fatal. A success only clears the
        counter when the last restart is at least _RESTART_STABLE_S old, so a
        server that dies right after each restart still hits the cap.
        """
        if self._restarts and (time.monotonic() - getattr(self, "_last_restart_at", 0.0)
                               >= _RESTART_STABLE_S):
            log.info("Haas-ja-v1.0 stable for %.0fs; restart counter reset (%d -> 0)",
                     _RESTART_STABLE_S, self._restarts)
            self._restarts = 0

    def _restart(self, reason: str, *, deadline: float | None = None) -> None:
        if deadline is None:
            deadline = time.monotonic() + self.cfg.startup_timeout_s + 6.0
        recovery_lock = getattr(self, "_recovery_lock", None)
        if recovery_lock is None:
            recovery_lock = self._recovery_lock = threading.Lock()
        if not _acquire_until(recovery_lock, deadline):
            raise TimeoutError("Haas recovery deadline expired while waiting for recovery lock")
        try:
            self._restart_locked(reason, deadline)
        finally:
            recovery_lock.release()

    def _restart_locked(self, reason: str, deadline: float) -> None:
        if self._restarts >= 2:
            raise HaasError(f"Haas-ja-v1.0 server stopped again ({reason}). {self.server.log_tail()}")
        self._restarts += 1
        self._last_restart_at = time.monotonic()
        log.warning("Restarting Haas-ja-v1.0 server (%s)", reason)
        update_metrics(workers={"asr": "restarting"})
        self.server.start(deadline=deadline)
        update_metrics(workers={"asr": "ready (Haas-ja-v1.0)"})

    def recover_stalled(self, deadline: float | None = None) -> bool:
        """Restart the owned server after the watchdog confirms a live stall."""
        with self._state_lock:
            self._generation += 1
        self._restart("watchdog detected stalled inference", deadline=deadline)
        return True

    def close(self) -> None:
        self._closed = True
        with self._state_lock:
            self._generation += 1
        server = getattr(self, "server", None)
        if server is not None:
            server.close()
