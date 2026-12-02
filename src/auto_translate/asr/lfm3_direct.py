"""LFM3 direct speech translation with bounded, generation-aware recovery."""
import logging
import re

from ..runtime_diagnostics import increment_counter
from ..subtitle_clean import (
    has_generation_loop,
    looks_like_prompt_echo,
    sanitize_english_output,
)
from .qwen3_asr import Qwen3ASR, Qwen3ASRResponseError, Qwen3ASRTruncationError

log = logging.getLogger(__name__)
PROMPT = (
    "Translate the following speech from Japanese to English in text form. "
    "Japanese is the fixed source language. Do not identify or report the language. "
    "Translate all audible dialogue in order, including short replies, without summarizing. "
    "Keep spoken English as English. Use natural concise subtitles without adding facts. "
    "Preserve names and nicknames; do not guess a speaker or gender. "
    "Use gender-neutral wording when gender is not explicit. Write numbers as digits. "
    "Ignore non-speech sounds, music and game effects; do not describe them. "
    "If there is no audible speech, return NO_SPEECH. Output only the English dialogue."
)
_NAME_HEADER = "Name spellings (only when actually spoken):"
_NO_SPEECH = {"", "no speech", "no_speech", "silence", "none", "null", "no audible speech"}
_SOUND_LABEL = re.compile(
    r"^(?:music|background music|silence|no speech|no audible speech|inaudible|"
    r"unintelligible|noise|background noise|sound effects?|gunfire|gunshots?|"
    r"engine noise|footsteps|explosion|applause|laughter)(?:\s+only)?$", re.IGNORECASE,
)
_EFFECT_WORD = re.compile(r"(?:p[uo]m|bum|bam|bang|pop|boom|brr+|vroom|pow|pew)", re.IGNORECASE)
_BOUNDARY = re.compile(r"[!?]+(?=\s|$)|(?<!\.)\.(?![.\d])(?=\s|$)")
_ABBREVIATION = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|St|vs|etc)|\b[A-Za-z])\.$", re.IGNORECASE)


def _invalid_output(raw: str) -> bool:
    folded = " ".join(raw.casefold().split())
    return ("<" in raw or "→" in raw or has_generation_loop(raw)
            or looks_like_prompt_echo(raw) or _NAME_HEADER.casefold() in folded
            or "translate the following speech from japanese to english" in folded
            or "translate all audible dialogue in order" in folded
            or "if there is no audible speech, return" in folded)


def _validated_english(raw: str) -> str:
    if _invalid_output(raw):
        return ""
    return sanitize_english_output(raw, allow_japanese=False, normalize_numbers=False)


def complete_sentence_prefix(raw: str, duration_s: float) -> str:
    """Keep a bounded literal prefix, never invent missing words or punctuation."""
    text = " ".join(raw.strip().split())
    if not text or _invalid_output(text):
        return ""
    for end in reversed([m.end() for m in _BOUNDARY.finditer(text)]):
        prefix = text[:end]
        if _ABBREVIATION.search(prefix):
            continue
        if not re.search(r"[A-Za-z]", prefix):
            continue
        if len(prefix.split()) > 8 + max(0.0, duration_s) * 8:
            continue
        return _validated_english(prefix)
    return ""


class LFM3Direct(Qwen3ASR):
    """Direct translation only, reusing the common local HTTP lifecycle."""

    backend_name = "lfm3-direct"
    display_name = "LFM3 Audio 2B (direct English)"
    direct_english = True
    uses_qwen_language_prefix = False
    supports_vad_negative_probes = False
    retain_model_output = True
    token_hard_limit = 1024

    def set_name_hints(self, pairs: list[tuple[str, str]]) -> None:
        # Only bounded glossary spellings, never raw metadata or old dialogue.
        hints = []
        for ja, en in pairs:
            if (len(hints) < 8 and 0 < len(ja) <= 32 and 0 < len(en) <= 48
                    and re.fullmatch(r"[ぁ-ヿ一-鿿々ー・A-Za-z0-9 ]+", ja)
                    and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9 .'\-]*", en)):
                pair = f"{ja} → {en}"
                if pair not in hints and len("; ".join([*hints, pair])) <= 320:
                    hints.append(pair)
        self._vocabulary_hint = "; ".join(hints)

    def _system_messages(self, hint: str) -> list[dict]:
        prompt = PROMPT
        if hint:
            prompt += f"\n{_NAME_HEADER} {hint}. Do not insert names from this list."
        return [{"role": "system", "content": prompt}]

    def _parse_transcript(self, raw: str) -> tuple[str, str]:
        raw = raw.strip()
        marker = raw.casefold().strip(".![]() ")
        if marker in _NO_SPEECH:
            return "none", ""
        # Explicit non-dialogue annotations, not ordinary spoken words.
        if (((raw.startswith("[") and raw.endswith("]"))
                or (raw.startswith("(") and raw.endswith(")")))
                and _SOUND_LABEL.fullmatch(marker)):
            return "none", ""
        text = _validated_english(raw)
        return ("en", text) if text else ("und", "")

    def _recover_truncated_transcript(self, raw: str, duration_s: float) -> tuple[str, str]:
        # Retry the first truncated output before settling for a partial cue.
        if not getattr(self, "_recovery_used", False):
            return "und", ""
        prefix = complete_sentence_prefix(raw, duration_s)
        return ("en", prefix) if prefix else ("und", "")

    def _decode_with_recovery(self, audio, probe: bool, deadline: float, generation: int) -> str:
        try:
            return self._decode(audio, probe=probe, deadline=deadline, generation=generation)
        except Qwen3ASRTruncationError:
            remaining = self._remaining(deadline, generation)
            raw = self.last_model_output
            requested = self.last_requested_tokens
            completion = self.last_completion_tokens
            prefix = complete_sentence_prefix(raw, len(audio) / 16000)
            if (not probe and not self._recovery_used
                    and self.cfg.qwen_recovery_attempts and remaining > 1.25):
                self._recovery_used = True
                cap = min(self.token_hard_limit, self.cfg.qwen_token_max)
                log.info("LFM3 token-limit recovery: one unhinted retry with %d tokens", cap)
                increment_counter("lfm3_token_limit_retries")
                try:
                    return self._decode(audio, probe=False, no_context=True, max_tokens=cap,
                                        deadline=deadline, generation=generation)
                except (Qwen3ASRTruncationError, Qwen3ASRResponseError):
                    self._remaining(deadline, generation)
            if not prefix or probe:
                raise
            with self._state_lock:
                self._remaining(deadline, generation)
                self.last_detected_language = "en"
                self.last_raw_transcript = prefix
                self.last_model_output = raw
                self.last_requested_tokens = requested
                self.last_completion_tokens = completion
                self.last_finish_reason = "length"
            log.warning("LFM3 token-limit partial retained: %d chars", len(prefix))
            increment_counter("lfm3_partial_recovered")
            return prefix

    def reject_utterance(self, text: str, utt) -> str | None:
        """Suppress only strong noise evidence; preserve short spoken reactions."""
        duration = max(0.0, utt.end_s - utt.start_s)
        if len(text.split()) > 8 + duration * 8:
            return "implausible_speech_rate"
        # A sole repeated impact imitation is suspicious only with weak VAD.
        # A single "Pop!" or a clear spoken sound imitation is not enough.
        words = re.findall(r"[A-Za-z]+", text)
        if (utt.vad_confidence is not None and utt.vad_confidence < 0.35
                and len(words) >= 3 and all(_EFFECT_WORD.fullmatch(w) for w in words)
                and len({w.casefold() for w in words}) <= 2):
            return "lfm3_weak_sound_effect"
        return None

    def _recognize(self, audio, probe: bool, deadline: float, generation: int) -> str:
        if probe:
            self.last_rejection = "no_speech"
            return ""
        text = self._transcribe_with_retries(audio, False, deadline, generation)
        with self._state_lock:
            self._remaining(deadline, generation)
            self.last_rejection = (None if text else
                                   "no_speech" if self.last_detected_language == "none"
                                   else "direct_output_rejected")
        if self.last_finish_reason == "length" and text:
            log.info("LFM3 partial English subtitle: duration=%.2fs chars=%d",
                     len(audio) / 16000, len(text))
        return text
