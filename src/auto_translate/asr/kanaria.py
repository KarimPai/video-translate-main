"""Optional CPU-only Kanaria v1.0 RNN-T backend (official ONNX exports).

One greedy token per encoder frame, per-utterance predictor context, and
Kaldi features matching the model metadata. ONNX sessions are held warm.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np

from .quality_guard import transcript_problem

log = logging.getLogger(__name__)
RATE = 16000
FILES = ("encoder.q8.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")


class KanariaError(RuntimeError):
    pass


def _features(pcm: np.ndarray, knf) -> np.ndarray:
    # The release's recommended padding/fade and peak normalization.
    samples = np.pad(pcm.astype(np.float32, copy=False), (5120, 5120))
    region = samples[5120:-5120]
    fade = min(160, len(region) // 2)
    if fade:
        ramp = np.arange(fade, dtype=np.float32) / fade
        region[:fade] *= ramp
        region[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(region)))
    if peak > np.finfo(np.float32).eps:
        region *= 0.95 / peak
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = RATE
    opts.frame_opts.frame_length_ms = 25
    opts.frame_opts.frame_shift_ms = 10
    opts.frame_opts.dither = 0
    opts.frame_opts.snip_edges = False
    opts.frame_opts.window_type = "povey"
    opts.frame_opts.preemph_coeff = 0.97
    opts.mel_opts.num_bins = 80
    opts.mel_opts.low_freq = 20
    opts.mel_opts.high_freq = 7600
    bank = knf.OnlineFbank(opts)
    bank.accept_waveform(RATE, samples.tolist())
    bank.input_finished()
    return np.asarray([bank.get_frame(i) for i in range(bank.num_frames_ready)], dtype=np.float32)


class KanariaASR:
    supports_context_biasing = False

    def __init__(self, cfg):
        self.cfg = cfg
        self.last_raw_transcript = ""
        self.last_rejection = None
        self.last_match_score = 0.0
        self.last_timing = None
        self._lock = threading.Lock()
        self._active = None
        self._closed = False
        self._generation = 0
        root = Path(cfg.model_path).expanduser()
        if missing := [name for name in FILES if not (root / name).is_file()]:
            raise KanariaError(f"Missing Kanaria v1.0 files in {root}: {', '.join(missing)}")
        try:
            import kaldi_native_fbank as knf
            import onnxruntime as ort
        except ImportError as exc:
            raise KanariaError("Install the optional dependencies with uv sync --extra kanaria") from exc
        self._ort, self._knf = ort, knf
        try:
            self._tokens = {int(index): token for token, index in (
                line.rsplit(" ", 1)
                for line in (root / "tokens.txt").read_text(encoding="utf-8").splitlines()
            )}
            if len(self._tokens) != 5238 or 0 not in self._tokens:
                raise ValueError("Expected the Kanaria v1.0 vocabulary")
            sessions = []
            for filename, threads in zip(FILES[:3], (cfg.threads, 1, 1), strict=True):
                options = ort.SessionOptions()
                options.intra_op_num_threads = max(1, threads)
                options.inter_op_num_threads = 1
                options.add_session_config_entry("session.intra_op.allow_spinning", "0")
                sessions.append(ort.InferenceSession(str(root / filename), options,
                                                     providers=["CPUExecutionProvider"]))
            self._encoder, self._decoder, self._joiner = sessions
        except Exception as exc:
            raise KanariaError(f"Cannot initialize Kanaria v1.0: {exc}") from exc

    def cancel_pending(self):
        with self._lock:
            self._generation += 1
            if self._active is not None:
                self._active.terminate = True

    def recover_stalled(self, deadline=None):
        self.cancel_pending()
        return True

    def close(self):
        with self._lock:
            self._closed = True
        self.cancel_pending()

    def transcribe(self, audio, probe=False, *, deadline=None):
        self.last_raw_transcript = ""
        self.last_rejection = None
        self.last_timing = None
        if probe:
            self.last_rejection = "no_speech"
            return ""
        pcm = np.asarray(audio, dtype=np.float32)
        if (pcm.ndim != 1 or not 1440 <= len(pcm) <= 60 * RATE
                or not np.isfinite(pcm).all() or not pcm.any()):
            self.last_rejection = "no_speech"
            return ""
        started = time.monotonic()
        deadline = deadline if deadline is not None else started + self.cfg.response_timeout_s
        options = self._ort.RunOptions()
        with self._lock:
            if self._closed or self._active is not None or deadline <= started:
                self.last_rejection = "error"
                return ""
            generation = self._generation
            self._active = options

        def expire():
            options.terminate = True

        timer = threading.Timer(max(0.0, deadline - time.monotonic()), expire)
        timer.daemon = True
        timer.start()
        def valid():
            return not options.terminate and time.monotonic() < deadline

        try:
            features = _features(pcm, self._knf)
            if not valid():
                self.last_rejection = "error"
                return ""
            frames, lengths = self._encoder.run(
                ["encoder_out", "encoder_out_lens"],
                {"x": features[None], "x_lens": np.array([len(features)], dtype=np.int64)},
                options,
            )
            context = (-1, 0)
            cache = {}
            ids = []
            for frame in frames[0, :int(lengths[0])]:
                if not valid():
                    self.last_rejection = "error"
                    return ""
                if context not in cache:
                    cache[context] = self._decoder.run(
                        ["decoder_out"], {"y": np.array([context], dtype=np.int64)}, options
                    )[0]
                scores = self._joiner.run(
                    ["logit"], {"encoder_out": frame[None], "decoder_out": cache[context]}, options
                )[0]
                token = int(np.argmax(scores))
                if token:
                    ids.append(token)
                    context = (context[1], token)
            text = "".join(self._tokens[i] for i in ids).replace("▁", " ").strip()
            with self._lock:
                if generation != self._generation or self._closed or not valid():
                    self.last_rejection = "error"
                    return ""
                self.last_raw_transcript = text
            self.last_rejection = (("no_speech" if not text else transcript_problem(text, len(pcm) / RATE))
                                   or ("blocklist" if any(word in text for word in self.cfg.blocklist) else None))
            self.last_timing = {"total_s": time.monotonic() - started}
            return "" if self.last_rejection else text
        except Exception as exc:  # noqa: BLE001
            if valid():
                log.warning("Kanaria decode failed: %s", exc)
            self.last_rejection = "error"
            return ""
        finally:
            timer.cancel()
            with self._lock:
                if self._active is options:
                    self._active = None
