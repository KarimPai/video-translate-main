"""LFM3 speech-to-English adapter using the existing deadline-aware audio HTTP transport."""
from ..subtitle_clean import (
    has_generation_loop,
    looks_like_prompt_echo,
    sanitize_english_output,
)
from .qwen3_asr import Qwen3ASR

PROMPT = "Translate the following speech from Japanese to English in text form."


class LFM3Direct(Qwen3ASR):
    """Direct translation only; never sends a Qwen language header or runs Japanese recovery."""

    backend_name = "lfm3-direct"
    display_name = "LFM3 Audio 2B (direct English)"
    direct_english = True
    supports_vad_negative_probes = False
    retain_model_output = True
    token_hard_limit = 512

    def _system_messages(self, hint: str) -> list[dict]:
        return [{"role": "system", "content": PROMPT}]

    def _parse_transcript(self, raw: str) -> tuple[str, str]:
        raw = raw.strip()
        if raw.casefold().strip(".![]") in {"", "no speech", "silence", "none", "null"}:
            return "none", ""
        if "<" in raw or has_generation_loop(raw) or looks_like_prompt_echo(raw):
            return "und", ""
        text = sanitize_english_output(raw, allow_japanese=False, normalize_numbers=False)
        return ("en", text) if text else ("und", "")

    def _recover_truncated_transcript(self, raw: str, duration_s: float) -> tuple[str, str]:
        # Never display an incomplete or fabricated translation.
        return "und", ""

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
        return text
