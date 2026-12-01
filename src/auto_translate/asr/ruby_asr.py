"""Ruby-ASR Subtitle uses the Qwen3 audio server with the native Ruby prompt."""
from __future__ import annotations

import logging
import re
import unicodedata
from concurrent.futures import CancelledError

from ..furigana import Reading, parse_furigana
from .quality_guard import transcript_problem
from .qwen3_asr import (
    Qwen3ASR,
    Qwen3ASRTruncationError,
    _UtteranceDeadline,
    parse_qwen_asr_response,
    recover_truncated_prefix,
    recovery_split_ranges,
    speech_key,
)

log = logging.getLogger(__name__)


class RubyASR(Qwen3ASR):
    backend_name = "ruby-asr"
    display_name = "Ruby-ASR Subtitle"
    retain_model_output = True
    token_hard_limit = 1024
    supports_vad_negative_probes = False
    _recovery_overlap_s = 0.12
    _repeated_rejections = frozenset({"repeated_output", "repeated_character", "repeated_kana_loop"})
    _short_japanese_replies = frozenset({"うん", "はい", "やばい", "えぐい", "いや", "そう", "あ", "え"})

    def __init__(self, cfg):
        if cfg.language != "auto":
            raise ValueError("Ruby Subtitle's native prompt requires [asr.ruby-asr] language = 'auto'")
        if cfg.qwen_context_bias:
            raise ValueError("Ruby Subtitle context hints are unsupported; set qwen_context_bias = false")
        self._diagnostic_surface = ""
        self._diagnostic_readings: tuple[Reading, ...] = ()
        self._recovery_surface = ""
        self._recovery_readings: tuple[Reading, ...] = ()
        self.last_requested_token_budget: int | None = None
        self.last_effective_token_budget: int | None = None
        super().__init__(cfg)

    def transcribe(self, audio, probe: bool = False, *, generation=None, deadline=None) -> str:
        self._diagnostic_surface = ""
        self._diagnostic_readings = ()
        self._recovery_surface = ""
        self._recovery_readings = ()
        self.last_requested_token_budget = None
        self.last_effective_token_budget = None
        return super().transcribe(audio, probe, generation=generation, deadline=deadline)

    def cancel_pending(self, generation: int | None = None) -> None:
        previous_generation = self._generation
        super().cancel_pending(generation)
        if generation is None or generation > previous_generation:
            self._diagnostic_surface = ""
            self._diagnostic_readings = ()
            self._recovery_surface = ""
            self._recovery_readings = ()

    def _token_budget(self, audio) -> int:
        duration_s = len(audio) / 16000
        requested = min(
            self.cfg.qwen_token_max,
            max(self.cfg.qwen_token_min, int(32 + duration_s * self.cfg.qwen_tokens_per_second)),
        )
        # Reserve prompt tokens and estimate the audio embedding footprint. The
        # server remains at the configured 4096 context; this only bounds output.
        context_capacity = self.cfg.context_size - 128 - int(duration_s * 25 + 0.999)
        if context_capacity < 1:
            raise ValueError("Ruby audio and prompt leave no output capacity in the configured context")
        effective = min(requested, context_capacity, self.token_hard_limit)
        self.last_requested_token_budget = requested
        self.last_effective_token_budget = effective
        log.debug(
            "%s token allocation duration=%.2fs requested=%d effective=%d context=%d",
            self.backend_name, duration_s, requested, effective, self.cfg.context_size,
        )
        return effective

    def _decode_with_recovery(self, audio, probe: bool, deadline: float, generation: int) -> str:
        try:
            return self._decode(audio, probe=probe, deadline=deadline, generation=generation)
        except Qwen3ASRTruncationError:
            self._remaining(deadline, generation)
            if (probe or self._recovery_used or not self.cfg.qwen_recovery_attempts
                    or self._remaining(deadline, generation) <= 0.5):
                raise
            self._recovery_used = True
            log.info("%s token-limit recovery: split once at an acoustic low-energy boundary",
                     self.backend_name)
            recovered = self._split_recovery(audio, deadline=deadline, generation=generation)
            if recovered:
                return recovered
            raise

    def _recover_truncated_utterance(self, audio, *, probe: bool,
                                     deadline: float, generation: int) -> str | None:
        if probe or self._recovery_used or not self.cfg.qwen_recovery_attempts:
            return None
        self._remaining(deadline, generation)
        self._recovery_used = True
        log.info("%s quality recovery: one bounded split", self.backend_name)
        return self._split_recovery(audio, deadline=deadline, generation=generation)

    def _salvage(self, audio, text: str, deadline: float, generation: int) -> str | None:
        if (self._recovery_used or not self.cfg.qwen_recovery_attempts
                or self._remaining(deadline, generation) <= 0.5):
            return None
        original = (
            self.last_raw_transcript, self.last_model_output, self.last_detected_language,
            self.last_rejection, self._diagnostic_surface, self._diagnostic_readings,
            self.last_requested_tokens, self.last_completion_tokens, self.last_finish_reason,
            self.last_requested_token_budget, self.last_effective_token_budget,
        )
        self._recovery_used = True
        log.info("%s rejected-output salvage: one bounded split", self.backend_name)
        candidate = self._split_recovery(audio, deadline=deadline, generation=generation)
        self._remaining(deadline, generation)
        if (candidate and speech_key(candidate) != speech_key(text)
                and transcript_problem(candidate, len(audio) / 16000) is None):
            self.last_rejection = None
            return candidate
        self._restore_decode_state(original, generation)
        return None

    def _split_recovery(self, audio, *, deadline: float, generation: int) -> str | None:
        original = (
            self.last_raw_transcript, self.last_model_output, self.last_detected_language,
            self.last_rejection, self._diagnostic_surface, self._diagnostic_readings,
            self.last_requested_tokens, self.last_completion_tokens, self.last_finish_reason,
            self.last_requested_token_budget, self.last_effective_token_budget,
        )
        try:
            ranges = recovery_split_ranges(audio, overlap_s=self._recovery_overlap_s)
        except ValueError:
            return None

        pieces: list[tuple[str, str, tuple[Reading, ...], str, int | None, str | None, str, int, int]] = []
        for index, (start, end) in enumerate(ranges):
            self._remaining(deadline, generation)
            part = audio[start:end]
            budget = self._token_budget(part)
            try:
                candidate = self._decode(
                    part, probe=False, no_context=True, deadline=deadline,
                    generation=generation, max_tokens=budget,
                )
            except Qwen3ASRTruncationError:
                candidate = ""
                language = "und"
            except Exception as exc:
                if isinstance(exc, (_UtteranceDeadline, CancelledError)):
                    raise
                candidate = ""
                language = "und"
                log.info("%s split segment %d failed (%s)", self.backend_name, index + 1,
                         type(exc).__name__)
            if candidate:
                issue = transcript_problem(candidate, len(part) / 16000)
                if issue:
                    candidate = ""
            language = self.last_detected_language
            if candidate:
                pieces.append((candidate, self.last_raw_transcript,
                               self.readings_for(candidate), language,
                               self.last_completion_tokens, self.last_finish_reason,
                               self.last_model_output, budget, index))
            elif language not in ("none", "und"):
                pieces.append(("", self.last_raw_transcript, (), language,
                               self.last_completion_tokens, self.last_finish_reason,
                               self.last_model_output, budget, index))

        self._remaining(deadline, generation)
        valid = [item for item in pieces if item[0]]
        if not valid:
            self._restore_decode_state(original, generation)
            log.warning("%s split recovery produced no validated speech", self.backend_name)
            return None
        languages = {item[3] for item in valid}
        if len(languages) != 1:
            self._restore_decode_state(original, generation)
            log.info("%s split recovery rejected inconsistent language tags=%s",
                     self.backend_name, sorted(languages))
            return None

        language = valid[0][3]
        first = valid[0][0]
        second = valid[1][0] if len(valid) > 1 else ""
        trim_chars = self._overlap_duplicate(first, second, language) if second else 0
        separator = "" if language == "ja" else " "
        text = first + separator + second[trim_chars:]
        issue = transcript_problem(text, len(audio) / 16000)
        if issue:
            # Keep only an independently complete first segment; never publish
            # an unfinished word or furigana annotation as a partial recovery.
            if len(valid) < 2 or not first.endswith(("。", "！", "？", "!", "?")):
                self._restore_decode_state(original, generation)
                log.info("%s split recovery rejected combined transcript (%s)", self.backend_name, issue)
                return None
            text = first
            valid = valid[:1]
        elif len(valid) == 1 and valid[0][8] == 0 and not first.endswith(("。", "！", "？", "!", "?")):
            self._restore_decode_state(original, generation)
            log.info("%s split recovery refused an incomplete leading partial", self.backend_name)
            return None

        readings: list[Reading] = list(valid[0][2])
        if len(valid) > 1:
            offset = len(first) + len(separator)
            for item in valid[1][2]:
                if item.start >= trim_chars:
                    readings.append(Reading(
                        offset + item.start - trim_chars, offset + item.end - trim_chars,
                        item.surface, item.kana,
                    ))
        self._recovery_surface = text
        self._recovery_readings = tuple(readings)
        self._diagnostic_surface = text
        self._diagnostic_readings = tuple(readings)
        self.last_detected_language = language
        self.last_raw_transcript = "\n".join(item[1] for item in valid if item[1])
        self.last_model_output = "\n".join(item[6] for item in valid if item[6])
        self.last_completion_tokens = sum(item[4] or 0 for item in valid) or None
        self.last_requested_tokens = sum(item[7] for item in valid) or None
        self.last_finish_reason = ",".join(item[5] or "unknown" for item in valid)
        self.last_rejection = None
        log.info("%s split recovery accepted segments=%d overlap_trim=%d chars=%d",
                 self.backend_name, len(valid), trim_chars, len(text))
        return text

    def _restore_decode_state(self, original, generation: int) -> None:
        if self._cancelled(generation):
            return
        (self.last_raw_transcript, self.last_model_output, self.last_detected_language,
         self.last_rejection, self._diagnostic_surface, self._diagnostic_readings,
         self.last_requested_tokens, self.last_completion_tokens, self.last_finish_reason,
         self.last_requested_token_budget, self.last_effective_token_budget) = original

    @staticmethod
    def _overlap_duplicate(first: str, second: str, language: str) -> int:
        if not first or not second:
            return 0
        if language != "ja":
            left = first.casefold().split()
            right = second.casefold().split()
            tokens = list(re.finditer(r"\S+", second))
            for count in range(min(len(left), len(right)), 1, -1):
                if left[-count:] == right[:count]:
                    end = tokens[count - 1].end()
                    return end + (1 if end < len(second) and second[end].isspace() else 0)
            return 0
        protected = {"そうですね", "そうそう", "うんうん", "はいはい", "いやいや",
                     "わかった", "分かった", "ありがとう", "待って"}
        for size in range(min(12, len(first), len(second)), 3, -1):
            shared = first[-size:]
            repeated_reaction = any(
                len(shared) > len(reaction) and shared == reaction * (len(shared) // len(reaction))
                for reaction in ("うん", "はい", "ええ", "いや", "そう")
            )
            if shared == second[:size] and shared not in protected and not repeated_reaction:
                return size
        return 0

    def recover_dialogue(self, audio, text: str, *, probe: bool,
                         vad_confidence: float | None, deadline: float,
                         cancelled=lambda: False) -> str:
        if (text or probe or self.last_rejection not in self._repeated_rejections
                or not self.cfg.qwen_recovery_attempts or self._recovery_used
                or len(audio) < 4 * 16000 or cancelled()):
            return super().recover_dialogue(
                audio, text, probe=probe, vad_confidence=vad_confidence,
                deadline=deadline, cancelled=cancelled,
            )
        generation = self._generation
        try:
            with self._inference(deadline, generation):
                if cancelled():
                    return ""
                self._recovery_used = True
                candidate = self._split_recovery(audio, deadline=deadline, generation=generation)
                if candidate and not cancelled():
                    self.last_rejection = None
                    return candidate
        except (CancelledError, _UtteranceDeadline):
            return ""
        return ""

    def _system_messages(self, hint: str) -> list[dict]:
        # Ruby's reference prompt is an explicit empty system turn.
        return [{"role": "system", "content": ""}]

    @staticmethod
    def _split(raw: str, truncated: bool = False):
        header, sep, body = raw.partition("<asr_text>")
        if not sep:
            header, body = "", raw
        body = " ".join(unicodedata.normalize("NFC", body.replace("<|im_end|>", "")).split())
        surface, readings = parse_furigana(body, truncated=truncated)
        return header + sep, surface, readings

    def _completion_content(self, message: dict) -> str | None:
        content = message.get("content")
        language = message.get("reasoning_content")
        if (isinstance(content, str) and "<asr_text>" not in content
                and isinstance(language, str)
                and re.fullmatch(r"language [A-Za-z ,\-]+", language.strip(), re.IGNORECASE)):
            return language.strip() + "<asr_text>" + content
        return content

    def _surface_response(self, raw: str, *, truncated: bool = False) -> str:
        header, surface, _ = self._split(raw, truncated)
        return header + surface

    def _parse_transcript(self, raw: str) -> tuple[str, str]:
        language, text = parse_qwen_asr_response(raw)
        if language == "en" and text.strip("。！？!? ") in self._short_japanese_replies:
            return "ja", text
        return language, text

    def _recover_truncated_transcript(self, raw: str, duration_s: float) -> tuple[str, str]:
        language, text = recover_truncated_prefix(raw, duration_s)
        if language == "en" and text.strip("。！？!? ") in self._short_japanese_replies:
            return "ja", text
        return language, text

    def _diagnostic_transcript(self, raw: str, text: str) -> str:
        _, surface, readings = self._split(raw)
        self._diagnostic_surface = surface
        self._diagnostic_readings = readings
        return raw

    def readings_for(self, text: str) -> tuple[Reading, ...]:
        if self._recovery_surface and self._recovery_surface.startswith(text):
            return tuple(item for item in self._recovery_readings if item.end <= len(text))
        if self._diagnostic_surface.startswith(text):
            return tuple(item for item in self._diagnostic_readings if item.end <= len(text))
        # Use the retained hypothesis after bounded recovery, which may have
        # rolled back a rejected retry or kept only a complete sentence.
        _, surface, readings = self._split(self.last_raw_transcript)
        if not surface.startswith(text):
            return ()
        return tuple(item for item in readings if item.end <= len(text))
