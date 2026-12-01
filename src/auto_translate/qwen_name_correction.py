"""Conservative Qwen post-ASR name correction, with no decoder prompts."""
from __future__ import annotations

import logging
import re
from collections import deque

from .glossary import Glossary
from .stream_context import StreamContext

log = logging.getLogger(__name__)

# Small, auditable phonetic confusion list. Never fuzzy-replace arbitrary
# words (e.g. ラプター, ボタン, ルナ, or 水星 can be legitimate speech).
# (misheard form, intended short form, canonical glossary talent)
_RULES = (
    ("ベコラ", "ペコラ", "兎田ぺこら"),
    ("ススバル", "スバル", "大空スバル"),
    ("フプキ", "フブキ", "白上フブキ"),
    ("ラブラス", "ラプラス", "ラプラス・ダークネス"),
    ("イオヒ", "イオフィ", "アイラニ・イオフィフティーン"),
)
_HONORIFIC = r"(?:ちゃん|さん|さま|様|先輩|せんぱい|くん|君)"
# Match whole katakana tokens only; preserve every surrounding character.
_TOKEN = r"[ァ-ヶー]"
_LOOKBACK_S = 15.0
_MAX_HISTORY = 8


def _pattern(word: str) -> re.Pattern:
    return re.compile(r"(?<!" + _TOKEN + r")" + re.escape(word) + r"(?!" + _TOKEN + r")")


class QwenNameCorrection:
    """Correct only bounded name-like tokens with independent evidence.

    Metadata supplies candidate identities, not acoustic evidence. Require
    an honorific with cast or recent exact evidence, or two independent
    recent exact mentions. Corrections themselves never seed history.
    """

    def __init__(self, glossary: Glossary, stream: StreamContext):
        self._cast = frozenset(name for name in (stream.host, *stream.cast)
                               if name in glossary.talents)
        # Existing defaults are retained for old/in-memory glossaries. Curated
        # glossary mappings may extend them; never generate fuzzy substitutions
        # from similar readings alone.
        mappings = {bad: (good, canonical) for bad, good, canonical in
                    (*_RULES, *getattr(glossary, "qwen_name_confusions", ()))
                    if canonical in glossary.talents}
        self._rules = tuple((bad, good, canonical, _pattern(bad), _pattern(good))
                            for bad, (good, canonical) in mappings.items())
        self._history: deque[tuple[float, frozenset[str]]] = deque(maxlen=_MAX_HISTORY)

    def reset(self) -> None:
        self._history.clear()

    def apply(self, text: str, end_s: float, *, vad_confidence: float | None,
              probe: bool = False) -> str:
        if probe or vad_confidence is None or not vad_confidence >= 0.55:
            return text

        if self._history and end_s < self._history[-1][0]:
            self.reset()
        while self._history and end_s - self._history[0][0] > _LOOKBACK_S:
            self._history.popleft()

        raw = text
        # Full canonical names and honorific-qualified short spellings in raw
        # accepted speech can corroborate subsequent cues, even outside the
        # limited metadata cast. Unqualified short/common words cannot.
        exact = {canonical for _, _, canonical, _, good_pattern in self._rules
                 if canonical in raw or any(
                     re.match(_HONORIFIC, raw[m.end():])
                     for m in good_pattern.finditer(raw))}
        counts = {canonical: sum(canonical in names for _, names in self._history)
                  for _, _, canonical, _, _ in self._rules}
        for bad, good, canonical, pattern, _ in self._rules:
            # Require either independent nearby exact evidence or metadata
            # scope plus an explicit name suffix. Never rewrite an arbitrary
            # unqualified word merely because a talent is in the cast.
            def substitute(match: re.Match) -> str:
                honorific = bool(re.match(_HONORIFIC, text[match.end():]))
                confirmed = counts[canonical] >= 2
                if not ((honorific and (canonical in self._cast or counts[canonical] >= 1))
                        or confirmed):
                    return match.group()
                log.info("Qwen post-ASR name correction: %s -> %s (%s)", bad, good, canonical)
                return good
            text = pattern.sub(substitute, text)
        self._history.append((end_s, frozenset(exact)))
        return text
