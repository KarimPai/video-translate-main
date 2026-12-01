"""Conservative Qwen post-ASR name correction, with no decoder prompts."""
from __future__ import annotations

import logging
import re
from collections import deque

from .furigana import Reading
from .glossary import Glossary, kana_key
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
_NAME_PARTICLES = re.compile(r"^(?:は|が|を|に|と|も|で|へ)")
_NAME_PREDICATE = re.compile(r"(?:いる|いた|座る|座ら|来る|来た|行く|行った|話す|言う|思う|する|した|なる|笑)")
_ARRIVAL = re.compile(r"(?:今(?:ちょうど)?|ちょうど)?(?:来た|きた|来てくれた|来てる|到着した|合流した|参加した|やってきた)$")
_NUMERIC_SUFFIX = re.compile(r"^(?:年間|年|月|日|円|万円|人|個|時|分|秒|cm|mm|kg|g|番|号|階|台)")
# Match whole katakana tokens only; preserve every surrounding character.
_TOKEN = r"[ァ-ヶー]"
_LOOKBACK_S = 15.0
_MAX_HISTORY = 8
_RUBY_TITLES = re.compile(r"^(?:所長|社長|店長|隊長)")
_RUBY_RAPTOR_CONFLICT = re.compile(r"恐竜|猛禽|鳥類|車種|フォード|戦闘機|F-22|ラプター(?:に乗|を運転|を買|を捕|を倒)")
_RUBY_PERSON_ACTION = re.compile(r"座りな|座って|座るわけ|座らない|リツイート|話して|喋って|呼んで")
_RUBY_NUMBER_CONTEXT = re.compile(r"番号|ID|ＩＤ|金額|値段|価格|ナンバー|車両番号|電話番号|賭け|掛け金|所持金|残高", re.IGNORECASE)
_RUBY_NUMBER_PREFIX = re.compile(r"[0-9０-９.,．，/+−%\-一二三四五六七八九十百千万億]$")

# Ambiguous surfaces require an aligned model reading and a scoped talent;
# numbers additionally require an arrival clause or explicit honorific.
_READING_RULES = {
    "ベコラ": ("ぺこら", "ペコラ", "兎田ぺこら"),
    "ラプター": ("らぷらす", "ラプラス", "ラプラス・ダークネス"),
    "168": ("いろは", "いろは", "風真いろは"),
    "ボタン": ("ぼたん", "ぼたん", "獅白ぼたん"),
}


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
        self._talents = frozenset(glossary.talents)
        self._hololive_scope = (bool(self._cast) or "hololive" in stream.title.casefold()
                                or "hologta" in stream.title.casefold() or "ホロライブ" in stream.title)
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
              probe: bool = False, readings: tuple[Reading, ...] = (),
              backend: str = "qwen3-asr") -> str:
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
        if backend == "ruby-asr":
            # A limited metadata cast is supporting evidence, not a roster whitelist.
            # Collect raw, uncorrected exact mentions for corroboration across windows.
            for _, preferred, canonical in _READING_RULES.values():
                if canonical in raw or re.search(re.escape(preferred) + _HONORIFIC, raw):
                    exact.add(canonical)
                counts[canonical] = sum(canonical in names for _, names in self._history)
            text = self._ruby_names(raw, readings, exact, counts)
            readings = ()  # Ruby-specific handling above already used the raw offsets.
        for item in reversed(readings):
            rule = _READING_RULES.get(item.surface)
            if not rule:
                continue
            if not 0 <= item.start < item.end <= len(raw):
                log.debug("%s name candidate rejected surface=%r reason=invalid-reading-offset",
                          backend, item.surface)
                continue
            kana, preferred, canonical = rule
            left = raw[:item.start]
            suffix = raw[item.end:]
            numeric_prefix = item.surface.isdigit() and re.search(r"[0-9０-９.,．，/+−%-]$", left)
            reading_matches = kana_key(item.kana) == kana
            cast_matches = canonical in self._cast
            honorific = bool(re.match(_HONORIFIC, suffix))
            particle_clause = bool(
                _NAME_PARTICLES.match(suffix)
                and _NAME_PREDICATE.search(suffix[:24])
            )
            name_boundary = (not suffix or honorific or suffix[0] in "、。，．！？!?" or
                             bool(_NAME_PARTICLES.match(suffix)))
            if item.surface == "168":
                arrival_name = bool(_ARRIVAL.search(left[-24:])) and not _NUMERIC_SUFFIX.match(suffix)
                contextual_evidence = honorific or arrival_name
            elif item.surface in {"ラプター", "ベコラ"}:
                contextual_evidence = honorific or particle_clause
            else:
                contextual_evidence = honorific
            if (not numeric_prefix and raw[item.start:item.end] == item.surface and reading_matches
                    and cast_matches and contextual_evidence and name_boundary):
                text = text[:item.start] + preferred + text[item.end:]
                log.info("%s reading-aware name correction: %s -> %s (%s; reading=%s)",
                         backend, item.surface, preferred, canonical, item.kana)
            else:
                reasons = []
                if numeric_prefix:
                    reasons.append("numeric-compound")
                if not reading_matches:
                    reasons.append("reading-mismatch")
                if not cast_matches:
                    reasons.append("out-of-cast")
                if not contextual_evidence:
                    reasons.append("no-name-context")
                if not name_boundary:
                    reasons.append("invalid-boundary")
                log.debug("%s name candidate rejected surface=%r reading=%r reasons=%s",
                          backend, item.surface, item.kana, ",".join(reasons) or "text-changed")
        for bad, good, canonical, pattern, _ in self._rules:
            # Require either independent nearby exact evidence or metadata
            # scope plus an explicit name suffix. Never rewrite an arbitrary
            # unqualified word merely because a talent is in the cast.
            def substitute(match: re.Match, *, source_text: str = text,
                            rule_bad: str = bad, rule_good: str = good,
                            canonical_name: str = canonical) -> str:
                honorific = bool(re.match(_HONORIFIC, source_text[match.end():]))
                confirmed = counts[canonical_name] >= 2
                ruby_title = (backend == "ruby-asr" and self._hololive_scope
                              and rule_bad == "ススバル"
                              and bool(_RUBY_TITLES.match(source_text[match.end():])))
                if not (ruby_title or (honorific and (canonical_name in self._cast or counts[canonical_name] >= 1))
                        or confirmed):
                    return match.group()
                log.info("%s post-ASR name correction: %s -> %s (%s)",
                         backend, rule_bad, rule_good, canonical_name)
                return rule_good
            text = pattern.sub(substitute, text)
        self._history.append((end_s, frozenset(exact)))
        return text

    def _ruby_names(self, raw: str, readings: tuple[Reading, ...],
                    exact: set[str], counts: dict[str, int]) -> str:
        """Resolve curated Ruby candidates only with independent name evidence."""
        rules = dict(_READING_RULES)
        rules["カナダ"] = ("かなた", "かなた", "天音かなた")
        aligned = {(item.start, item.end, item.surface): kana_key(item.kana)
                   for item in readings
                   if 0 <= item.start < item.end <= len(raw)
                   and raw[item.start:item.end] == item.surface}
        replacements = []
        for surface, (kana, preferred, canonical) in rules.items():
            if canonical not in self._talents:
                continue
            for match in re.finditer(re.escape(surface), raw):
                start, end = match.span()
                left, suffix = raw[:start], raw[end:]
                if surface.isdigit():
                    if (_RUBY_NUMBER_PREFIX.search(left) or _NUMERIC_SUFFIX.match(suffix)
                            or re.match(r"[0-9０-９.,．，/+−%\-]", suffix)
                            or _RUBY_NUMBER_CONTEXT.search(raw[max(0, start-12):end+12])):
                        continue
                elif ((left and re.fullmatch(_TOKEN, left[-1]))
                      or (suffix and re.match(_TOKEN, suffix))):
                    continue
                honorific = bool(re.match(_HONORIFIC, suffix))
                particle_clause = bool(_NAME_PARTICLES.match(suffix)
                                       and _NAME_PREDICATE.search(suffix[:24]))
                boundary = (not suffix or honorific or suffix[0] in "、。，．！？!?"
                            or bool(_NAME_PARTICLES.match(suffix)))
                arrival = bool(_ARRIVAL.search(left[-24:]))
                reading = aligned.get((start, end, surface))
                reading_matches = reading == kana
                recent = canonical in exact or counts.get(canonical, 0) >= 1
                scoped = canonical in self._cast or recent
                if surface == "168":
                    # Never infer Iroha from a bare number or a GTA player ID alone.
                    accepted = ((honorific or arrival)
                                and (reading_matches or (recent and self._hololive_scope)))
                elif surface == "ラプター":
                    if _RUBY_RAPTOR_CONFLICT.search(raw):
                        continue
                    direct_action = bool(_RUBY_PERSON_ACTION.match(suffix))
                    boundary = boundary or direct_action
                    repeated_person = (raw.count(surface) >= 2
                                       and bool(_RUBY_PERSON_ACTION.search(raw))
                                       and (particle_clause or honorific or direct_action
                                            or bool(_RUBY_PERSON_ACTION.search(left[-12:]))
                                            or (suffix and suffix[0] in "、。，．！？!?")))
                    accepted = ((honorific or particle_clause or direct_action)
                                and (reading_matches
                                     or (scoped and self._hololive_scope and honorific)))
                    accepted = accepted or (self._hololive_scope and repeated_person)
                elif surface == "ボタン":
                    accepted = (honorific and (reading_matches and scoped
                                or self._hololive_scope and
                                (scoped or "ちゃん" == suffix[:3] and
                                 bool(_RUBY_PERSON_ACTION.search(suffix[:24])))))
                elif surface == "カナダ":
                    accepted = ((honorific or particle_clause)
                                and (reading_matches or recent and honorific))
                else:
                    accepted = ((honorific or particle_clause)
                                and ((reading_matches and (scoped or self._hololive_scope))
                                     or honorific and self._hololive_scope))
                if accepted and boundary:
                    replacements.append((start, end, preferred))
                    log.info("ruby-asr contextual name correction: %s -> %s (%s; reading=%s)",
                             surface, preferred, canonical, reading)
                else:
                    log.debug("ruby-asr name candidate unchanged: %s reading=%s scoped=%s",
                              surface, reading, scoped)
        for start, end, preferred in sorted(replacements, reverse=True):
            raw = raw[:start] + preferred + raw[end:]
        return raw
