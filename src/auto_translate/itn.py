"""Deterministic inverse text normalization for spoken Japanese and English.

Normalize explicit quantities, never infer missing values. Ambiguous compounds,
idioms, incomplete ranges and malformed number expressions remain unchanged.
No model, network request, floating-point arithmetic or third-party dependency.
"""
from __future__ import annotations

import re

_JD = dict(zip("〇零一二三四五六七八九", "00123456789"))
_JD.update(zip("０１２３４５６７８９", "0123456789"))
_JD.update({str(i): str(i) for i in range(10)})
_JS = {"十": 10, "百": 100, "千": 1000}
_JL = {"万": 10**4, "億": 10**8, "兆": 10**12}
_JCH = "0-9０-９〇零一二三四五六七八九十百千万億兆"
_JNUM = rf"[{_JCH}]+"
_JPAT = re.compile(rf"(?P<sign>マイナス|プラス)?(?P<num>{_JNUM})(?:(?P<point>[点．.])(?P<frac>[0-9０-９〇零一二三四五六七八九]+)(?P<scale>[万億兆])?)?")
_JCOUNTER = re.compile(
    r"パーセント|％|%|ドル|円|人(?!称)|名|個|件|台|枚|本|匹|頭|羽|杯|皿|冊|回|度|"
    r"秒|分(?!析|類|野|割)|時間|時|日|週間|週|か月|ヶ月|ヵ月|月|年|歳|才|"
    r"番目|階|丁目|号|点|メートル|キロ|センチ|グラム|倍|つ"
)
_JPARTICLE = re.compile(r"^(?:は|が|を|に|も|の|と|で|へ|まで|から|だ|です|だった|くらい|ぐらい|位|以上|以下|未満|ちょうど|だけ|しか)(?![ぁ-ん])")
# Keep ordinary compounds even when their first character resembles a counter.
_JPROTECTED = re.compile(
    r"一緒|一応|一条|一伊那|一番(?!目)|一方|一体|一部|一瞬|一生|一旦|一切|一律|"
    r"一気|一見|一言|一味|一面|一心|一人称|一人前|一日中|一日一日|"
    r"百鬼|百灯|百発百中|千速|千本桜|千里|三日月|三人称|二人称|十分(?!間)|"
    r"四分五裂|十人十色|七転八起|八方|九死一生|万一|万が一|万歳|万全"
)


def _j_integer(raw: str) -> int | None:
    if len(raw) > 32:
        return None
    total = group = 0
    digits = ""
    last_small = 10000
    last_large = 10**16
    has_group = False
    for ch in raw:
        if ch in _JD:
            digits += _JD[ch]
        elif ch in _JS:
            unit = _JS[ch]
            if unit >= last_small or (digits and (len(digits) != 1 or digits == "0")):
                return None
            group += (int(digits) if digits else 1) * unit
            digits = ""
            last_small = unit
            has_group = True
        elif ch in _JL:
            unit = _JL[ch]
            if unit >= last_large or (not has_group and not digits):
                return None
            if last_small < 10000 and len(digits) > 1 and int(digits) >= last_small:
                return None
            group += int(digits or "0")
            if not 0 < group < 10000 and has_group:
                return None
            total += group * unit
            group = 0
            digits = ""
            last_small = 10000
            last_large = unit
            has_group = False
        else:
            return None
    if last_small < 10000 and len(digits) > 1 and int(digits) >= last_small:
        return None
    return total + group + int(digits or "0")


def _scale_decimal(value: str, scale: int) -> str:
    """Multiply by a power of ten with exact string arithmetic."""
    whole, _, fraction = value.partition(".")
    shift = len(str(scale)) - 1
    digits = whole + fraction
    pos = len(whole) + shift
    if pos >= len(digits):
        return (digits + "0" * (pos - len(digits))).lstrip("0") or "0"
    return ((digits[:pos].lstrip("0") or "0") + "." + digits[pos:]).rstrip("0").rstrip(".")


def normalize_japanese_numbers(text: str) -> str:
    protected = [(m.start(), m.end()) for m in _JPROTECTED.finditer(text)]

    def replace(m: re.Match) -> str:
        start, end = m.span()
        raw = m["num"]
        before, after = text[:start], text[end:]
        if any(a <= start < b for a, b in protected):
            return m[0]
        if before.endswith(("数", "何", "幾", "第数", "約数")) or after.startswith(("数", "何", "余り", "ちょい")):
            return m[0]
        # Don't rewrite an ASCII identifier or a number embedded in another
        # numeral sequence (including existing grouped/decimal digits).
        if re.search(r"[A-Za-z0-9_.]$", before) or re.search(r"[0-9],$", before):
            return m[0]
        if re.match(r"[A-Za-z0-9_]", after):
            return m[0]
        # 二三人 / 二、三人 are vague ranges, not the number 23 or 2,3.
        if re.fullmatch(r"[一二三四五六七八九]{2,}", raw) and not m["frac"]:
            return m[0]
        if re.match(rf"[、,]\s*[{_JCH}]", after) or re.search(rf"[{_JCH}][、,]\s*$", before):
            return m[0]
        counter = _JCOUNTER.match(after)
        if counter and counter.group() == "つ" and after.startswith("つぎ"):
            return m[0]
        # A numeric counter, explicit sign, or a clear phrase boundary is
        # required; unknown kanji/kana compounds are not numeric evidence.
        boundary = not after or bool(re.match(r"[\s。、！？!?…）」』）:：;；]", after))
        particle = bool(_JPARTICLE.match(after)) or (
            len(raw) > 1 and bool(re.match(r"[はがをにもとでへ]", after)))
        if not (counter or boundary or particle or m["sign"] or m["point"]):
            return m[0]
        if raw in _JL and not m["frac"]:
            return m[0]
        value = _j_integer(raw)
        if value is None:
            return m[0]
        pure_digits = all(ch in _JD for ch in raw)
        result = "".join(_JD[ch] for ch in raw) if pure_digits else str(value)
        if m["frac"]:
            fraction = "".join(_JD[ch] for ch in m["frac"])
            result += "." + fraction
            if m["scale"]:
                result = _scale_decimal(result, _JL[m["scale"]])
                result = result.rstrip("0").rstrip(".") if "." in result else result
        if m["sign"]:
            result = ("-" if m["sign"] == "マイナス" else "+") + result
        return result

    return _JPAT.sub(replace, text)


_EONES = dict(zip(
    [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
        "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
        "seventeen", "eighteen", "nineteen",
    ],
    range(20),
))
_ETENS = dict(zip(
    ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"],
    range(20, 100, 10),
))
_ESCALES = {"thousand": 10**3, "million": 10**6, "billion": 10**9, "trillion": 10**12}
_EWORD = "|".join((*_EONES, *_ETENS, "hundred", *_ESCALES))
_EDIGITS = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_ETOKEN = rf"(?:{_EDIGITS}|{_EWORD})"
_EPAT = re.compile(
    rf"(?<![\w.'’-])(?:(?:minus|negative|plus)\s+)?(?:a\s+(?=hundred\b|(?:{'|'.join(_ESCALES)})\b)|(?={_ETOKEN}\b))"
    rf"(?:{_ETOKEN})(?:(?:\s+(?:and\s+|point\s+)?|[-‐‑]){_ETOKEN})*(?![\w'’-])",
    re.IGNORECASE,
)
_EPROTECTED = re.compile(
    r"\b(?:One Piece|One Direction|One Punch Man|One OK Rock|OneDrive|"
    r"Five Nights at Freddy['’]s|Seven Deadly Sins|Seven Eleven|Three Kingdoms|"
    r"Two Steps From Hell|Five Guys|High Five|zero in on|at sixes and sevens|one another|one of|"
    r"one and the same|one way or another|for one|no one|the one|this one|that one|"
    r"which one|each one|every one|any one|some one|another one)\b", re.IGNORECASE
)
_EONE_CONTEXT = re.compile(
    r"^\s+(?:more|less|other|single|second|minute|hour|day|week|month|year|"
    r"person|player|enemy|friend|member|item|thing|time|dollar|yen|percent|"
    r"point|round|shot|kill|level|million|thousand|hundred|billion|trillion)\b", re.IGNORECASE
)


def _e_small(tokens: list[str]) -> int | None:
    if not tokens:
        return None
    if len(tokens) == 1:
        t = tokens[0]
        if t in _EONES:
            return _EONES[t]
        if t in _ETENS:
            return _ETENS[t]
        if re.fullmatch(r"[0-9]+", t):
            return int(t)
        return None
    if len(tokens) == 2 and tokens[0] in _ETENS:
        last = _e_small(tokens[1:])
        if last is not None and 1 <= last <= 9:
            return _ETENS[tokens[0]] + last
    return None


def _e_group(tokens: list[str]) -> int | None:
    if "hundred" not in tokens:
        return _e_small(tokens)
    if tokens.count("hundred") != 1:
        return None
    i = tokens.index("hundred")
    head = _e_small(tokens[:i])
    if head is None or not 1 <= head <= 9:
        return None
    rest = tokens[i+1:]
    if rest and rest[0] == "and":
        rest = rest[1:]
        if not rest:
            return None
    tail = _e_small(rest) if rest else 0
    return head * 100 + tail if tail is not None and 0 <= tail < 100 else None


def _e_integer(tokens: list[str]) -> int | None:
    total = 0
    last = 10**15
    group: list[str] = []
    for token in tokens:
        if token not in _ESCALES:
            group.append(token)
            continue
        scale = _ESCALES[token]
        if scale >= last:
            return None
        part = _e_group(group)
        if part is None or not 0 < part < 1000:
            return None
        total += part * scale
        group = []
        last = scale
    if group and group[0] == "and" and total:
        group = group[1:]
        if not group:
            return None
    tail = _e_group(group) if group else (0 if total else None)
    return total + tail if tail is not None and (not total or tail < last) else None


def _e_parse(tokens: list[str]) -> str | None:
    if not tokens or len(tokens) > 32 or any(len(t) > 32 for t in tokens):
        return None
    if tokens[0] == "a":
        tokens = ["one", *tokens[1:]]
    if "point" in tokens:
        if tokens.count("point") != 1:
            return None
        i = tokens.index("point")
        left = _e_integer(tokens[:i])
        fraction = tokens[i+1:]
        scale = _ESCALES[fraction[-1]] if fraction and fraction[-1] in _ESCALES else None
        if scale:
            fraction = fraction[:-1]
        if left is None or not fraction:
            return None
        digits = []
        for t in fraction:
            if t in _EONES and _EONES[t] < 10:
                digits.append(str(_EONES[t]))
            elif re.fullmatch(r"[0-9]+", t):
                digits.append(t)
            else:
                return None
        result = f"{left}." + "".join(digits)
        if scale:
            result = _scale_decimal(result, scale)
            result = result.rstrip("0").rstrip(".") if "." in result else result
        return result
    if re.fullmatch(r"[0-9]+\.[0-9]+", tokens[0]):
        if len(tokens) == 1:
            return tokens[0]
        if len(tokens) == 2 and tokens[1] in _ESCALES:
            result = _scale_decimal(tokens[0], _ESCALES[tokens[1]])
            return result.rstrip("0").rstrip(".") if "." in result else result
        return None
    value = _e_integer(tokens)
    return str(value) if value is not None else None


def normalize_english_numbers(text: str) -> str:
    protected = [(m.start(), m.end()) for m in _EPROTECTED.finditer(text)]

    def replace(m: re.Match) -> str:
        if any(m.start() < b and m.end() > a for a, b in protected):
            return m[0]
        raw = m[0]
        # Preserve preformatted numeric tokens (including leading zeroes).
        if re.fullmatch(_EDIGITS, raw):
            return raw
        tokens = re.split(r"[\s\-‐‑]+", raw.lower().replace(",", ""))
        sign = ""
        if tokens[0] in ("minus", "negative", "plus"):
            sign = "-" if tokens.pop(0) in ("minus", "negative") else "+"
            # Don't turn a subtraction phrase into an adjacent signed number.
            if re.search(rf"\b(?:{_ETOKEN})\s+$", text[:m.start()], re.IGNORECASE):
                return raw
        if (tokens == ["one"] and not sign
                and not (_EONE_CONTEXT.match(text[m.end():]) or text.strip(" .!?") == raw)):
            return raw
        if tokens == ["zero"] and not sign and re.match(
                r"\s+in\b", text[m.end():], re.IGNORECASE):
            return raw
        result = _e_parse(tokens)
        return sign + result if result is not None else raw

    value = _EPAT.sub(replace, text)
    # Percent is a unit spelling, not an arithmetic operation.
    return re.sub(r"(?<![\w.])([+-]?[0-9]+(?:\.[0-9]+)?)\s+percent\b", r"\1%", value,
                  flags=re.IGNORECASE)
