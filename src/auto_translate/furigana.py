"""Parse the Subtitle checkpoint's inline square-bracket readings."""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Reading:
    start: int
    end: int
    surface: str
    kana: str


_BASE = re.compile(
    r"(?:[㐀-䶿一-鿿豈-﫿々]+[ぁ-ゖ]*|[ァ-ヺー]+|[ぁ-ゖ]+|[A-Za-zＡ-Ｚａ-ｚ]+|[0-9０-９]+)$"
)
_KANA = re.compile(r"[ぁ-ゖァ-ヺーゝゞヽヾ]*")
_OPEN = {"[": "]", "［": "］"}
_START = re.compile(r"[\[［]")


def parse_furigana(text: str, *, truncated: bool = False) -> tuple[str, tuple[Reading, ...]]:
    """Return surface offsets in Unicode characters. Keep ordinary bracket text."""
    surface = []
    annotations = []
    pos = length = 0
    while match := _START.search(text, pos):
        plain = text[pos:match.start()]
        surface.append(plain)
        length += len(plain)
        base = _BASE.search(plain)
        end = match.end()
        depth = 1
        malformed = False
        while end < len(text) and depth:
            char = text[end]
            end += 1
            if char in _OPEN:
                malformed = True
                depth += 1
            elif char in ("]", "］"):
                malformed |= char != _OPEN[match[0]]
                depth -= 1
        kana = text[match.end():end if depth else end - 1]
        plausible = _KANA.fullmatch(re.sub(r"[\[\]［］]", "", kana) if malformed else kana)
        if base and (plausible or (truncated and depth)):
            if kana and not depth and not malformed:
                annotations.append(Reading(length - len(base[0]), length, base[0], kana))
            # Damaged readings and unfinished tails carry no pronunciation evidence.
        else:
            literal = text[match.start():end]
            surface.append(literal)
            length += len(literal)
        pos = end
    surface.append(text[pos:])
    return "".join(surface), tuple(annotations)
