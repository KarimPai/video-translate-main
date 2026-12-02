"""Labelled stream metadata shared by recognition and translation context.

Metadata is scene context, not proof of who spoke a given utterance.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from typing import Any

from .glossary import Glossary

MAX_CAST = 4


@dataclass(frozen=True)
class StreamContext:
    title: str = ""
    channel: str = ""
    host: str = ""
    host_line: str = ""
    cast: tuple[str, ...] = ()
    chapters: tuple[tuple[float, str], ...] = ()

    def chapter_at(self, position_s: float | None) -> str:
        if position_s is None or not self.chapters:
            return ""
        index = bisect_right([start for start, _ in self.chapters], position_s) - 1
        return self.chapters[index][1] if index >= 0 else ""

    def lines(self, position_s: float | None = None) -> list[str]:
        # Most stable first so consecutive prompts share a cacheable prefix.
        chapter = self.chapter_at(position_s)
        return [line for line in (
            f"配信タイトル：{self.title}" if self.title else "",
            f"チャンネル：{self.channel}" if self.channel else "",
            self.host_line,
            "共演：" + "、".join(self.cast) if self.cast else "",
            f"現在のチャプター：{chapter}" if chapter else "",
        ) if line]

    def recognition_text(self) -> str:
        return "\n".join(part for part in (self.title, self.channel, self.host, *self.cast) if part)


def qwen_stream_vocabulary(context: StreamContext, glossary: Glossary) -> list[str]:
    """Names-only Qwen bias, separate from the translation/topic glossary.

    Prefer the profiled host and cast, with at most one safe alias per talent.
    Do not infer names from English capitalization or inject ordinary topic
    words, uncertain homophones, or full metadata.
    """
    import re

    from .glossary import AMBIGUOUS, kana_key

    identities = list(dict.fromkeys(
        name for name in (context.host, *context.cast) if name in glossary.talents
    ))
    selected: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        key = kana_key(term)
        if (len(selected) < 8 and term and key not in seen and key not in AMBIGUOUS
                and term != "船長" and len(term) <= 32
                and len(", ".join([*selected, term])) <= 220):
            selected.append(term)
            seen.add(key)

    # Reserve room for canonical identities before optional aliases.
    for name in identities:
        add(name)
    for name in identities:
        for alias, identity in glossary.talent_aliases.items():
            if (identity != name or kana_key(alias) in AMBIGUOUS
                    or alias == "船長" or len(alias) < 3
                    or re.search(r"(?:ちゃん|さん|様|さま|先輩|せんぱい|くん|君)$", alias)):
                continue
            before = len(selected)
            add(alias)
            if len(selected) > before:
                break
    return selected


def lfm3_stream_name_pairs(context: StreamContext, glossary: Glossary) -> list[tuple[str, str]]:
    """Map only existing scoped talent names/aliases to verified English spellings."""
    spellings = dict(glossary.terms)
    return [(name, spellings[name]) for name in qwen_stream_vocabulary(context, glossary)
            if name in spellings and spellings[name][:1].isupper()]


def scoped_haas_keywords(context: StreamContext, pairs: list[str],
                         limit: int = 6) -> list[str]:
    """Select verified pairs only; never infer Japanese readings from metadata."""
    if limit <= 0:
        return []
    source = context.recognition_text().casefold()
    selected = []
    seen = set()
    for pair in pairs:
        written, sep, reading = pair.partition("=")
        written, reading = written.strip(), reading.strip()
        if not sep or not written or not reading or written.casefold() not in source:
            continue
        key = written.casefold()
        if key not in seen:
            selected.append(f"{written}={reading}")
            seen.add(key)
        if len(selected) >= limit:
            break
    return selected


def describe_stream(metadata: dict[str, Any] | None, glossary: Glossary | None = None) -> StreamContext:
    meta = metadata or {}
    title = " ".join(str(meta.get("title") or "").split())[:160]
    channel = " ".join(str(meta.get("channel") or "").split())[:80]
    host = ""
    host_line = ""
    cast: list[str] = []
    if glossary is not None and glossary.talents:
        hosts = glossary.talents_in(channel)
        if hosts:
            host = hosts[0]
            host_line = glossary.host_line(host)
        sources = (title, " ".join(meta.get("tags") or []), str(meta.get("description") or ""))
        for name in glossary.talents_in("\n".join(sources)):
            if name != host and name not in cast and len(cast) < MAX_CAST:
                cast.append(name)
    chapters = []
    for chapter in meta.get("chapters") or []:
        name = " ".join(str(chapter.get("title") or "").split())[:60]
        if name and chapter.get("start_s") is not None:
            chapters.append((float(chapter["start_s"]), name))
    return StreamContext(title=title, channel=channel, host=host, host_line=host_line,
                         cast=tuple(cast), chapters=tuple(sorted(chapters)))
