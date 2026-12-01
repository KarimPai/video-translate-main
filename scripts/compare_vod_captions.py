"""Compare existing ASR window results with noisy Japanese VOD captions.

No model is loaded. Captions are diagnostics only, never fed into subtitles.
Clip-local ASR timestamps require --offset-s matching the original VOD start.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


def compact(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold()
                   if c.isalnum())


def parse_json3(payload: dict) -> list[tuple[float, float, str]]:
    """Keep timestamped cues, ignoring format/style-only events."""
    cues = []
    for event in payload.get("events", []):
        if not isinstance(event, dict):
            continue
        start = event.get("tStartMs")
        duration = event.get("dDurationMs")
        if (type(start) not in (int, float) or type(duration) not in (int, float)
                or not math.isfinite(start) or not math.isfinite(duration)
                or start < 0 or duration <= 0):
            continue
        text = " ".join("".join(
            str(s.get("utf8", "")) for s in event.get("segs", [])
            if isinstance(s, dict)
        ).split())
        if compact(text):
            cues.append((start / 1000, (start + duration) / 1000, text))
    return sorted(set(cues))


def caption_window(cues, start: float, end: float) -> tuple[str, float]:
    """Return overlapping caption text and union coverage, not forced alignment."""
    texts, spans = [], []
    for left, right, text in cues:
        if left >= end or right <= start:
            continue
        spans.append((max(left, start), min(right, end)))
        # Rolling auto captions sometimes repeat an unchanged full cue.
        if not texts or compact(text) != compact(texts[-1]):
            texts.append(text)
    covered = 0.0
    previous_end = start
    for left, right in sorted(spans):
        covered += max(0.0, right - max(left, previous_end))
        previous_end = max(previous_end, right)
    return " ".join(texts), min(1.0, covered / (end - start))


def compare(rows: list[dict], cues, *, offset_s: float, source: str) -> list[dict]:
    results = []
    for row in rows:
        start = float(row["start_s"]) + offset_s
        end = float(row["end_s"]) + offset_s
        if not math.isfinite(start) or not math.isfinite(end) or start < 0 or end <= start:
            raise ValueError("Invalid ASR window or VOD offset")
        captions, coverage = caption_window(cues, start, end)
        left, right = compact(str(row.get("text") or "")), compact(captions)
        agreement = (round(SequenceMatcher(None, left, right, autojunk=False).ratio(), 3)
                     if right else None)
        results.append({
            **row, "caption_source": source, "vod_start_s": round(start, 3),
            "vod_end_s": round(end, 3), "caption_text": captions,
            "caption_coverage": round(coverage, 3), "caption_agreement": agreement,
            "review": bool(coverage >= .5 and agreement is not None and agreement < .45),
        })
    return results


def fetch_captions(url: str, config_path: Path, folder: Path):
    """Try manual Japanese first, then auto; never mix the two sources."""
    from auto_translate.config import load_config
    from auto_translate.ytdlp import extract
    cfg = load_config(config_path).ingest
    for source, options in (
        ("manual", ["--write-subs", "--no-write-auto-subs"]),
        ("automatic", ["--write-auto-subs", "--no-write-subs"]),
    ):
        target = folder / source
        target.mkdir()
        extract(cfg, url, ["--skip-download", "--no-playlist", "--sub-langs", "ja",
                           "--sub-format", "json3", *options,
                           "-o", str(target / "captions.%(ext)s")])
        files = list(target.glob("*.ja.json3"))
        if len(files) == 1:
            return json.loads(files[0].read_text(encoding="utf-8")), source
        if len(files) > 1:
            raise RuntimeError("Multiple Japanese caption files returned")
    raise RuntimeError("No Japanese JSON3 captions found; this VOD may not have captions")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asr_jsonl", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json3", type=Path)
    group.add_argument("--url")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--offset-s", type=float, required=True,
                        help="ASR clip start in original VOD seconds (0 for full VOD)")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not math.isfinite(args.offset_s) or args.offset_s < 0:
        parser.error("--offset-s must be finite and nonnegative")
    if args.out.resolve() in {args.asr_jsonl.resolve(), args.config.resolve()} or (
            args.json3 and args.out.resolve() == args.json3.resolve()):
        parser.error("--out must not overwrite an input")
    rows = [json.loads(line) for line in args.asr_jsonl.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]
    if args.json3:
        payload = json.loads(args.json3.read_text(encoding="utf-8-sig"))
        source = "local_unknown"
    else:
        with tempfile.TemporaryDirectory(prefix="ja-vod-captions-") as tmp:
            payload, source = fetch_captions(args.url, args.config, Path(tmp))
    cues = parse_json3(payload)
    if not cues:
        raise RuntimeError("No usable timestamped Japanese captions")
    results = compare(rows, cues, offset_s=args.offset_s, source=source)
    with args.out.open("x", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"{len(results)} windows; {sum(r['review'] for r in results)} flagged for listening")
    print("Caption agreement is not CER or ground truth; no subtitles were changed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
