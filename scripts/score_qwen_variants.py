"""Score Qwen settings on the same manually verified WAVs, no MT model.

Runs only verified reference rows; models are closed between variants.
Two passes per variant expose nondeterminism. Unverified rows never score.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import wave
from pathlib import Path

import numpy as np

from benchmark_metrics import edit_distance, normalize_text


def verified_rows(sheet: Path, audio_dir: Path):
    rows = []
    with sheet.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("verification_status", "").strip().casefold() != "verified":
                continue
            label = row["id"]
            if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
                raise ValueError(f"Unsafe reference id: {label}")
            truth = row["speech_present"].strip().casefold()
            reference = normalize_text(row.get("reference_ja", ""))
            if truth not in ("yes", "no") or bool(reference) != (truth == "yes"):
                raise ValueError(f"Invalid verified reference: {label}")
            path = audio_dir / f"{label}.wav"
            with wave.open(str(path), "rb") as wav:
                if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                    raise ValueError(f"Expected mono 16 kHz PCM16: {path}")
                audio = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
            if len(audio) < 800:
                raise ValueError(f"Reference audio too short: {path}")
            rows.append((label, truth, reference, audio))
    if not rows:
        raise ValueError("No verified references; listen and correct the review sheet first")
    if len({row[0] for row in rows}) != len(rows):
        raise ValueError("Duplicate reference ids")
    return rows


def summarize(records: list[dict]) -> list[dict]:
    summaries = []
    for variant in dict.fromkeys(r["variant"] for r in records):
        rows = [r for r in records if r["variant"] == variant]
        for repeat in sorted({r["repeat"] for r in rows}):
            group = [r for r in rows if r["repeat"] == repeat]
            speech = [r for r in group if r["speech_present"] == "yes"]
            quiet = [r for r in group if r["speech_present"] == "no"]
            ref_chars = sum(r["reference_chars"] for r in speech)
            errors = sum(r["errors"] for r in speech)
            summaries.append({
                "variant": variant, "repeat": repeat, "windows": len(group),
                "cer": errors / ref_chars if ref_chars else None,
                "missing_speech_rate": sum(not r["hypothesis"] for r in speech) / len(speech) if speech else None,
                "false_speech_rate": sum(bool(r["hypothesis"]) for r in quiet) / len(quiet) if quiet else None,
                "mean_decode_s": sum(r["elapsed_s"] for r in group) / len(group),
                "name_hits": sum(r.get("name_hits", 0) for r in group),
                "name_reference_mentions": sum(r.get("name_reference_mentions", 0) for r in group),
                "name_false_insertions": sum(r.get("name_false_insertions", 0) for r in group),
            })
    return summaries


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sheet", type=Path, required=True)
    parser.add_argument("--audio-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", help="Explicit Qwen decoder GGUF")
    parser.add_argument("--mmproj", help="Matching explicit audio projector GGUF")
    parser.add_argument("--vocabulary", default="", help="Reviewed scene-specific comma-separated names")
    parser.add_argument("--name", action="append", default=[],
                        help="Exact verified name spelling to score (repeatable; no phonetic guessing)")
    parser.add_argument("--variants", nargs="+", choices=("auto", "ja", "ja_hint", "ja_cache", "ja_no_flash", "ja_verify"),
                        default=["auto", "ja", "ja_cache", "ja_no_flash"])
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error("Output already exists; choose a new file")
    if ("ja_hint" in args.variants or "ja_verify" in args.variants) and not args.vocabulary.strip():
        parser.error("Hint variants require explicit scene-specific vocabulary")
    if bool(args.model) != bool(args.mmproj):
        parser.error("Specify model and matching projector together")
    rows = verified_rows(args.sheet, args.audio_dir)
    names = list(dict.fromkeys(normalize_text(name) for name in args.name if normalize_text(name)))
    from auto_translate.config import get_backend_config, load_config
    from auto_translate.registry import get_default_registry
    base = get_backend_config(load_config(args.config), "asr", "qwen3-asr")
    if args.model:
        base.update(model_path=args.model, mmproj_path=args.mmproj)
    records = []
    for variant in dict.fromkeys(args.variants):
        settings = dict(base, language="auto" if variant == "auto" else "ja",
                        qwen_cache_prompt=variant == "ja_cache",
                        qwen_flash_attention=variant != "ja_no_flash",
                        qwen_context_bias=variant in ("ja_hint", "ja_verify"),
                        qwen_verify_hints=variant == "ja_verify")
        model = get_default_registry().create_asr("qwen3-asr", settings)
        try:
            if variant in ("ja_hint", "ja_verify"):
                model.set_context(args.vocabulary)
            for repeat in (1, 2):
                for label, truth, reference, audio in rows:
                    model.forget()
                    start = time.monotonic()
                    raw = model.transcribe(audio)
                    elapsed = time.monotonic() - start
                    # Match Japanese subtitle semantics, not English context.
                    hypothesis = normalize_text(raw) if model.last_detected_language == "ja" else ""
                    records.append({
                        "variant": variant, "repeat": repeat, "id": label,
                        "speech_present": truth, "reference_chars": len(reference),
                        "hypothesis": hypothesis, "raw": raw, "language": model.last_detected_language,
                        "rejection": model.last_rejection, "elapsed_s": elapsed,
                        "errors": edit_distance(reference, hypothesis) if truth == "yes" else 0,
                        "name_reference_mentions": sum(reference.count(name) for name in names),
                        "name_hits": sum(min(reference.count(name), hypothesis.count(name)) for name in names),
                        "name_false_insertions": sum(max(0, hypothesis.count(name) - reference.count(name))
                                                     for name in names),
                    })
        finally:
            model.close()
    summary = summarize(records)
    for row in summary:
        row["name_recall"] = (row["name_hits"] / row["name_reference_mentions"]
                              if row["name_reference_mentions"] else None)
    repeat_disagreements = []
    for variant in dict.fromkeys(r["variant"] for r in records):
        first = {r["id"]: r for r in records if r["variant"] == variant and r["repeat"] == 1}
        second = {r["id"]: r for r in records if r["variant"] == variant and r["repeat"] == 2}
        repeat_disagreements.append({"variant": variant, "different": sum(
            (first[k]["hypothesis"], first[k]["language"]) != (second[k]["hypothesis"], second[k]["language"])
            for k in first), "windows": len(first)})
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump({"summary": summary, "repeat_disagreements": repeat_disagreements,
                   "records": records}, handle, ensure_ascii=False, indent=2)
    for row in summary:
        print(row)
    print("ASR-only verified window scores; forced language can hallucinate on non-Japanese audio.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
