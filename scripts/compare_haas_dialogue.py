"""Compare local original Haas, Dialogue Q8/F16 on identical PCM; no MT/VAD."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np

from auto_translate.config import get_backend_config, load_config
from auto_translate.registry import get_default_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("media", type=Path, help="Local audio/video file")
    parser.add_argument("--start", type=float, default=0)
    parser.add_argument("--duration", type=float, default=16)
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--output", type=Path, default=Path("dialogue-comparison.json"))
    parser.add_argument("--include-original", action="store_true")
    args = parser.parse_args()
    if not args.media.is_file() or not 0 <= args.start or not 0.8 <= args.duration <= 20:
        parser.error("Provide a local file, nonnegative start, and duration 0.8–20 seconds")
    pcm = subprocess.check_output([
        args.ffmpeg, "-v", "error", "-ss", str(args.start), "-i", str(args.media),
        "-t", str(args.duration), "-vn", "-ac", "1", "-ar", "16000",
        "-f", "f32le", "pipe:1",
    ])
    audio = np.frombuffer(pcm, dtype="<f4").copy()
    if len(audio) < 12800:
        parser.error("Not enough audio at selected timestamp")
    cfg = load_config(args.config)
    registry = get_default_registry()
    cases = [
        ("haas-dialogue", "Q8_0", "models/haas/Haas-616M-ja-dialogue-v1.0-Q8_0.gguf"),
        ("haas-dialogue", "F16", "models/haas/Haas-616M-ja-dialogue-v1.0-F16.gguf"),
    ]
    if args.include_original:
        cases.insert(0, ("haas", "original", None))
    rows = []
    for backend, label, model_path in cases:
        profile = get_backend_config(cfg, "asr", backend)
        if model_path:
            profile["model_path"] = model_path
        # Keep acoustic preprocessing and runtime options identical across the
        # checkpoints. Test raw and ordinary gain separately on the same PCM.
        profile["haas_dialogue_recovery"] = False
        profile["haas_noise_reduction"] = ""
        profile["haas_keywords"] = []
        model = registry.create_asr(backend, profile)
        try:
            for normalize in (True, False):
                model.cfg.haas_normalize_audio = normalize
                for variant, bounds in (
                    ("full", [0, len(audio)]),
                    ("short", np.linspace(0, len(audio), max(1, int(np.ceil(len(audio) / 80000))) + 1, dtype=int)),
                ):
                    for left, right in zip(bounds[:-1], bounds[1:]):
                        model.forget()
                        start = time.monotonic()
                        text = model.transcribe(audio[left:right])
                        row = {
                            "model": label, "normalize": normalize, "variant": variant,
                            "start": args.start + left / 16000,
                            "end": args.start + right / 16000,
                            "elapsed": time.monotonic() - start,
                            "text": text, "raw_text": model.last_raw_transcript,
                            "rejection": model.last_rejection,
                        }
                        rows.append(row)
                        print(json.dumps(row, ensure_ascii=False), flush=True)
        finally:
            model.close()
    args.output.write_text(json.dumps({
        "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
        "source": str(args.media), "sample_rate": 16000,
        "note": "Identical PCM comparison, not an accuracy score. Review against actual speech.",
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
