"""Provenance and integrity checks shared by Ruby preparation and playback."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = "hshispeech/Ruby-ASR-1.7B"
REVISION = "22839f9416eeb4bf993e3f315d84cac33ab27a6f"
DECODER = "Ruby-ASR-1.7B-Subtitle-Q8_0.gguf"
FALLBACK = "Ruby-ASR-1.7B-Subtitle-Q5_K_M.gguf"
PROJECTOR = "mmproj-Ruby-ASR-1.7B-Subtitle-BF16.gguf"
MANIFEST = "subtitle-manifest.json"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(directory: Path) -> dict:
    path = directory / MANIFEST
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (isinstance(data, dict) and data.get("repo") == REPO
                and data.get("revision") == REVISION and data.get("variant") == "subtitle"
                and isinstance(data.get("files"), dict)):
            return data
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read Ruby Subtitle manifest {path}. Run prepare_ruby_asr.py.") from exc
    raise ValueError(f"Unexpected Ruby Subtitle provenance in {path}")


def verified(path: Path, manifest: dict) -> bool:
    record = manifest["files"].get(path.name)
    return (isinstance(record, dict) and path.is_file()
            and path.stat().st_size == record.get("bytes") and digest(path) == record.get("sha256"))


def validate_pair(model: Path, projector: Path) -> None:
    if (model.name not in (DECODER, FALLBACK) or projector.name != PROJECTOR
            or projector.resolve().parent != model.resolve().parent):
        raise ValueError("Ruby Subtitle requires its own decoder and sibling BF16 audio projector")
    manifest = read_manifest(model.parent)
    for path in (model, projector):
        if not verified(path, manifest):
            raise ValueError(f"Ruby Subtitle integrity check failed for {path}. Run prepare_ruby_asr.py.")
