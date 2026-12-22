"""Select Haas 1.5 and the installed December runtimes in the private local config.

The file remains ignored by Git. This migration preserves comments and unrelated
values, validates the complete TOML before writing, and creates a local backup.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "haas-ja-v1.5:q6_k"
SPEECH = ".runtime/speech-0.20.0/speech.exe"
LLAMA = ".runtime/llama-b13595-cuda12/llama-server.exe"
_HEADER = re.compile(r"^[ \t]*\[[^\r\n]+\][ \t]*(?:#.*)?$")


def _set_string(text: str, section: str, key: str, value: str) -> str:
    """Edit a simple TOML string in a normal table, keeping inline comments."""
    lines = text.splitlines(keepends=True)
    newline = "\r\n" if "\r\n" in text else "\n"
    table = re.compile(rf"^[ \t]*\[{re.escape(section)}\][ \t]*(?:#.*)?$")
    starts = [i for i, line in enumerate(lines) if table.fullmatch(line.rstrip("\r\n"))]
    assignment = f"{key} = {json.dumps(value, ensure_ascii=False)}{newline}"
    if not starts:
        if text and not text.endswith(("\n", "\r")):
            text += newline
        return text + newline + f"[{section}]{newline}" + assignment
    if len(starts) != 1:
        raise ValueError(f"Cannot safely edit duplicate [{section}]")
    start = starts[0]
    end = next((i for i in range(start + 1, len(lines))
                if _HEADER.fullmatch(lines[i].rstrip("\r\n"))), len(lines))
    pattern = re.compile(rf"^([ \t]*{re.escape(key)}[ \t]*=[ \t]*)"
                         r"""(?:"(?:[^"\\]|\\.)*"|'[^']*')([ \t]*(?:#.*)?)$""")
    for i in range(start + 1, end):
        match = pattern.fullmatch(lines[i].rstrip("\r\n"))
        if match:
            lines[i] = match[1] + json.dumps(value, ensure_ascii=False) + match[2] + newline
            return "".join(lines)
    lines.insert(start + 1, assignment)
    return "".join(lines)


def migrate(text: str) -> str:
    original = tomllib.loads(text)
    expected = copy.deepcopy(original)
    # Opt-in command: select the new backend, but keep the old Haas checkpoint
    # in the shared ASR section for users switching back to original Haas.
    changes = {
        "models": {"asr_backend": "haas15"},
        "asr": {"speech_server_path": SPEECH},
        "asr.haas15": {"model_path": MODEL, "speech_server_path": SPEECH},
    }
    if "haas_transcript_mode" not in original.get("asr", {}).get("haas15", {}):
        changes["asr.haas15"]["haas_transcript_mode"] = "verbatim"
    # Only upgrade project-local pinned paths; don't replace custom external
    # server paths. Empty common paths use the new built-in default.
    for kind in ("asr", "translate"):
        common = original.get(kind, {})
        for section, values in [(kind, common), *(
            (f"{kind}.{name}", value) for name, value in common.items() if isinstance(value, dict)
        )]:
            path = values.get("server_path", "")
            if isinstance(path, str) and re.fullmatch(
                r"\.runtime/llama-b\d+-cuda12/llama-server\.exe", path.replace("\\", "/")
            ):
                changes.setdefault(section, {})["server_path"] = LLAMA
    for section, values in changes.items():
        target = expected
        for part in section.split("."):
            target = target.setdefault(part, {})
        for key, value in values.items():
            if target.get(key) != value:
                text = _set_string(text, section, key, value)
                target[key] = value
    if tomllib.loads(text) != expected:
        raise ValueError("Migration would modify unrelated TOML values; config was not changed")
    return text


def update_file(path: Path) -> Path | None:
    original = path.read_bytes()
    bom = b"\xef\xbb\xbf" if original.startswith(b"\xef\xbb\xbf") else b""
    text = original.decode("utf-8-sig")
    updated = bom + migrate(text).encode("utf-8")
    if updated == original:
        return None
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S-%f")
    backup = path.with_name(f"{path.name}.backup-{stamp}")
    shutil.copy2(path, backup)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(updated)
        if path.read_bytes() != original:
            raise RuntimeError("Config changed during migration; close the app and retry")
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return backup


def select_gui_backend(root: Path) -> None:
    # GUI selection intentionally lives in QSettings, not in config.toml.
    from PySide6.QtCore import QSettings

    project_id = hashlib.sha256(str(root.resolve()).casefold().encode("utf-8")).hexdigest()[:24]
    preferences = QSettings("KarimPai", "VideoTranslate")
    preferences.setValue(f"projects/{project_id}/asr_backend", "haas15")
    preferences.sync()
    if preferences.status() != QSettings.Status.NoError:
        raise OSError("Could not write the GUI backend preference")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.toml")
    args = parser.parse_args()
    if not args.config.is_file():
        parser.error("Existing config.toml not found. Copy config.example.toml first.")
    backup = update_file(args.config)
    print(f"Updated {args.config}; backup: {backup}" if backup else "Config already up to date.")
    try:
        select_gui_backend(args.config.parent)
    except (ImportError, OSError) as exc:
        print(f"Config updated; select Haas — v1.5 in the GUI manually ({exc}).")
    else:
        print("GUI selection: Haas — v1.5. Translation backend and other settings unchanged.")


if __name__ == "__main__":
    main()
