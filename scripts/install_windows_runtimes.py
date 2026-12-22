"""Install pinned Windows x64 runtimes side-by-side without editing config.toml."""
from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Archive:
    url: str
    sha256: str


LLAMA_ARCHIVES = (
    Archive("https://github.com/ggml-org/llama.cpp/releases/download/b13595/"
            "llama-b13595-bin-win-cuda-12.4-x64.zip",
            "016bdeaaddf6bb91a3e1e8560e1e9b4c957f2321f10dbd153614855c823a51c7"),
    Archive("https://github.com/ggml-org/llama.cpp/releases/download/b13595/"
            "cudart-llama-bin-win-cuda-12.4-x64.zip",
            "8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6"),
)
SPEECH_ARCHIVES = (
    Archive("https://github.com/nyosegawa/speech.cpp/releases/download/v0.20.0/"
            "speech-0.20.0-windows-x64-vulkan.zip",
            "cf375bfb105aa46ec982c041cd03826d7ff8aff98e31d2cc5cb103bafa3f30c2"),
)


def extract_verified(archive: Path, expected: str, destination: Path) -> None:
    with archive.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"SHA256 mismatch: {archive.name}")
    with zipfile.ZipFile(archive) as bundle:
        for entry in bundle.infolist():
            relative = Path(entry.filename)
            # Only accept relative regular paths within the staging directory.
            if relative.is_absolute() or ".." in relative.parts or not (
                destination / relative
            ).resolve().is_relative_to(destination.resolve()):
                raise ValueError(f"Unsafe archive member: {entry.filename}")
        bundle.extractall(destination)


def install(destination: Path, executable: str, archives: tuple[Archive, ...]) -> Path:
    target = destination / executable
    if target.is_file():
        print(f"Keeping existing {target}")
        return target
    if destination.exists():
        raise ValueError(f"Incomplete existing directory {destination}; move it aside first")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        scratch = Path(temporary)
        unpack = scratch / "unpack"
        unpack.mkdir()
        for index, archive in enumerate(archives):
            file = scratch / f"asset-{index}.zip"
            print(f"Downloading {archive.url}", flush=True)
            with urllib.request.urlopen(archive.url, timeout=120) as response, file.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            extract_verified(file, archive.sha256, unpack)
        candidates = list(unpack.rglob(executable))
        if len(candidates) != 1:
            raise ValueError(f"Expected one {executable}, found {len(candidates)}")
        parent = candidates[0].parent
        # Some releases wrap the program in a top-level folder; flatten only
        # files verified in the archives, including the matching CUDA DLLs.
        if len(archives) > 1:
            for dll in unpack.rglob("*.dll"):
                if dll.parent != parent:
                    existing = parent / dll.name
                    if existing.exists():
                        if existing.read_bytes() != dll.read_bytes():
                            raise ValueError(f"Conflicting DLL {dll.name}")
                    else:
                        shutil.copy2(dll, existing)
        subprocess.run([str(candidates[0]), "--version"], cwd=parent, check=True, timeout=30)
        parent.rename(destination)
    print(f"Installed {target}")
    return target


def main() -> None:
    if sys.platform != "win32":
        raise SystemExit("Run this installer on your Windows x64 PC, not on the development machine.")
    llama = install(ROOT / ".runtime/llama-b13595-cuda12", "llama-server.exe", LLAMA_ARCHIVES)
    speech = install(ROOT / ".runtime/speech-0.20.0", "speech.exe", SPEECH_ARCHIVES)
    subprocess.run([str(llama), "--list-devices"], cwd=llama.parent, check=True, timeout=30)
    subprocess.run([str(speech), "devices"], cwd=speech.parent, check=True, timeout=30)
    print("Existing runtimes, config.toml, and models are unchanged.")
    print("Use the paths above in private config.toml if explicit older paths are configured.")


if __name__ == "__main__":
    main()
