"""Prepare the pinned Ruby-ASR Subtitle decoder and BF16 audio projector."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from auto_translate.ruby_models import (
    DECODER,
    FALLBACK,
    MANIFEST,
    PROJECTOR,
    REPO,
    REVISION,
    digest,
    read_manifest,
    validate_pair,
    verified,
)

CONVERTER = "22b99122e1dfe1d8a5175bfa2eaa8389699c0b92"  # llama.cpp b12719
DEFAULT_WORK = ROOT / ".runtime" / "ruby-preparation"
SHARDS = tuple(f"model-{i:05}-of-00003.safetensors" for i in range(1, 4))
INPUTS = (*SHARDS, "model.safetensors.index.json", "config.json", "chat_template.json",
          "preprocessor_config.json", "added_tokens.json", "special_tokens_map.json",
          "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt")


def save(path: Path, data: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def source_digest(path: Path, expected: str) -> str:
    if len(expected) == 64:  # LFS content hash
        return digest(path)
    # Git blob ID for the small, non-LFS files.
    hasher = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def download(work: Path) -> Path:
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    checkout = work / REVISION
    checkout.mkdir(parents=True, exist_ok=True)
    lock = checkout / "source-hashes.json"
    if lock.exists():
        hashes = json.loads(lock.read_text(encoding="utf-8"))
    else:
        info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True, timeout=30)
        if info.sha != REVISION:
            raise ValueError("Unexpected Hugging Face revision")
        hashes = {f.rfilename: f.lfs.sha256 if f.lfs else f.blob_id for f in info.siblings
                  if f.rfilename in {f"subtitle/{name}" for name in INPUTS}}
        if set(hashes) != {f"subtitle/{name}" for name in INPUTS}:
            raise ValueError("Subtitle checkpoint is missing a required file")
        save(lock, hashes)
    for name in INPUTS:
        relative = "subtitle/" + name
        path = checkout / relative
        expected = hashes[relative]
        if path.is_file() and source_digest(path, expected) == expected:
            continue
        try:
            hf_hub_download(REPO, relative, revision=REVISION, local_dir=checkout,
                            local_files_only=True)
        except LocalEntryNotFoundError:
            pass
        if not path.is_file() or source_digest(path, expected) != expected:
            hf_hub_download(REPO, relative, revision=REVISION, local_dir=checkout,
                            force_download=path.exists())
        if source_digest(path, expected) != expected:
            raise ValueError(f"Downloaded file failed its pinned digest: {relative}")
    return checkout / "subtitle"


def inspect_source(source: Path) -> dict:
    from safetensors import safe_open

    def load(name):
        return json.loads((source / name).read_text(encoding="utf-8"))

    cfg = load("config.json")
    if cfg["architectures"] != ["Qwen3ASRForConditionalGeneration"]:
        raise ValueError("Unexpected Subtitle architecture")
    template = load("chat_template.json")["chat_template"]
    if "<|audio_pad|>" not in template or "system" not in template:
        raise ValueError("Unexpected Subtitle chat template")
    index = load("model.safetensors.index.json")["weight_map"]
    if set(index.values()) != set(SHARDS) or any("ctc" in name.lower() for name in index):
        raise ValueError("Unexpected weights in the seq2seq tensor index")
    for shard in SHARDS:
        with safe_open(source / shard, framework="numpy") as tensors:
            if set(tensors.keys()) != {k for k, v in index.items() if v == shard}:
                raise ValueError(f"Tensor index differs from {shard}")
    thinker = cfg["thinker_config"]
    return {
        "decoder_tensors": sum(k.startswith(("thinker.model.", "thinker.lm_head.")) for k in index),
        "audio_tensors": sum(k.startswith("thinker.audio_tower.") for k in index),
        "vocab_size": thinker["text_config"]["vocab_size"],
        "audio_token": thinker["audio_token_id"],
        "template_sha256": digest(source / "chat_template.json"),
    }


def inspect_gguf(path: Path, role: str, source: dict) -> dict:
    from gguf import GGUFReader

    reader = GGUFReader(path)
    tensors = {t.name: t for t in reader.tensors}
    size = path.stat().st_size
    if len(tensors) != len(reader.tensors) or any(
            t.data_offset + t.n_bytes > size or t.n_bytes <= 0 for t in reader.tensors):
        raise ValueError(f"Invalid GGUF tensor table or incomplete data in {path.name}")
    architecture = reader.fields["general.architecture"].contents()
    dtype = reader.fields["general.file_type"].contents()
    types = {t.tensor_type.name for t in reader.tensors}
    if role == "projector":
        # The converter can synthesize the positional embedding.
        valid = (architecture == "clip" and dtype == 32 and "BF16" in types
                 and reader.fields["clip.audio.projector_type"].contents() == "qwen3a"
                 and "mm.a.mlp.2.weight" in tensors
                 and len(tensors) in (source["audio_tensors"], source["audio_tensors"] + 1))
    else:
        ftype, quant = {"Q8_0": (7, "Q8_0"), "Q5_K_M": (17, "Q5_K"), "BF16": (32, "BF16")}[role]
        tokens = reader.fields["tokenizer.ggml.tokens"]
        valid = (architecture == "qwen3vl" and dtype == ftype and quant in types
                 and len(tokens.data) == source["vocab_size"]
                 and tokens.contents(source["audio_token"]) == "<|audio_pad|>"
                 and "<asr_text>" in reader.fields["tokenizer.chat_template"].contents()
                 and {"token_embd.weight", "blk.27.attn_q.weight", "output_norm.weight"} <= tensors.keys()
                 and len(tensors) in (source["decoder_tensors"], source["decoder_tensors"] + 1))
    if not valid:
        raise ValueError(f"Unexpected {role} metadata, tokenizer, precision or tensor count in {path}")
    return {"sha256": digest(path), "bytes": size, "architecture": architecture,
            "file_type": dtype, "tensor_count": len(tensors)}


def prepare(args) -> None:
    model = args.output / (FALLBACK if args.q5 else DECODER)
    projector = args.output / PROJECTOR
    if args.verify_only:
        validate_pair(model, projector)
        print(f"Verified {model.name} and {projector.name} from {REPO}@{REVISION}")
        return
    manifest_path = args.output / MANIFEST
    manifest = (read_manifest(args.output) if manifest_path.exists() else
                {"repo": REPO, "revision": REVISION, "variant": "subtitle", "files": {}})
    missing = [path for path in (model, projector) if not verified(path, manifest)]
    if not missing and not args.download_only:
        print("Both Ruby artifacts already verified.")
        return
    source = download(args.work)
    if args.download_only:
        print(f"Verified Subtitle source files at {source}")
        return
    converter = args.llama_cpp / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise ValueError(f"Missing official converter {converter}. See docs/RUBY_ASR.md.")
    commit = subprocess.check_output(["git", "-C", str(args.llama_cpp), "rev-parse", "HEAD"],
                                     text=True).strip()
    if commit != CONVERTER:
        raise ValueError(f"Expected llama.cpp b12719 ({CONVERTER}), found {commit}")
    sys.path.insert(0, str(args.llama_cpp / "gguf-py"))
    summary = inspect_source(source)
    source_files = json.loads((args.work / REVISION / "source-hashes.json").read_text(encoding="utf-8"))
    manifest.update(source=summary, source_files=source_files, converter=commit)
    args.output.mkdir(parents=True, exist_ok=True)
    for destination in missing:
        role = "projector" if destination == projector else ("Q5_K_M" if args.q5 else "Q8_0")
        # A fresh directory keeps converter naming conventions and partial
        # writes out of discovery. Publish each verified result independently.
        with tempfile.TemporaryDirectory(dir=args.work) as temporary:
            stage = Path(temporary)
            precision = "q8_0" if role == "Q8_0" else "bf16"
            cmd = [sys.executable, str(converter), str(source), "--outtype", precision,
                   "--model-name", "Ruby-ASR-1.7B-Subtitle", "--outfile", str(stage / "output.gguf")]
            if role == "projector":
                cmd.append("--mmproj")
            subprocess.run(cmd, check=True)
            outputs = list(stage.glob("*.gguf"))
            if len(outputs) != 1:
                raise ValueError(f"Expected one converted GGUF, got {outputs}")
            result = outputs[0]
            if role == "Q5_K_M":
                inspect_gguf(result, "BF16", summary)
                quantized = stage / "fallback.gguf"
                subprocess.run([str(args.quantizer), str(result), str(quantized), role], check=True)
                result = quantized
            record = inspect_gguf(result, role, summary)
            result.replace(destination)
            manifest["files"][destination.name] = record
            save(manifest_path, manifest)
            print(f"Verified {destination.name}: {record}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llama-cpp", type=Path, default=DEFAULT_WORK / "llama.cpp-b12719")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--output", type=Path, default=ROOT / "models" / "ruby-asr")
    parser.add_argument("--quantizer", type=Path,
                        default=ROOT / ".runtime/llama-b12719-cuda12/llama-quantize.exe")
    parser.add_argument("--q5", action="store_true", help="Prepare the optional Q5_K_M decoder")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify-only", action="store_true")
    mode.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        prepare(args)
    else:
        from filelock import FileLock
        args.work.mkdir(parents=True, exist_ok=True)
        with FileLock(args.work / "prepare.lock", timeout=0):
            prepare(args)


if __name__ == "__main__":
    main()
