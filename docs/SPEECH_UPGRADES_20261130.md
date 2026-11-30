# Experimental speech upgrades (2026-11-30)

All changes are opt-in. The original Haas and bundled Silero Lite remain the
defaults. No dependency or lockfile change is required. Do not install torch,
torchaudio, GPU ONNX Runtime, or the official Silero Python package.

## Runtime and checkpoint

Download the Windows Vulkan build of speech.cpp 0.11.3 from
https://github.com/nyosegawa/speech.cpp/releases/tag/v0.11.3
into a separate versioned folder, keeping the old binary for rollback.
Use the actual extracted speech.exe path below. Verify with `speech.exe --version`.
Do not overwrite your private config.toml or existing models.

DeNA's official dialogue checkpoint:
https://huggingface.co/dena-ai/Haas-ja-v1.0-dialogue
The official checkpoint is not itself a verified speech.cpp GGUF. Obtain a
compatible conversion and validate it with `speech.exe info <file.gguf>`
and `speech.exe asr <file.gguf> <test.wav>` before enabling it. No
unverified community file is downloaded automatically.

In your existing config.toml, merge the following into the appropriate
sections (do not create duplicate tables):

```toml
[asr.haas]
model_path = "haas-ja-v1.0"
speech_server_path = ".runtime/speech-0.11.3/speech.exe"

[asr.haas-dialogue]
# Use the actual verified GGUF file (or enter its path in the GUI).
model_path = "models/haas/Haas-616M-ja-dialogue-v1.0-Q8_0.gguf"
# Optional exact keyword spelling and phonetic readings:
# haas_keywords = ["みこち=ミコチ", "ラプ様=ラプサマ"]
# Optional experimental enhancement; may increase GPU use:
haas_noise_reduction = ""
```

Choose **Haas — DeNA Dialogue** from the ASR dropdown. The original Haas entry
remains separate. The Dialogue model path defaults to models/haas/Haas-616M-ja-dialogue-v1.0-Q8_0.gguf;
if the GGUF is missing, startup fails explicitly instead of falling back to original Haas.
The speech.cpp executable and device/thread settings are inherited from [asr.haas]
unless overridden in [asr.haas-dialogue]. Move any previous Dialogue checkpoint
setting out of [asr.haas] to preserve the original model selection.

Keywords use speech.cpp multipart fields, not free-form prompts. They remain
disabled unless explicitly configured. Test false insertions as well as
name recall. For RE-USE, set haas_noise_reduction to "near_field" or
"far_field" only after the baseline; the speech.cpp server then loads the
enhancement model. Enhancement runs after VAD segmentation in this
implementation; it cannot recover speech that VAD rejected.

## Silero 6.3 using existing CPU ONNX Runtime

Check `uv pip show onnxruntime`. The existing Whisper/asr extra already
includes CPU ONNX Runtime. If it is absent and you do not want Whisper,
install CPU onnxruntime separately (not the GPU variant); this is a local
optional dependency, not a change to the project's lockfile. Avoid using
`uv sync` without accounting for that extra local install.

From the project directory, download the upstream tagged model:

```powershell
New-Item -ItemType Directory -Force models/vad/silero-6.3 | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/snakers4/silero-vad/v6.3/src/silero_vad/data/silero_vad.onnx" -OutFile "models/vad/silero-6.3/silero_vad.onnx"
```

Merge this setting into the existing [vad] table:

```toml
[vad]
model_dir = "models/vad/silero-6.3/silero_vad.onnx"
```

The adapter uses a single CPU inference thread, retains recurrent state and
64 samples of audio context, and resets both on seeks. The existing
segmentation and dynamic threshold mechanisms are unchanged. Empty
model_dir restores Lite; missing or incompatible models fail explicitly.

## Test in stages

1. Original Haas + Lite, record baseline on the fixed holoGTA clip.
2. Original Haas with speech.cpp 0.11.3, no other changes.
3. Verified dialogue GGUF, same VAD and translator.
4. Native keywords, then separately Silero 6.3; recalibrate thresholds.
5. Optional RE-USE last. Measure peak VRAM, latency, speech loss and hallucinations.
6. Keep the preferred PLaMo or Gemma translator unchanged throughout ASR tests.

Use the existing benchmark documentation and human-verified references.
Do not equate more cues or fluent English with improved accuracy.
Run focused CPU tests with
`uv run --locked --group ci --extra asr python -m pytest -q tests/test_optional_speech_upgrades.py`
and the existing full regression suite before merging. Real-model Windows
Vulkan/ONNX validation is required separately. No checkpoint compatibility
or quality improvement is claimed until those tests pass.

Rollback by selecting Haas — Original, clearing model_dir, haas_keywords and
haas_noise_reduction, and restoring the previous speech_server_path.


## Dialogue recall-first VAD experiment

Dialogue now uses a session-only sensitive profile by default: bundled Lite Silero,
threshold at most 0.18, exit at most 0.10, minimum speech at most 96 ms, pause at
most 300 ms, at most two smoothing frames, and a 7-second soft / 8-second hard
cap (unless explicitly overridden via CLI). Dynamic threshold and VAD-negative
probing are disabled. Original Haas and other backends retain their own settings.
Set `[vad] haas_dialogue_sensitive = false` (as a TOML key inside the existing
[vad] section) to compare the shared settings and optional Silero 6.3 model.
Ten-second VAD coverage summaries and INFO-level ASR rejection reasons distinguish
segmentation gaps from rejected transcriptions; these are not speech ground truth.
No speculative missed-speech decoding has been enabled.
