# December 22 maintenance and optional models

Run from the repository on Windows x64:

```powershell
git pull --ff-only origin main
uv sync --locked --extra gui --extra diagnostics --extra asr --extra vad --extra kanaria
uv run --no-sync python scripts/install_windows_runtimes.py
```

The installer verifies the pinned upstream ZIP SHA-256 digests, stages the archives,
checks the executables and installs alongside existing runtimes. It does not edit
private config.toml. New defaults prefer b13595 CUDA 12.4; if not installed,
b12912 is retained as a compatibility fallback. Explicit paths take precedence.
For old installations update existing [translate] and applicable [asr.*] runtime
paths to `.runtime/llama-b13595-cuda12/llama-server.exe` and
`.runtime/speech-0.20.0/speech.exe` when ready. Do not update the Ruby converter pin.

Python lock: yt-dlp 2026.12.12, EJS 0.9.0, CTranslate2 4.9.4 and huggingface-hub
2.8.0. PySide6, Whisper, Silero and ONNX Runtime were already current at review.
MPV 0.42.0 is available externally from the official MPV release; the local
installed MPV/FFmpeg/Deno versions are not controlled by this source tree.

## Optional PLaMo 0.8B

Download the official GGUF and matching template into their own directory:

```powershell
uv run --no-sync hf download pfnet/plamo-3-translate-0.8b-GGUF plamo-3-translate-0.8b-Q4_K_M.gguf chat_template.jinja --local-dir models/plamo08b
```

Select PLaMo 3 Translate 0.8B or use [translate.plamo08b] model_path. Separate
discovery avoids confusing 0.8B and 8B. Optional adaptive_output_tokens starts
short captions with a smaller cap; the existing bounded retry remains.
Hy-MT3 and Granite quality upgrades were intentionally not pursued.

## Optional Kanaria CPU ASR

```powershell
uv run --no-sync hf download Parakeet-Inc/kanaria onnx/v1_0/encoder.q8.onnx onnx/v1_0/decoder.onnx onnx/v1_0/joiner.onnx onnx/v1_0/tokens.txt onnx/v1_0/model.json --revision v1.0 --local-dir models/kanaria
```

Select Kanaria — CPU. It uses optional CPU ONNX Runtime and Kaldi filterbanks,
greedy RNN-T decoding, per-utterance state, and cancellation with ONNX
RunOptions. The default encoder is INT8 and provider CPU only. No external
Python example is executed and no GPU model is loaded. Install --extra kanaria.
Set [asr.kanaria] model_path to the directory containing the four required files.
The first real Windows decode of downloaded weights is not established by unit
tests.

## Optional Nemotron Japanese Dialogue

Select Nemotron 3.5 — JA Dialogue with speech.cpp 0.20.0; its built-in model name
is `nemotron-3.5-asr-streaming-0.6b-ja-dialogue`. Or pull it in advance:

```powershell
.runtime/speech-0.20.0/speech.exe pull nemotron-3.5-asr-streaming-0.6b-ja-dialogue
```

The existing utterance-based speech-server interface, safety filters, and
seek/recovery paths are shared; no Haas-only vocabulary or enhancement fields
are sent. This does not yet provide incremental partial subtitles. The default
selected models remain unchanged.

## Optimizations

* Long-lived HTTP connection pools for deadline-sensitive local speech/MT
  requests, with cancellation, wall-clock deadlines, and lifecycle cleanup.
* Context-aware conservative initial MT memory admission uses actual GGUF size
  and measured free GPU memory. Existing pressure relief checks remain.
* Respect backend-specific VOD fragment timeout and optional adaptive output
  cap in PLaMo.

No model benchmarks were requested or run. Runtime binaries and external
weights are not bundled or executed on the development machine.

## Haas-ja-v1.5 (after maintenance)

Select **Haas — v1.5** in the ASR dropdown (CLI: `--asr-backend haas15`).
The original Haas and the DeNA Dialogue model remain selectable. The new
profile uses the upgraded speech.cpp runtime and its Q6_K model by default:

```powershell
.runtime/speech-0.20.0/speech.exe pull haas-ja-v1.5:q6_k
```

The download can also be handled by speech.cpp on first start. A local,
compatible v1.5 GGUF can be supplied through the model path field. In
`[asr.haas15]`, set `haas_transcript_mode = "intended"` for the cleaned
transcript style; the default is verbatim. Optional `haas_chunk_size_ms = 80`
or `160` and `haas_right_context_ms = 640` enable native chunked decoding.
The right context must be a multiple of 80 ms between 0 and 1040.
The pipeline still sends completed VAD utterances, not ongoing audio; this is
not incremental live subtitle streaming. Speaker focus is opt-in with
`haas_focus_voice_path = "path/to/voice.gguf"` (or a clean reference WAV);
it may omit other speakers and is inappropriate for general group streams.
The default playback behavior, legacy configurations and models stay intact.
