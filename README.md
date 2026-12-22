# Video Translate — Japanese → English live/VOD subtitles

Windows-oriented local video translation project with **interchangeable speech recognition and translation models**, English-only subtitles, and an embedded MPV player.

[![CI](https://github.com/KarimPai/video-translate-main/actions/workflows/universal-checks.yml/badge.svg?branch=main)](https://github.com/KarimPai/video-translate-main/actions/workflows/universal-checks.yml)

The `main` branch includes Ruby-ASR and the optional speech upgrades. Models run locally; YouTube playback requires network access.

## Features

- **Sources:** YouTube livestreams and VODs; the CLI also accepts local media files.
- **Playback:** MPV hardware decoding, video-quality choices (360p, 480p, 720p, 1080p), VOD seeking, pause/resume, fullscreen, and subtitle synchronization.
- **GUI:** PySide6 application with YouTube URL entry, ASR/translator selectors, embedded video, controls, and diagnostics/console views.
- **Speech detection:** Silero VAD, with adjustable splitting and buffering.
- **ASR and translation:** Independently selectable local models (see the backend table below).
- **Quality safeguards:** Japanese glossary/nickname support, contextual translation, constrained retries, output filtering, and session subtitle caching.
- **Optional diagnostics:** Runtime logs and NVIDIA GPU memory observations when the required package is installed.

## Supported backends

| Type | Backend ID | Model / runtime |
| --- | --- | --- |
| ASR | `haas` (default) | Haas-ja-v1.0 / speech.cpp (Vulkan) |
| ASR | `haas15` | Haas-ja-v1.5 / speech.cpp 0.20.0 (Vulkan) |
| ASR | `haas-dialogue` | DeNA Haas Dialogue / speech.cpp (experimental local GGUF) |
| ASR | `qwen3-asr` | Qwen3-ASR 1.7B / llama.cpp (CUDA), matching audio projector required |
| ASR | `ruby-asr` | Ruby-ASR 1.7B Subtitle / llama.cpp (CUDA), matching BF16 audio projector required |
| ASR | `kanaria` | Kanaria v1.0 CPU ONNX (optional) |
| ASR | `nemotron-dialogue` | Nemotron 3.5 JA Dialogue via speech.cpp (optional) |
| ASR | `whisper` | Whisper Large-v3 Turbo / faster-whisper |
| Translation | `gemma4` (default) | Gemma 4 E4B / llama.cpp |
| Translation | `plamo` | PLaMo 3 Translate 2B / llama.cpp |
| Translation | `plamo08b` | PLaMo 3 Translate 0.8B / llama.cpp |
| Translation | `plamo8b` | PLaMo 3 Translate 8B / llama.cpp |
| Translation | `hymt` | Hy-MT2 7B / llama.cpp |
| Translation | `hymt3` | Hy-MT3 1.8B Q8_0 / llama.cpp |

Available combinations depend on installed model files, compatible executables, and available memory. The defaults above refer to the repository configuration, not necessarily your private `config.toml`.

```text
Video/audio → Silero VAD → selected ASR → selected translator → English subtitles
                                                               ↓
                                                     MPV / terminal / web
```

This is a single-ASR pipeline: choosing one backend does not automatically run another for reconciliation.

## Requirements

- **Python 3.12+** and [uv](https://docs.astral.sh/uv/). Install `--extra vad` for external CPU Silero ONNX without Whisper.
- **Windows** for the bundled Qt/MPV embedding and process-management implementation.
- [FFmpeg](https://ffmpeg.org/) and [MPV](https://mpv.io/) available to the application; yt-dlp is installed in the project environment with its default EJS support.
- [Deno](https://deno.com/) `2.3+` available on `PATH` for YouTube extraction and MPV playback.
- The corresponding **speech.cpp Vulkan** runtime for Haas, **llama.cpp CUDA** `llama-server` for GGUF backends, and/or **faster-whisper** for Whisper.
- Locally available model files matching whichever ASR and translation backends are selected.
- A compatible GPU and sufficient VRAM for GPU-enabled model combinations; offloading and performance are hardware-dependent.

**Models, the `.runtime/` executables, `.venv/`, and built `VideoTranslate.exe` are not shipped in this source repository.** There is no one-click Windows installer in this branch.

## Installation

From PowerShell on Windows:

```powershell
git clone https://github.com/KarimPai/video-translate-main.git
cd video-translate-main
uv sync --extra gui --extra diagnostics --extra asr
```

Before launching:

1. If you do not already have a local configuration, run `Copy-Item config.example.toml config.toml` in PowerShell (the GUI also creates it if absent). Set model and runtime paths for your machine. Keep `config.toml` private and untracked; do not overwrite your existing settings during updates.
2. Supply the Haas model and compatible speech.cpp executable if using the default ASR backend.
3. For updated runtimes run `uv run --no-sync python scripts/install_windows_runtimes.py` on Windows; it installs speech.cpp 0.20.0 and llama.cpp b13595 CUDA 12.4 in separate verified directories. Existing explicit private paths are unchanged. See [December maintenance and optional backends](docs/MAINTENANCE_20261222.md).
4. Confirm that FFmpeg and MPV are available, and Deno `2.3+` is on `PATH`. `uv sync` installs the project-managed yt-dlp executable and compatible `yt-dlp-ejs` package used by both extraction and MPV's YouTube hook.

## Configuration

Experimental Haas checkpoint, keyword, speech enhancement and lightweight Silero ONNX options: [upgrade guide](docs/SPEECH_UPGRADES_20261130.md). Existing defaults are unchanged.

Use [`config.example.toml`](config.example.toml) as the reference for supported settings. Backend-specific overrides belong under `[asr.<backend>]` and `[translate.<backend>]`.

For example, to select Qwen3-ASR and PLaMo 2B in an existing local configuration, update its `[models]` section:

```toml
[models]
asr_backend = "qwen3-asr"
translate_backend = "plamo"
```

- Configure `[asr.qwen3-asr]` with a compatible GGUF model, its matching `mmproj_path`, and server executable. If multiple checkpoints exist, explicitly select the matching model/projector pair. Japanese decoding (`language = "ja"`) is the default; set `language = "auto"` for automatic detection if English dialogue or game audio produces false Japanese text.
- Ruby-ASR is a separate Subtitle-only backend: run `uv run python scripts/prepare_ruby_asr.py` to prepare the pinned decoder and matching BF16 projector, then select `ruby-asr` in the GUI or `[models]`. It uses native automatic language detection and does not inject contextual hints; preparation prerequisites and runtime limitations are in [the Ruby-ASR guide](docs/RUBY_ASR.md).
- Configure `[translate.plamo]` with the desired PLaMo 2B model and compatible llama.cpp runtime. PLaMo 8B uses `[translate.plamo8b]`.
- Both PLaMo backends use native translation style without a custom style prompt; glossary, context and decoding settings are retained.
- Hy-MT3 uses Tencent's official English translation template and sampling parameters with a subtitle-sized default of 512 output tokens (explicit profile settings still win). Put the official GGUF at `models/hy-mt/Hy-MT3-1.8B-Q8_0.gguf` and select `hymt3`; it uses one slot, Flash Attention, and Q8 KV cache. After selecting `hymt3` in `config.toml`, `uv run python -m auto_translate.models` verifies the configured file, checks the Hugging Face cache, and downloads only if needed. Hy-MT2 remains available as `hymt`.
- Silero VAD runs on CPU by default. Adaptive thresholding is optional; fixed thresholding is the default.
- `glossary.toml` stores names and terminology. GPU and playback settings can be adjusted in the local configuration.

## Run

**GUI:**

```powershell
uv run python -m auto_translate.gui_bootstrap
```

Paste a YouTube livestream or VOD URL, select the desired backends/video quality, and start playback. The GUI starts a separate backend process and embeds MPV.

**CLI — list registered backends:**

```powershell
uv run video-translate --list-backends
uv run video-translate --list-models
```

**CLI — translate with MPV playback:**

```powershell
uv run video-translate "https://www.youtube.com/watch?v=VIDEO_ID" --mpv --video-quality 720
```

**CLI — select models explicitly:**

```powershell
uv run video-translate "https://www.youtube.com/watch?v=VIDEO_ID" --mpv --asr-backend qwen3-asr --translate-backend plamo
```

Ruby-ASR Subtitle with PLaMo 2B:

```powershell
uv run video-translate "https://www.youtube.com/watch?v=VIDEO_ID" --mpv --asr-backend ruby-asr --translate-backend plamo --asr-language auto
```

Use `uv run video-translate --help` for playback, live/VOD, model-path, and diagnostics options. The CLI accepts a local media path as its positional source argument.

## GUI executable (optional)

`VideoTranslate.spec` describes a PyInstaller **GUI-only** bundle. It intentionally excludes the ASR, translation, and CUDA inference engines. The packaged GUI still needs a project installation, its `.venv`, external model files, and runtime executables.

For developers with PyInstaller installed:

```powershell
uv run --with pyinstaller python -m PyInstaller --noconfirm VideoTranslate.spec
```

The expected output is under `dist/VideoTranslate/`. Packaging and GPU behavior should be tested on the target Windows machine; a successful build is not a guarantee of a working model environment.

## Development and tests

Routine CPU-oriented regression checks (PowerShell):

```powershell
Remove-Item Env:VIDEO_TRANSLATE_RUN_REAL_MODELS -ErrorAction SilentlyContinue
uv sync --locked --group ci --extra gui --extra asr
uv run --locked --group ci ruff check src tests
uv run --locked --group ci python -m compileall -q src tests
uv run --locked --group ci --extra gui --extra asr python -m pytest -q
```

GitHub Actions runs lint and compilation checks, plus CPU test suites on Windows and Ubuntu for pushes and pull requests to `main`. The default pytest suite excludes the two real-model test modules; `tests/conftest.py` also blocks real llama-server process launches unless explicitly enabled.

Real-model integration tests are optional and require the appropriate installed models, executables and sufficient GPU memory. Run them intentionally and separately from routine checks:

```powershell
$env:VIDEO_TRANSLATE_RUN_REAL_MODELS = "1"
try {
    uv run --group ci --extra gui --extra asr python -m pytest -q tests/test_model_switching.py tests/test_e2e_runtime.py
} finally {
    Remove-Item Env:VIDEO_TRANSLATE_RUN_REAL_MODELS -ErrorAction SilentlyContinue
}
```

Do not enable real-model tests when GPU resources are constrained. CPU tests do not establish real-world translation quality, playback stability or VRAM requirements.

## Benchmarks and quality evaluation

Benchmarks are separate from routine regression tests and normal playback. They use fixed clips and model settings to compare ASR, translation and segmentation.

- [holoGTA stress-test benchmark](docs/HOLOGTA_BENCHMARK.md): repeatable full-pipeline comparisons.
- [Japanese ASR reference workflow](docs/HOLOGTA_ASR_REFERENCE.md): 30 fixed review windows and human-verified CER scoring.
- [Qwen checkpoint comparison](docs/QWEN_JA_AB.md): standard versus Japanese fine-tuned Qwen ASR.
- [Additional controlled experiments](docs/): vocabulary, segmentation, crosstalk and truncation recovery.

For translator-only comparisons on identical saved Japanese transcripts, the existing benchmark runner accepts a CSV column and bypasses ASR:

```powershell
uv run python scripts/benchmark_video.py --transcripts benchmarks/reference/working/hologta_30_review.csv --transcript-column haas_ja --mt hymt3 plamo --stream-title "HoloGTA stress test"
```

This mode measures latency, sampled total VRAM, empty/invalid outputs and exact glossary-name retention. Hy-MT3 uses a fixed seed (`42`) with the recommended sampling settings for repeatability. It does not score translation accuracy or hallucinations without human-verified English references.

Generated benchmark runs are ignored by Git. Preserve the reference manifest and manually verified transcripts. Cue counts, model agreement and output length alone are not accuracy measurements.

## Diagnostics

Use the GUI Console/Diagnostics views and generated `logs/` files to investigate playback, model startup and translation failures. Model loading can consume significant RAM, VRAM and CPU. Optional NVIDIA GPU observations require the diagnostics dependency.

## Notes and limitations

- The application is aimed at **Japanese speech → English subtitles**. Translation, nickname recognition, and subtitle timing remain model-dependent; they are not guaranteed error-free.
- Hardware acceleration and all-GPU model combinations are limited by available VRAM. Larger GGUF models may offload only some layers.
- The optional `[name_fusion]` contextual-name feature is experimental and **disabled by default**.
- A missing model, missing external executable, invalid configuration path, or incompatible GPU/runtime can prevent startup.
- No measured quality or performance claim is implied by the existence of a backend or a passing mocked unit test.

## Project layout

```text
src/auto_translate/
  asr/                Speech recognition backends
  translate/          Translation backends and shared text checks
  vad/                Speech detection
  output/             MPV, terminal and web subtitle output
  ...                 GUI, pipeline, configuration and runtime management
tests/                Automated regression and optional integration tests
scripts/              Benchmark tools and shared evaluation metrics
benchmarks/reference/ Fixed evaluation-window manifest
benchmarks/runs/      Local generated benchmark results (ignored)
docs/                 Evaluation guides and experiment reports
config.example.toml   Example configuration
glossary.toml         Names and terminology
VideoTranslate.spec   Optional GUI-only packaging
pyproject.toml        Dependencies and tooling
uv.lock               Locked dependencies
```

Local configuration, model files, runtime binaries, virtual environments and logs are not tracked.

## Updating an existing checkout

From the project directory:

```powershell
git pull --ff-only origin main
uv sync --locked --extra gui --extra diagnostics --extra asr --extra vad
```

If local tracked changes prevent a fast-forward update, review or back them up before resetting. Keep your private configuration, model files and runtime binaries.

### Maintenance upgrade (2026-12-22)

See [December 22 maintenance](docs/MAINTENANCE_20261222.md) for dependency changes, Windows runtime installation and optional ASR/MT backends.

### Historical maintenance upgrade (2026-12-02)

The [llama.cpp b12912 release](https://github.com/ggml-org/llama.cpp/releases/tag/b12912) provides Windows x64 CUDA 12 and matching CUDA 12.4 DLL archives. Extract both to a separate `.runtime/llama-b12912-cuda12/` directory, and confirm `llama-server.exe --version` and `--list-devices` before changing `server_path` in `[translate]`, `[asr.qwen3-asr]`, and `[asr.ruby-asr]` where present. Keep the old runtime and existing private settings for rollback. The directory named b12719 may contain a different build (the Ruby guide recorded b12774); the executable version is authoritative. Do not change the pinned Ruby converter, quantizer or model provenance solely because the inference server changes. Test the existing Ruby decoder/projector pair on a short clip before accepting a new server.

To resolve and install the available Python package upgrades on a networked machine, without adding models or globally installing packages:

```powershell
uv lock --upgrade-package "pyside6==6.12.1" --upgrade-package "ctranslate2==4.9.1" --upgrade-package "huggingface-hub==2.5.0"
uv sync --locked --group ci --extra gui --extra diagnostics --extra asr --extra vad
uv run --locked --group ci ruff check src tests
uv run --locked --group ci --extra gui --extra asr --extra vad python -m pytest -q
```

Review `uv.lock` and verify the resulting environment before committing any resolver changes. Ruby preparation dependencies are already declared in the lock; include `--extra ruby-prep` when synchronizing that environment. There is no need to prepare or redownload an already verified model. The current pinned runtime and Python versions are documented above and in the December maintenance guide. The new sample GPU reserve settings are opt-in for existing private configurations; check available memory before adopting them.

### LFM3 Audio 2B (experimental direct speech translation)

Select `lfm3-direct` in the ASR dropdown. The translation model is bypassed; existing model selections are preserved for other backends. See [LFM3 setup](docs/LFM3_DIRECT.md).
