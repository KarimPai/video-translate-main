# Ruby-ASR 1.7B Subtitle

Ruby-ASR is an optional Japanese/English recognizer that reuses the Qwen3 audio-server lifecycle and `/v1/chat/completions` transport. Its native request has an empty system turn followed by audio; Japanese furigana annotations are retained for evidence-gated name correction, but removed before text reaches translation. Context hints are not supported or injected.

## Artifacts and preparation

The supported source is [`hshispeech/Ruby-ASR-1.7B`](https://huggingface.co/hshispeech/Ruby-ASR-1.7B) at revision `22839f9416eeb4bf993e3f315d84cac33ab27a6f`. This checkout already contains a local decoder/projector pair whose pinned manifest passed integrity verification and whose actual runtime inference succeeded; no model download was needed. If those artifacts are absent, preparation uses the official llama.cpp converter at commit `22b99122e1dfe1d8a5175bfa2eaa8389699c0b92` (b12719). It selects only the `subtitle/` decoder shards, configuration, chat template, processor and tokenizer files; Verbatim weights and the separate CTC branch are excluded.

The output is written beneath `models/ruby-asr/` and ignored by Git:

- `Ruby-ASR-1.7B-Subtitle-Q8_0.gguf`
- `mmproj-Ruby-ASR-1.7B-Subtitle-BF16.gguf`
- `subtitle-manifest.json` with source revision and hashes, converter commit, tensor/tokenizer checks, and output hashes

The preparation script checks existing output files and local Hugging Face cache entries before fetching missing source files. It verifies source hashes, safetensors tensor-index mappings, expected architecture and prompt tokens; conversion results are staged and published only after GGUF architecture, tensor, tokenizer, precision and integrity checks pass. Rerunning the command resumes from verified source and output files. `--q5` prepares a Q5_K_M decoder fallback, but use it only if Q8_0 proves impractical; it shares the matching Ruby BF16 projector.

Before a first preparation, check for existing artifacts in the project rather than downloading another copy:

```powershell
Get-ChildItem 'models\ruby-asr' -ErrorAction SilentlyContinue
Test-Path '.runtime\ruby-preparation\22839f9416eeb4bf993e3f315d84cac33ab27a6f'
```

If the pinned converter checkout is not already present, obtain that exact official source revision and check it out detached:

```powershell
git clone --filter=blob:none --no-checkout 'https://github.com/ggml-org/llama.cpp.git' '.runtime\ruby-preparation\llama.cpp-b12719'
git -C '.runtime\ruby-preparation\llama.cpp-b12719' checkout --detach '22b99122e1dfe1d8a5175bfa2eaa8389699c0b92'
```

`huggingface-hub` is a project dependency and `filelock` is currently a locked transitive dependency. Ruby preparation uses an isolated uv dependency overlay for `safetensors`, so ordinary `uv sync` cannot remove its preparation dependency from the next invocation. The converter imports `gguf` from its checked-out `gguf-py` source. Check the cache first; the following preparation invocations resolve only the overlay from cache.

```powershell
uv run --offline --no-sync --with 'safetensors==0.8.0' --with 'filelock==4.2.12' python -c 'import safetensors, filelock'
uv run --offline --no-sync --with 'safetensors==0.8.0' --with 'filelock==4.2.12' python scripts\prepare_ruby_asr.py --download-only
uv run --offline --no-sync --with 'safetensors==0.8.0' --with 'filelock==4.2.12' python scripts\prepare_ruby_asr.py --llama-cpp '.runtime\ruby-preparation\llama.cpp-b12719'
uv run --no-sync python scripts\prepare_ruby_asr.py --verify-only
```

If the offline overlay reports that no cached wheel is available, stop rather than retrying online without checking/authorizing that download. The download-only step fetches only the pinned Subtitle source files; it does not download CTC/Verbatim weights or an alternative model.

## Runtime and configuration

Select `ruby-asr` in the GUI or set `asr_backend = "ruby-asr"` under `[models]`. Ruby defaults to automatic language detection, a 4096-token context, one inference slot, CUDA Flash Attention when enabled by the runtime, a 128-token minimum, a 1024-token maximum, and 80 output tokens per audio second. The duration-based budget is bounded by the configured context after reserving prompt and estimated audio-embedding capacity; it does not enlarge the context or KV cache. Explicit `[asr.ruby-asr]` token settings are honored. The 30-second per-utterance deadline is unchanged.

Ruby has independent VOD/live VAD defaults: onset/exit `0.28/0.16`, 120 ms minimum speech, 350 ms minimum silence, 300 ms padding, and an 8-second soft / 10-second hard utterance cap; dynamic VAD is enabled and negative probing is disabled. Set `ruby_vad_live_soft_cap_s` and `ruby_vad_live_hard_cap_s` separately for livestream tuning. Explicit Ruby VAD profile values take precedence over shared `[vad]` values; legacy shared caps and 400 ms silence defaults use Ruby's shorter defaults. Custom shared values remain fallback settings. The Ruby cap encourages natural pauses while keeping long audio windows recoverable; short replies still use the project's existing short-speech handling.

If the larger output allowance still reaches `finish_reason=length`, Ruby makes at most one recovery action: an acoustic low-energy split with 120 ms overlap, under the original absolute deadline. It validates each segment, filters incomplete furigana, aligns readings to the returned surface, and only trims a clear lexical overlap; common repeated reactions are kept. It does not recursively retry or publish guessed text. Optional debug logs include raw output, clean surface/readings, requested/consumed tokens and finish reason, recovery decisions, accepted/rejected name candidates, ITN changes and translation input.

Name correction uses aligned pronunciation, grammatical evidence and known talent context. The metadata cast is supporting evidence, not a whitelist. Carefully bounded contextual fallbacks cover repeated personal references and title/honorific cues; ambiguous unannotated numbers still require independent name evidence. The `ラプター`/Laplus and `168`/Iroha forms are candidates, not global replacement rules; number units, unsupported English terms and unannotated numbers are preserved. Numeric normalization applies only where the Japanese text provides a clear number boundary or counter. PLaMo receives annotation-free Japanese surface text and continues to use the normal translation glossary; that glossary is never copied wholesale into Ruby's native prompt.

Configure PLaMo independently under `[translate.plamo]`; do not run Qwen and Ruby simultaneously on the GPU.

The legacy configured runtime directory is `.runtime/llama-b12719-cuda12/`. A previously inspected executable reported `1.1.0-dev`, build `12774`, commit `171527522` (Windows x86_64); verify the actual local executable rather than inferring the build from the folder. The default inference server is now `.runtime/llama-b12912-cuda12/llama-server.exe`; explicit `server_path` settings take precedence. The README describes installation and rollback. Keep the pinned converter and quantizer separate. That version check does not establish Ruby architecture compatibility: the server must load the prepared decoder and its matching projector before compatibility, inference quality, latency, or VRAM claims can be made. Keep the two Ruby files together; registry startup verifies their names, sibling location, pinned provenance and SHA-256 hashes. A Qwen or Qwen-JA projector is rejected.

After preparation, verify backend discovery and launch a short existing Japanese clip before longer playback:

```powershell
uv run --no-sync video-translate --list-backends
uv run --no-sync video-translate --list-models
uv run --no-sync video-translate '.\path\to\existing-japanese-audio.wav' --asr-backend ruby-asr --translate-backend plamo --asr-language auto
uv run --no-sync python -m auto_translate.gui_bootstrap
```

The Q5 fallback should be prepared only after a measured Q8_0 memory or performance problem:

```powershell
uv run --offline --no-sync --with 'safetensors==0.8.0' --with 'filelock==4.2.12' python scripts\prepare_ruby_asr.py --llama-cpp '.runtime\ruby-preparation\llama.cpp-b12719' --q5
```