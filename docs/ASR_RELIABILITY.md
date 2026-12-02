# ASR reliability and recovery

This branch retains the existing Haas Dialogue backend, shared ITN, Qwen
post-ASR name correction, translation model selection and English-only overlay.
No additional ASR model is loaded during ordinary playback.

## Qwen production settings

Default policy, overridable in the existing [asr.qwen3-asr] profile:

~~~toml
qwen_reliable_decode = true
qwen_token_min = 96
qwen_token_max = 256
qwen_tokens_per_second = 20.0
qwen_recovery_attempts = 1
qwen_recover_empty_short = true
# Optional; verify the installed server before enabling:
# qwen_repeat_penalty = 1.05
# qwen_dry_multiplier = 0.5
~~~

The initial cap is clamp(32 + duration * 20, 96, 256). For a length
termination, validated complete sentences or independent dialogue before a
long mechanical loop are retained. Incomplete unpunctuated text without a
verified loop is not guessed. If no safe prefix exists, one context-free
full-window retry may run under the original deadline. It does not recursively
retry at 512 tokens or launch a second split/fallback sequence.

The same allowance covers short-empty, optional mechanical-rejection and
context-echo recovery. Short empty retry requires non-probe VAD confidence
>=0.65 for 0.8–3 seconds of audio, or >=0.85 for 0.25–0.8 seconds,
finite nontrivial signal energy and a remaining deadline; it changes padding
and disables contextual hints. These acoustic
conditions are screening signals, not proof of dialogue. Existing mixed-language
window recovery is separate and remains bounded by the pipeline's deadline.
Transport recovery still has its own reduced retry/restart path; it is not
disabled by the content retry allowance.

Partial recovery is logged, but it is not a forced alignment: retained text
still belongs to the original source window. No translated text is used as ASR
evidence. The new token budget and retry policy have not been measured on the
holoGTA recording. Set qwen_reliable_decode=false to restore the old policy.

The Qwen VOD default soft/hard caps are 12/14 seconds when the corresponding
VAD settings have not been explicitly supplied. The Qwen-specific live cap and VAD threshold now use backend
profile settings (10 seconds and 0.28 by default). Existing explicit VOD
14/16 second settings continue to win. Base Haas retains its existing 0.28 fallback threshold behavior when
the global threshold is not explicit. Haas Dialogue remains a separate backend.

## Haas stream vocabulary

The existing haas_keywords setting is unchanged. Optional haas_context_keywords
accepts verified written=reading pairs. Up to six written terms present in
the stream's host/cast/title/channel metadata are added to the manual list.
No reading is fabricated; an empty list changes nothing. Do not copy an entire
glossary into these settings. For example, in the existing Haas profile:

~~~toml
haas_context_keywords = ["白上フブキ=しらかみふぶき", "さくらみこ=さくらみこ"]
~~~

## Diagnostics (manual commands, not executed as part of this change)

CPU-only tests:

~~~powershell
uv run pytest -q tests/test_qwen_reliable_decode.py tests/test_vod_caption_diagnostics.py
uv run pytest -q
~~~

Optional audio diagnostic, not required for the unit tests:

~~~powershell
uv run python scripts/compare_haas_qwen_windows.py hologta-stress-test.flac --model qwen3-asr --window HG05 HG06 HG10 HG11 HG13 --qwen-reliability
~~~

A/B/B/A compares identical PCM twice per policy. Add
--dialogue-on-qwen-failure to re-decode only rejected Qwen windows using Haas
Dialogue after all previous models are closed. No automatic live secondary-model
fallback is introduced; simultaneous GPU residency is unverified.

The caption diagnostic can compare an existing ASR JSONL report with Japanese
VOD JSON3 captions. It attempts manual captions first, then automatic captions,
or accepts a local JSON3. Set the actual clip's VOD offset (zero only for a
full VOD). It does not modify subtitles or use captions for automatic correction.

~~~powershell
uv run python scripts/compare_vod_captions.py PATH_TO_ASR_JSONL --json3 PATH_TO_JA_JSON3 --offset-s 5100 --out caption_review.jsonl
~~~

Alternatively supply --url VOD_URL instead of --json3. Caption coverage and
agreement are review signals, not CER or ground truth. Human-verified Japanese
reference text is still required for genuine accuracy measurement.

## Verification limits

The installed llama-server b12719 multimodal streaming/cancellation behavior
and sampler controls must be verified on the actual Windows installation.
Sampler options remain unset by default. Existing HTTP deadline cancellation is
preserved; no unverified streaming token cancellation is enabled. The speech.cpp
RE-USE subcommand and GPU memory for concurrent ASR remain unverified.
