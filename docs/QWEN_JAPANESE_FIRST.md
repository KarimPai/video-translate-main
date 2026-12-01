# Qwen Japanese-first recognition

## Why forced Japanese was not taking effect

The legacy shared [asr] language="auto" overrode the AsrConfig default. Qwen's
effective profile now defaults to ja independently. GUI selection uses that
profile too. An explicit [asr.qwen3-asr] language="auto" or CLI
--asr-language auto still opts out. Normal forced-JA requests send the assistant
prefill language Japanese<asr_text>; diagnostic probes and mixed-language rescue
remain automatic by design. Forced decoding can hallucinate Japanese on English
or noise; it is not language identification.

## Effective Qwen defaults

~~~toml
[asr.qwen3-asr]
language = "ja"
qwen_context_bias = true
qwen_cache_prompt = false
qwen_flash_attention = true
qwen_verify_hints = false
qwen_live_max_utterance_s = 10.0
qwen_vad_threshold = 0.28
~~~

Do not duplicate an existing TOML section. The Qwen live cap and onset override
legacy shared 7s/0.24 settings; configure these Qwen-specific fields to change
them. The existing extension remains in effect (normally 1s for live), and
explicit VOD caps remain respected. --vad-threshold takes precedence for VOD.
No other backend's VAD setting is changed. The longer live cap is not a fixed
chunk duration: existing adaptive pause splitting still applies.

Only names from the profiled host and cast are passed, with up to one
unambiguous alias per talent (at most eight terms / 220 characters). Generic
GTA vocabulary and other topic terms remain available to translation and
other existing consumers, not Qwen production recognition. Full metadata,
prior transcripts and the complete glossary are not passed. The actual
hint list appears in the startup log. List-like prompt echoes
are sent through the existing independent recovery path. Optional
qwen_verify_hints=true compares an accepted cue containing a hinted spelling
with one unhinted decode and conservatively uses the unhinted candidate if
valid. It shares the existing content retry allowance and deadline. This does
not establish the correct transcript, and is off until audio-grounded scoring.
Subsecond empty-speech recovery accepts 0.25–0.8s only with >=0.85 VAD confidence;
0.8–3s still uses >=0.65. No speculative VAD-negative retry is added.

The Qwen name correction table can be extended in glossary.toml under
[qwen_name_confusions."<canonical talent>"]. Explicit reviewed pairs only;
readings/homophones alone cannot safely establish a confusion. Existing
honorific, recent independent mentions, VAD and boundary checks remain.

## Verified audio comparison

Prepare the existing review CSV/WAVs if they are not already available:

~~~powershell
uv run python scripts/prepare_asr_reference.py prepare hologta-stress-test.flac --extract-audio
~~~

Do NOT overwrite existing human corrections. Listen to each chosen WAV,
enter the actual Japanese words and mark speech_present and verification_status.
Use at least 15–20 reviewed windows, including English-only and noise windows
for which there is no Japanese speech. If no Japanese speech is present,
mark speech_present=no and leave reference_ja blank.

The original score command remains available:

~~~powershell
uv run python scripts/prepare_asr_reference.py score
~~~

Compare the exact verified audio across language and runtime settings:

~~~powershell
uv run python scripts/score_qwen_variants.py --sheet benchmarks/reference/working/hologta_30_review.csv --audio-dir benchmarks/reference/working/audio --out qwen_accuracy.json --variants auto ja ja_cache ja_no_flash
~~~

For hint experiments use scene-specific reviewed --vocabulary, --variants
ja ja_hint ja_verify and repeatable --name options for exact name recall and
false-insertion counts. The script reports CER per pass, missing speech,
false Japanese speech, decode time and repeat disagreements. It never marks
a reference verified and refuses a sheet with zero verified rows. Every
variant loads one ASR only, with no MT model. This is an ASR-only comparison;
short-reply VAD recovery and production segmentation are not measured here.

## Projectors and model research

Standard Qwen uses its matching BF16 projector when available. An explicitly
selected Qwen3-ASR-1.7B-JA-Q8_0 decoder now supports matching JA BF16/F16
projector filenames, if a properly converted file from the exact JA weights
is present. No base-model projector is substituted. The published JA GGUF
artifact located during review uses Q8_0; no verified higher-precision JA
projector was located or produced here. Do not rename a different projector
to bypass identity checks. Source weights:
https://huggingface.co/neosophie/Qwen3-ASR-1.7B-JA

Ruby-ASR is a research candidate, not a production backend. Its author
reports improved Japanese raw CER; the published Transformers/vLLM
subtitle variant emits furigana bracket notation. The GGUF conversion,
audio projector and plain-text parser need separate validation before it
can replace Qwen on an 8GB GPU.
https://huggingface.co/hshispeech/Ruby-ASR-1.7B

llama.cpp documents assistant prefill and cache_prompt. These changes have
not been validated against actual b12719 inference or measured on the
local RTX GPU. Disable Flash Attention only as a controlled variant; it
remains enabled by default. Repeat penalty and DRY remain unset.

## Regression tests

~~~powershell
uv run pytest -q tests/test_qwen_japanese_defaults.py tests/test_qwen_runtime.py tests/test_qwen_reliable_decode.py tests/test_qwen_vocabulary.py tests/test_qwen_name_correction.py
uv run pytest -q
~~~

No reference text, model files, or local config.toml was modified. No audio
benchmarks were run in the GitHub editing environment.
