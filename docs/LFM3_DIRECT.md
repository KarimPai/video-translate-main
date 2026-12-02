# LFM3 Audio 2B direct translation (experimental)

Audio is segmented with the existing VAD and sent to one local llama-server.
LFM3 returns English text directly. No Japanese transcript, PLaMo, second
inference server, TTS, or additional Python dependencies are needed. The
existing English sanitation, numeric normalization, seek generation, and
subtitle timing paths remain active. Japanese ITN and reading-aware name
correction cannot run on a direct English result.

Use llama.cpp b12912 (existing project runtime; upstream requires b11960 or
newer). Download the official files from
https://huggingface.co/LiquidAI/LFM3-Audio-2B-GGUF/tree/main into
`models/lfm3-audio/`:

- LFM3-Audio-2B-BF16.gguf
- mmproj-LFM3-Audio-2B-BF16.gguf

Combined weights ~4.04 GB; actual VRAM depends on runtime overhead.
Select `lfm3-direct` in the ASR dropdown or use
`--asr-backend lfm3-direct`. The MT selector is disabled in the GUI for this
backend. Other ASR/MT choices and private configuration are unchanged.
The optional `[asr.lfm3-direct]` profile can specify model and projector
paths, context size, and response timeouts. Q8_0 is an alternative decoder
with the same BF16 projector, subject to real runtime validation.

VAD uses the existing conservative game-audio defaults (shared explicit
settings/CLI still apply), with speculative negative probes disabled. No
previous subtitle text is fed back to the model. Native streaming Japanese
translation is not used. Mixed speech, name accuracy, non-speech rejection,
VRAM, and six-hour playback stability require a real-model smoke test.

## Decode quality and recovery

The default direct prompt asks for complete audible dialogue, English-only text,
neutral subjects, digits, and no sound descriptions. Scoped name spellings are
selected only from the existing host/cast glossary (disable with
`lfm3_name_hints = false`). They are advisory, never evidence of speech.
Token defaults are 256–1024, 64 tokens per audio second, and one unhinted retry
at the configured maximum within the original utterance deadline. If a full
translation remains unavailable, a validated complete-sentence prefix may be
published; no missing words are fabricated. A partial subtitle is not proof of
complete translation. Explicit noise labels and weak-VAD repeated sound-only
outputs are filtered conservatively. Actual accuracy and hallucination rates
still require listening to matched source audio. BF16 and VAD defaults are unchanged.

The source language is fixed to Japanese (`language = "ja"`), including when a
shared configuration or older LFM3 profile specifies `auto`. The language
constraint is prompt-based; LFM3 does not use the Qwen Japanese ASR assistant
prefix or a separate automatic language-classification step. Embedded spoken
English remains unchanged. This is not a hard acoustic language lock.
