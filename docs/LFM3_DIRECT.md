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
