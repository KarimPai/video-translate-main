"""Load config.toml into typed dataclasses with backend-agnostic model selection.

The [models] section chooses which ASR and translation backends to use.
Backend-specific profiles live under [asr.<name>] and [translate.<name>].
"""

import logging
import math
import tomllib
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

logger = logging.getLogger(__name__)


VIDEO_QUALITY_HEIGHTS = (360, 480, 720, 1080)


def mpv_youtube_format(max_height: int, *, live: bool) -> str:
    """Choose max requested YouTube resolution, with lower-quality fallback."""
    if max_height not in VIDEO_QUALITY_HEIGHTS:
        raise ValueError(f"Unsupported video height: {max_height}")
    ceiling = f"[height<={max_height}]"
    if live:
        return (
            f"bv*{ceiling}[vcodec^=avc1][protocol^=m3u8]+ba[protocol^=m3u8]"
            f"/b{ceiling}[protocol^=m3u8]"
            f"/bv*{ceiling}+ba/b{ceiling}"
        )
    return (
        f"bv*{ceiling}[vcodec^=avc1][protocol=https]+ba[protocol=https]"
        f"/bv*{ceiling}[protocol=https]+ba[protocol=https]"
        f"/bv*{ceiling}[vcodec^=avc1][protocol^=m3u8]+ba[protocol^=m3u8]"
        f"/b{ceiling}[protocol^=m3u8]"
        f"/bv*{ceiling}+ba/b{ceiling}"
    )


@dataclass
class ModelsConfig:
    """Model selection — which backends to use."""

    asr_backend: str = "haas"
    translate_backend: str = "gemma4"
    vad_backend: str = "silero"


@dataclass
class IngestConfig:
    ytdlp_format: str = "bestaudio/93/best"
    cookies_from_browser: str = ""
    pitch_semitones: float = 0.0
    vod_max_audio_lead_s: float = 75.0

    def __post_init__(self):
        if not math.isfinite(self.vod_max_audio_lead_s) or self.vod_max_audio_lead_s < 0:
            raise ValueError("vod_max_audio_lead_s must be nonnegative")


@dataclass
class VadConfig:
    """Silero VAD configuration."""

    device: str = "cpu"
    threshold: float = 0.24
    neg_threshold: float = 0.16
    # Optional noise-adaptive onset/exit thresholds (default: fixed VAD).
    # Only confirmed idle frames contribute; adjustment never lowers sensitivity
    # below the configured baseline or changes an active speech segment.
    dynamic_threshold: bool = False
    dynamic_window_s: float = 30.0
    dynamic_update_s: float = 5.0
    dynamic_quantile: float = 0.80
    dynamic_noise_margin: float = 0.08
    dynamic_max_increase: float = 0.12
    min_silence_ms: int = 400
    speech_pad_ms: int = 300
    min_speech_ms: int = 120
    short_reply_ms: int = 80
    short_reply_probability: float = 0.85
    onset_ms: int = 20
    prob_smooth_frames: int = 3
    max_utterance_s: float = 14.0
    max_split_extension_s: float = 2.0
    live_max_utterance_s: float = 7.0
    live_max_split_extension_s: float = 1.0
    adaptive_split: bool = True
    adaptive_split_s: float = 5.0
    live_adaptive_split_s: float = 4.0
    adaptive_pause_ms: int = 180
    split_pause_min_ms: int = 120
    split_context_ms: int = 160
    fallback_s: float = 12.0
    fallback_min_s: float = 1.5
    fallback_min_db: float = -50.0
    model_dir: str = ""
    haas_dialogue_sensitive: bool = True  # legacy compatibility; no longer changes VAD
    log_coverage: bool = False

    def __post_init__(self):
        if not 0 <= self.neg_threshold <= self.threshold <= 1 or not 0 <= self.short_reply_probability <= 1:
            raise ValueError("Invalid VAD probability thresholds")
        if type(self.haas_dialogue_sensitive) is not bool or type(self.log_coverage) is not bool:
            raise ValueError("VAD profile and coverage switches must be boolean")
        if type(self.dynamic_threshold) is not bool:
            raise ValueError("vad.dynamic_threshold must be boolean")
        if (not math.isfinite(self.dynamic_window_s) or self.dynamic_window_s <= 0
                or not math.isfinite(self.dynamic_update_s) or not 0 < self.dynamic_update_s <= self.dynamic_window_s):
            raise ValueError("vad.dynamic_update_s must be positive and no longer than dynamic_window_s")
        if not math.isfinite(self.dynamic_quantile) or not 0 < self.dynamic_quantile < 1:
            raise ValueError("vad.dynamic_quantile must be strictly between 0 and 1")
        if (not math.isfinite(self.dynamic_noise_margin) or not 0 <= self.dynamic_noise_margin <= 1
                or not math.isfinite(self.dynamic_max_increase)
                or not 0 <= self.dynamic_max_increase <= 1):
            raise ValueError("vad.dynamic_noise_margin and dynamic_max_increase must be in 0..1")
        for key in ("min_speech_ms", "min_silence_ms", "short_reply_ms", "onset_ms", "prob_smooth_frames",
                    "max_utterance_s", "live_max_utterance_s", "adaptive_split_s", "live_adaptive_split_s",
                    "adaptive_pause_ms", "split_pause_min_ms", "fallback_min_s"):
            if not getattr(self, key) > 0:
                raise ValueError(f"vad.{key} must be positive")
        for key in ("speech_pad_ms", "split_context_ms", "max_split_extension_s", "live_max_split_extension_s", "fallback_s"):
            if not getattr(self, key) >= 0:
                raise ValueError(f"vad.{key} must be nonnegative")
        if not math.isfinite(self.fallback_s) or not math.isfinite(self.fallback_min_s):
            raise ValueError("vad.fallback_s and vad.fallback_min_s must be finite")
        if self.fallback_s > 0 and self.fallback_min_s > self.fallback_s:
            raise ValueError("vad.fallback_min_s cannot exceed vad.fallback_s when probing is enabled")
        if self.device != "cpu":
            raise ValueError("SileroVAD must use cpu to preserve GPU memory for the models and playback")


LLAMA_SERVER_PATH = ".runtime/llama-b13595-cuda12/llama-server.exe"


@dataclass
class LanguageFilterConfig:
    enabled: bool = False
    min_duration_s: float = 2.5
    max_window_s: float = 5.0
    drop_probability: float = 0.80
    max_japanese_probability: float = 0.12
    min_top_margin: float = 0.45

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("language filter enabled must be boolean")
        if not 1.0 <= self.min_duration_s <= 10.0:
            raise ValueError("language filter min_duration_s must be 1..10 s")
        if not self.min_duration_s <= self.max_window_s <= 15.0:
            raise ValueError("language filter max_window_s must be >= minimum and <=15 s")
        for name in ("drop_probability", "max_japanese_probability", "min_top_margin"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not 0.0 <= value <= 1.0:
                raise ValueError("language filter "+name+" must be between 0 and 1")


@dataclass
class GpuBudgetConfig:
    startup_headroom_gb: float = 0.25
    low_free_gb: float = 0.25
    emergency_free_gb: float = 0.25
    sample_interval_s: float = 3.0

    def __post_init__(self):
        values = (self.startup_headroom_gb, self.low_free_gb,
                  self.emergency_free_gb, self.sample_interval_s)
        if any(type(value) not in (int, float) for value in values):
            raise ValueError("GPU headroom settings must be numeric")
        if not (0 <= self.emergency_free_gb <= self.low_free_gb
                <= self.startup_headroom_gb <= 2
                and 0.5 <= self.sample_interval_s <= 30):
            raise ValueError("invalid GPU free-memory headroom settings")


@dataclass
class TranslateConfig:
    """Common translation settings shared across backends.

    Backend-specific overrides live in config under [translate.<backend_name>].
    """

    model_path: str = "models/gemma4/google_gemma-4-E4B-it-Q4_K_M.gguf"
    server_path: str = LLAMA_SERVER_PATH
    gpu_layers: int = -1
    context_size: int = 4096
    cuda_device: int = 0
    threads: int = 8
    max_tokens: int = 128
    adaptive_output_tokens: bool = False
    parallel_slots: int = 1
    temperature: float = 0.0
    top_k: int = 20
    top_p: float = 0.6
    repeat_penalty: float = 1.05
    seed: int | None = None
    context_lines: int = 6
    max_context_chars: int = 600
    context_max_gap_s: float = 15.0
    context_english: bool = False
    style: str = "Plain and concise"
    merge_fragments: bool = True
    merge_max_gap_s: float = 0.6
    merge_max_s: float = 16.0
    live_merge_margin_s: float = 1.5
    timeout_s: float = 30.0
    load_timeout_s: float = 300.0
    glossary: str = "glossary.toml"
    remove_fillers: bool = True
    collapse_repetitions: bool = True
    max_identical_cues: int = 2
    suppress_empty_translation: bool = True
    suppress_japanese_in_english: bool = True
    vod_merge_timeout_s: float = 5.0

    def __post_init__(self):
        # model_path may be empty for non-default backends (PLaMo, Hy-MT2, Hy-MT3) —
        # the backend factory or constructor will raise a clear error if needed.
        for name in ("server_path", "glossary"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"translate.{name} must be a nonempty path")
        # model_path must be a string but may be empty
        if not isinstance(self.model_path, str):
            raise TypeError("translate.model_path must be a string")
        if type(self.cuda_device) is not int or self.cuda_device < -1:
            raise ValueError("translate.cuda_device must be -1 (CPU) or a nonnegative CUDA device index")
        if type(self.gpu_layers) is not int or self.gpu_layers < -1:
            raise ValueError("translate.gpu_layers must be -1 (auto) or a nonnegative integer")
        if type(self.context_size) is not int or not 512 <= self.context_size <= 32768:
            raise ValueError("translate.context_size must be an integer in 512..32768")
        if type(self.context_lines) is not int or not 0 <= self.context_lines <= 20:
            raise ValueError("translate.context_lines must be an integer in 0..20")
        if type(self.max_context_chars) is not int or not 0 <= self.max_context_chars <= 4000:
            raise ValueError("translate.max_context_chars must be an integer in 0..4000")
        if type(self.max_tokens) is not int or not 16 <= self.max_tokens <= 4096:
            raise ValueError("translate.max_tokens must be in 16..4096")
        if type(self.adaptive_output_tokens) is not bool:
            raise ValueError("translate.adaptive_output_tokens must be boolean")
        if self.max_tokens >= self.context_size:
            raise ValueError("translate.max_tokens must leave room for input in context_size")
        if type(self.parallel_slots) is not int or self.parallel_slots not in (1, 2):
            raise ValueError("translate.parallel_slots must be 1 or 2")
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("translate.top_k must be a nonnegative integer")
        if self.seed is not None and (type(self.seed) is not int or self.seed < -1):
            raise ValueError("translate.seed must be -1 (random) or a nonnegative integer")
        for name, low, high in (("temperature", 0, 2), ("top_p", 0, 1), ("repeat_penalty", 1, 2)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not low <= value <= high:
                raise ValueError(f"translate.{name} must be in {low}..{high}")
        if type(self.max_identical_cues) is not int or self.max_identical_cues < 1:
            raise ValueError("translate.max_identical_cues must be a positive integer")
        if (type(self.context_max_gap_s) not in (int, float)
                or not math.isfinite(self.context_max_gap_s) or self.context_max_gap_s <= 0):
            raise ValueError("translate.context_max_gap_s must be finite and positive")
        for name in ("context_english", "merge_fragments", "suppress_empty_translation",
                      "suppress_japanese_in_english"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"translate.{name} must be boolean")
        if (type(self.merge_max_gap_s) not in (int, float) or not 0 <= self.merge_max_gap_s <= 3
                or type(self.merge_max_s) not in (int, float) or not 1 <= self.merge_max_s <= 30):
            raise ValueError("translate.merge_max_gap_s must be in 0..3 and merge_max_s in 1..30")
        if type(self.live_merge_margin_s) not in (int, float) or not 0 <= self.live_merge_margin_s <= 10:
            raise ValueError("translate.live_merge_margin_s must be in 0..10")
        if not isinstance(self.style, str) or len(self.style) > 40 or any(c in self.style for c in "【】\n"):
            raise ValueError("translate.style must be a short single-line string without 【】")
        for value in (self.timeout_s, self.load_timeout_s):
            if not math.isfinite(value) or value <= 0:
                raise ValueError("Translation timeouts must be finite and positive")
        if (type(self.vod_merge_timeout_s) not in (int, float)
                or not math.isfinite(self.vod_merge_timeout_s) or self.vod_merge_timeout_s <= 0):
            raise ValueError("translate.vod_merge_timeout_s must be finite and positive")


@dataclass
class AsrConfig:
    """Common ASR settings shared across backends.

    Backend-specific overrides live in config under [asr.<backend_name>].
    """

    model_path: str = "haas-ja-v1.0"
    server_path: str = ""
    speech_server_path: str = ""
    haas_keywords: list[str] = field(default_factory=list)
    # Explicit verified written=reading pairs, enabled only on matching streams.
    haas_context_keywords: list[str] = field(default_factory=list)
    haas_dialogue_recovery: bool = False
    haas_normalize_audio: bool = True
    haas_noise_reduction: str = ""  # opt-in RE-USE: near_field or far_field
    # Haas 1.5-specific options; isolated from legacy ASR profiles.
    haas_transcript_mode: str = ""  # verbatim or intended; empty omits the field
    haas_chunk_size_ms: int = 0  # 0 = offline, 80/160 = native chunked decoding
    haas_right_context_ms: int = 640
    haas_focus_voice_path: str = ""  # optional speaker reference WAV/GGUF
    mmproj_path: str = ""  # audio projector GGUF for multimodal ASR (e.g. Qwen3-ASR)
    context: str = ""
    max_context_chars: int = 2000
    recent_context_lines: int = 0
    context_retry_limit: int = 1
    # Qwen-only experimental: re-decode two shorter windows after a mechanically
    # invalid Japanese hypothesis; off until verified against real audio.
    recover_rejected_speech: bool = False
    # Qwen only: conservative post-ASR correction and CUDA attention control.
    qwen_name_correction: bool = True
    qwen_flash_attention: bool = True
    qwen_context_bias: bool = True
    qwen_cache_prompt: bool = False
    # Independent live segmentation default for Japanese Qwen playback.
    qwen_live_max_utterance_s: float = 10.0
    qwen_vad_threshold: float = 0.28
    # Optional independent acoustic check of name-biased or forced-JA output.
    qwen_verify_hints: bool = False
    lfm3_name_hints: bool = True  # stream-scoped Japanese-to-English name spellings
    # Conservative recovery for token-limit failures; legacy mode remains available.
    qwen_reliable_decode: bool = True
    qwen_token_min: int = 96
    qwen_token_max: int = 256
    qwen_tokens_per_second: float = 20.0
    qwen_recovery_attempts: int = 1
    qwen_recover_empty_short: bool = True
    # Ruby Subtitle can emit aligned readings in addition to surface text.
    # These are applied only by the Ruby game-audio VAD profile.
    ruby_vad_threshold: float = 0.28
    ruby_vad_exit_threshold: float = 0.16
    ruby_vad_min_speech_ms: int = 120
    ruby_vad_min_silence_ms: int = 350
    ruby_vad_speech_pad_ms: int = 300
    ruby_vad_soft_cap_s: float = 8.0
    ruby_vad_hard_cap_s: float = 10.0
    ruby_vad_dynamic: bool = True
    ruby_vad_negative_probe: bool = False
    ruby_vad_live_soft_cap_s: float = 8.0
    ruby_vad_live_hard_cap_s: float = 10.0
    # Opt-in only: verify installed server support before setting these.
    qwen_repeat_penalty: float | None = None
    qwen_dry_multiplier: float | None = None
    # Qwen3-ASR only: "auto" lets the model detect the spoken language; "ja"
    # prefills Japanese so English game audio can no longer flip a cue to
    # another language (other backends ignore it).
    language: str = "ja"
    context_size: int = 4096
    cuda_device: int = 0
    threads: int = 8
    blocklist: list[str] = field(default_factory=list)
    response_timeout_s: float = 30.0
    live_response_timeout_s: float = 15.0
    startup_timeout_s: float = 180.0

    def __post_init__(self):
        for name in ("model_path", "server_path"):
            value = getattr(self, name)
            if not isinstance(value, str):
                raise TypeError(f"asr.{name} must be a string")
        if not isinstance(self.speech_server_path, str):
            raise TypeError("asr.speech_server_path must be a string")
        if self.speech_server_path and not self.speech_server_path.strip():
            raise ValueError("asr.speech_server_path must be a nonempty path or empty")
        if type(self.haas_dialogue_recovery) is not bool or type(self.haas_normalize_audio) is not bool:
            raise ValueError("Haas recovery and normalization switches must be boolean")
        if not isinstance(self.haas_keywords, list) or any(
            not isinstance(word, str) or not word.strip() or "\n" in word or "\r" in word
            for word in self.haas_keywords
        ):
            raise ValueError("asr.haas_keywords must contain nonempty single-line strings")
        if (not isinstance(self.haas_context_keywords, list) or any(
                not isinstance(pair, str) or pair.count("=") != 1
                or not all(part.strip() for part in pair.split("="))
                or "\n" in pair or "\r" in pair
                for pair in self.haas_context_keywords)):
            raise ValueError("asr.haas_context_keywords requires written=reading pairs")
        if self.haas_noise_reduction not in ("", "near_field", "far_field"):
            raise ValueError("asr.haas_noise_reduction must be empty, near_field or far_field")
        if self.haas_transcript_mode not in ("", "verbatim", "intended"):
            raise ValueError("asr.haas_transcript_mode must be empty, verbatim or intended")
        if type(self.haas_chunk_size_ms) is not int or self.haas_chunk_size_ms not in (0, 80, 160):
            raise ValueError("asr.haas_chunk_size_ms must be 0, 80 or 160")
        if (type(self.haas_right_context_ms) is not int or
                not 0 <= self.haas_right_context_ms <= 1040 or self.haas_right_context_ms % 80):
            raise ValueError("asr.haas_right_context_ms must be a multiple of 80 in 0..1040")
        if not isinstance(self.haas_focus_voice_path, str):
            raise TypeError("asr.haas_focus_voice_path must be a string")
        if not isinstance(self.mmproj_path, str):
            raise TypeError("asr.mmproj_path must be a string")
        if not isinstance(self.context, str):
            raise TypeError("asr.context must be a string")
        if type(self.max_context_chars) is not int or not 0 <= self.max_context_chars <= 8000:
            raise ValueError("asr.max_context_chars must be an integer in 0..8000")
        if type(self.recent_context_lines) is not int or not 0 <= self.recent_context_lines <= 4:
            raise ValueError("asr.recent_context_lines must be an integer in 0..4")
        if type(self.context_retry_limit) is not int or self.context_retry_limit not in (0, 1):
            raise ValueError("asr.context_retry_limit must be 0 or 1")
        if type(self.recover_rejected_speech) is not bool:
            raise ValueError("asr.recover_rejected_speech must be a boolean")
        if type(self.qwen_name_correction) is not bool or type(self.qwen_flash_attention) is not bool:
            raise ValueError("Qwen name correction and Flash Attention switches must be boolean")
        if (type(self.qwen_live_max_utterance_s) not in (int, float)
                or not 3 <= self.qwen_live_max_utterance_s <= 12):
            raise ValueError("asr.qwen_live_max_utterance_s must be in 3..12")
        if (type(self.qwen_vad_threshold) not in (int, float)
                or not 0 <= self.qwen_vad_threshold <= 1):
            raise ValueError("asr.qwen_vad_threshold must be in 0..1")
        for name in ("qwen_context_bias", "qwen_cache_prompt", "qwen_verify_hints", "lfm3_name_hints"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"asr.{name} must be boolean")
        if type(self.qwen_reliable_decode) is not bool or type(self.qwen_recover_empty_short) is not bool:
            raise ValueError("Qwen recovery switches must be boolean")
        if (type(self.qwen_token_min) is not int or type(self.qwen_token_max) is not int
                or not 32 <= self.qwen_token_min <= self.qwen_token_max <= 1024):
            raise ValueError("ASR token bounds must be integers in 32..1024")
        if (type(self.qwen_tokens_per_second) not in (int, float)
                or not 1 <= self.qwen_tokens_per_second <= 128):
            raise ValueError("ASR tokens per second must be in 1..128")
        if type(self.qwen_recovery_attempts) is not int or self.qwen_recovery_attempts not in (0, 1):
            raise ValueError("Qwen recovery attempts must be 0 or 1")
        if (type(self.ruby_vad_threshold) not in (int, float)
                or not 0.16 <= self.ruby_vad_threshold <= 1
                or type(self.ruby_vad_exit_threshold) not in (int, float)
                or not 0 <= self.ruby_vad_exit_threshold <= self.ruby_vad_threshold):
            raise ValueError("Ruby VAD thresholds are invalid")
        for name in ("ruby_vad_min_speech_ms", "ruby_vad_min_silence_ms", "ruby_vad_speech_pad_ms"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 0:
                raise ValueError(f"asr.{name} must be a nonnegative integer")
        for name in ("ruby_vad_soft_cap_s", "ruby_vad_hard_cap_s",
                     "ruby_vad_live_soft_cap_s", "ruby_vad_live_hard_cap_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 3 <= value <= 30:
                raise ValueError(f"asr.{name} must be finite and in 3..30")
        if (self.ruby_vad_hard_cap_s < self.ruby_vad_soft_cap_s
                or self.ruby_vad_live_hard_cap_s < self.ruby_vad_live_soft_cap_s):
            raise ValueError("Ruby VAD hard caps must not be shorter than their soft caps")
        if type(self.ruby_vad_dynamic) is not bool or type(self.ruby_vad_negative_probe) is not bool:
            raise ValueError("Ruby VAD switches must be boolean")
        for name, low, high in (("qwen_repeat_penalty", 1, 2), ("qwen_dry_multiplier", 0, 2)):
            value = getattr(self, name)
            if value is not None and (type(value) not in (int, float) or not low <= value <= high):
                raise ValueError(f"asr.{name} must be in {low}..{high} or unset")
        if self.language not in ("auto", "ja"):
            raise ValueError("asr.language must be 'auto' or 'ja'")
        if type(self.context_size) is not int or not 1024 <= self.context_size <= 32768:
            raise ValueError("asr.context_size must be an integer in 1024..32768")
        if type(self.cuda_device) is not int or self.cuda_device < -1:
            raise ValueError("asr.cuda_device must be -1 (CPU) or a nonnegative CUDA device index")
        if type(self.threads) is not int or not 1 <= self.threads <= 256:
            raise ValueError("asr.threads must be an integer in 1..256")
        if not isinstance(self.blocklist, list) or any(not isinstance(x, str) or not x.strip() for x in self.blocklist):
            raise ValueError("asr.blocklist requires nonempty strings")
        for name in ("startup_timeout_s", "response_timeout_s", "live_response_timeout_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"asr.{name} must be finite and positive")


@dataclass
class NameFusionConfig:
    """Experimental, source-backed name prompts; disabled until A/B validated."""

    enabled: bool = False
    max_hints: int = 4
    max_prompt_chars: int = 96
    confirmations: int = 2

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("name_fusion.enabled must be boolean")
        if type(self.max_hints) is not int or not 1 <= self.max_hints <= 6:
            raise ValueError("name_fusion.max_hints must be 1..6")
        if type(self.max_prompt_chars) is not int or not 24 <= self.max_prompt_chars <= 160:
            raise ValueError("name_fusion.max_prompt_chars must be 24..160")
        if type(self.confirmations) is not int or not 1 <= self.confirmations <= 3:
            raise ValueError("name_fusion.confirmations must be 1..3")


@dataclass
class OutputConfig:
    terminal: bool = True
    web: bool = True
    web_host: str = "127.0.0.1"
    web_port: int = 8765


@dataclass
class MpvConfig:
    enabled: bool = False
    path: str = ""
    delay_s: float = 20.0
    start_wait_s: float = 3.0
    port: int = 9137
    hwdec: str = "auto-safe"
    window_id: int | None = None
    live_late_window_s: float = 7.0
    ytdlp_format: str = (
        "bv*[height<=1080][vcodec^=avc1][protocol^=m3u8]+ba[protocol^=m3u8]"
        "/b[height<=1080][protocol^=m3u8]/bv*[height<=1080]+ba/b[height<=1080]"
    )
    live_forward_cache_mib: int = 1024
    live_back_cache_mib: int = 1024
    en_size: int = 32
    ja_size: int = 0
    min_subtitle_duration_s: float = 1.5
    max_subtitle_rows: int = 4
    reading_cps: float = 15.0
    max_subtitle_duration_s: float = 7.0
    max_line_chars: int = 42
    max_cue_lines: int = 2
    background_opacity: float = 0.3
    vod_pause_threshold_s: float = 0.5
    vod_resume_threshold_s: float = 8.0

    def __post_init__(self):
        for value in (self.delay_s, self.start_wait_s, self.live_late_window_s):
            if not math.isfinite(value) or value < 0:
                raise ValueError("MPV timing values must be finite and nonnegative")
        if not 0 <= self.min_subtitle_duration_s <= 10:
            raise ValueError("MPV minimum subtitle duration must be between 0 and 10 seconds")
        if not 0 <= self.max_subtitle_duration_s <= 10:
            raise ValueError("mpv.max_subtitle_duration_s must be between 0 and 10 seconds")
        if type(self.reading_cps) not in (int, float) or not 0 <= self.reading_cps <= 60:
            raise ValueError("mpv.reading_cps must be in 0..60")
        if type(self.max_line_chars) is not int or not (self.max_line_chars == 0 or 16 <= self.max_line_chars <= 120):
            raise ValueError("mpv.max_line_chars must be 0 or in 16..120")
        if type(self.max_cue_lines) is not int or not 1 <= self.max_cue_lines <= 4:
            raise ValueError("mpv.max_cue_lines must be in 1..4")
        if type(self.background_opacity) not in (int, float) or not 0 <= self.background_opacity <= 1:
            raise ValueError("mpv.background_opacity must be in 0..1")
        for name in ("vod_pause_threshold_s", "vod_resume_threshold_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"mpv.{name} must be finite and nonnegative")
        if self.vod_resume_threshold_s <= self.vod_pause_threshold_s:
            raise ValueError("mpv.vod_resume_threshold_s must be greater than vod_pause_threshold_s")
        if type(self.en_size) is not int or not 8 <= self.en_size <= 96:
            raise ValueError("mpv.en_size must be in 8..96")
        if self.live_forward_cache_mib <= 0 or self.live_back_cache_mib < 0:
            raise ValueError("Invalid MPV live cache size")


@dataclass
class DiagnosticsConfig:
    enabled: bool = True
    sample_interval_s: float = 4.0
    max_bytes: int = 2_000_000
    backups: int = 3

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("diagnostics.enabled must be boolean")
        if not math.isfinite(self.sample_interval_s) or not .5 <= self.sample_interval_s <= 30:
            raise ValueError("diagnostics.sample_interval_s must be in .5..30")
        if type(self.max_bytes) is not int or not 1024 <= self.max_bytes <= 20_000_000:
            raise ValueError("diagnostics.max_bytes must be in 1024..20000000")
        if type(self.backups) is not int or not 1 <= self.backups <= 10:
            raise ValueError("diagnostics.backups must be in 1..10")


def vad_for_haas_game_audio(cfg: VadConfig, *, explicit_threshold: bool | None = None) -> VadConfig:
    """Slightly reduce VAD sensitivity to game engines when Haas is selected.

    The ordinary 0.24 threshold has false-positive exposure to revving engines.
    Respect explicit custom thresholds, and keep all other segmentation
    parameters (notably short-reply detection) untouched. Speculative
    VAD-negative probes are disabled: decoding silence/music with a Japanese-
    only model invites fluent non-speech hallucinations. This is a session-only
    copy; other ASR backends and config.toml are unaffected.
    """
    default_threshold = VadConfig.__dataclass_fields__["threshold"].default
    if explicit_threshold is None:
        explicit_threshold = abs(cfg.threshold - default_threshold) >= 1e-9
    threshold = cfg.threshold if explicit_threshold else 0.28
    return replace(cfg, threshold=threshold, fallback_s=0.0)


def vad_for_qwen_game_audio(cfg: VadConfig, *, live: bool,
                            explicit_keys: set[str] | frozenset[str],
                            live_cap_s: float | None = None,
                            threshold: float | None = None) -> VadConfig:
    """Backend live cap and shorter VOD defaults; preserve explicit VOD limits."""
    if threshold is not None:
        cfg = replace(cfg, threshold=threshold)
    if live:
        if live_cap_s is None:
            return cfg
        return replace(cfg, max_utterance_s=live_cap_s,
                       adaptive_split_s=min(cfg.adaptive_split_s, live_cap_s))
    updates = {}
    if "max_utterance_s" not in explicit_keys:
        updates["max_utterance_s"] = min(cfg.max_utterance_s, 12.0)
    if "max_split_extension_s" not in explicit_keys:
        updates["max_split_extension_s"] = min(cfg.max_split_extension_s, 2.0)
    return replace(cfg, **updates)


def vad_for_ruby_game_audio(
    cfg: VadConfig,
    *,
    live: bool,
    profile: dict,
    explicit_keys: set[str] | frozenset[str],
    profile_keys: set[str] | frozenset[str],
    cli_keys: set[str] | frozenset[str] = frozenset(),
) -> VadConfig:
    """Apply Ruby's independent VAD defaults without changing other profiles."""
    if live:
        soft_default, hard_default = 8.0, 10.0
        soft_field, hard_field = "ruby_vad_live_soft_cap_s", "ruby_vad_live_hard_cap_s"
        common_soft, common_hard = "live_max_utterance_s", "live_max_split_extension_s"
    else:
        soft_default, hard_default = 8.0, 10.0
        soft_field, hard_field = "ruby_vad_soft_cap_s", "ruby_vad_hard_cap_s"
        common_soft, common_hard = "max_utterance_s", "max_split_extension_s"

    defaults = {
        "threshold": ("ruby_vad_threshold", 0.28),
        "neg_threshold": ("ruby_vad_exit_threshold", 0.16),
        "min_speech_ms": ("ruby_vad_min_speech_ms", 120),
        "min_silence_ms": ("ruby_vad_min_silence_ms", 350),
        "speech_pad_ms": ("ruby_vad_speech_pad_ms", 300),
        "dynamic_threshold": ("ruby_vad_dynamic", True),
    }
    updates = {}
    for field_name, (profile_field, default) in defaults.items():
        if field_name in cli_keys:
            continue
        if profile_field in profile_keys:
            updates[field_name] = profile[profile_field]
        elif field_name not in explicit_keys or (
            field_name == "min_silence_ms" and cfg.min_silence_ms == VadConfig().min_silence_ms
        ):
            updates[field_name] = default

    # Legacy shared defaults are not intentional Ruby tuning. Preserve custom
    # shared values unless a more specific Ruby profile overrides them.
    legacy = VadConfig()
    legacy_soft = getattr(legacy, common_soft)
    legacy_extension = getattr(legacy, common_hard)
    if "max_utterance_s" not in cli_keys and (
        soft_field in profile_keys or common_soft not in explicit_keys
        or cfg.max_utterance_s == legacy_soft
    ):
        updates["max_utterance_s"] = profile.get(soft_field, soft_default)
    if "max_utterance_s" not in cli_keys and (
        hard_field in profile_keys or soft_field in profile_keys
        or common_hard not in explicit_keys
        or cfg.max_split_extension_s == legacy_extension
    ):
        soft_cap = updates.get("max_utterance_s", cfg.max_utterance_s)
        hard_cap = profile.get(hard_field, hard_default)
        updates["max_split_extension_s"] = max(0.0, hard_cap - soft_cap)
    if "ruby_vad_negative_probe" in profile_keys or "fallback_s" not in explicit_keys:
        negative_probe = (profile.get("ruby_vad_negative_probe", False)
                          if "ruby_vad_negative_probe" in profile_keys else False)
        updates["fallback_s"] = cfg.fallback_s if negative_probe else 0.0
    return replace(cfg, **updates)


def vad_for_haas_dialogue(cfg: VadConfig) -> VadConfig:
    """Use the same VAD settings as Qwen; enable observation-only diagnostics."""
    return replace(cfg, log_coverage=True)


def vad_for_source(cfg: VadConfig, *, live: bool) -> VadConfig:
    """Use long, context-rich VOD chunks; bound live chunks for subtitle sync."""
    if not live:
        return cfg
    return replace(
        cfg,
        max_utterance_s=cfg.live_max_utterance_s,
        adaptive_split_s=min(cfg.live_adaptive_split_s, cfg.live_max_utterance_s),
        max_split_extension_s=cfg.live_max_split_extension_s,
    )


@dataclass
class ItnConfig:
    """Shared, deterministic numeric formatting for the subtitle pipeline."""

    enabled: bool = True
    japanese: bool = True
    english: bool = True

    def __post_init__(self):
        if any(type(value) is not bool for value in (self.enabled, self.japanese, self.english)):
            raise ValueError("ITN settings must be boolean")


@dataclass
class Config:
    """Root configuration with backend-agnostic model selection."""

    models: ModelsConfig = field(default_factory=ModelsConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    language_filter: LanguageFilterConfig = field(default_factory=LanguageFilterConfig)
    name_fusion: NameFusionConfig = field(default_factory=NameFusionConfig)
    gpu_budget: GpuBudgetConfig = field(default_factory=GpuBudgetConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    vad: VadConfig = field(default_factory=VadConfig)
    asr: AsrConfig = field(default_factory=AsrConfig)
    translate: TranslateConfig = field(default_factory=TranslateConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    mpv: MpvConfig = field(default_factory=MpvConfig)
    # Backend-specific config overrides keyed by backend name
    asr_profiles: dict[str, dict] = field(default_factory=dict)
    translate_profiles: dict[str, dict] = field(default_factory=dict)
    stats_interval_s: float = 30.0
    vad_explicit_keys: frozenset[str] = field(default_factory=frozenset)
    itn: ItnConfig = field(default_factory=ItnConfig)

    def __post_init__(self):
        if (isinstance(self.stats_interval_s, bool)
                or not isinstance(self.stats_interval_s, (int, float))
                or not math.isfinite(self.stats_interval_s)
                or self.stats_interval_s <= 0):
            raise ValueError("stats_interval_s must be finite and positive")


def load_config(path: Path) -> Config:
    """Load config.toml into typed dataclasses.

    Reads [models] for backend selection, [asr.<name>] and [translate.<name>]
    for backend-specific profiles, and common sections for shared settings.
    """
    if not path.exists():
        return Config()

    with path.open("rb") as f:
        data = tomllib.load(f)

    # Validate configuration tables separately from root scalar settings.
    known_sections = {section.name for section in fields(Config)}
    table_sections = {
        "models", "diagnostics", "language_filter", "name_fusion", "gpu_budget",
        "ingest", "vad", "asr", "translate", "output", "mpv", "itn",
    }
    for key, value in data.items():
        if (key in table_sections or key.startswith(("asr.", "translate."))) and not isinstance(value, dict):
            raise ValueError(f"Expected a TOML table [{key}], got {type(value).__name__}")
    for key in data.keys() - known_sections - {"models"}:
        # Allow [asr.*] and [translate.*] as backend profiles
        if not key.startswith("asr.") and not key.startswith("translate."):
            logger.warning("Ignoring unknown config section %s", key)

    # Backend-specific profiles
    # In TOML, [asr.qwen3-asr] creates data["asr"]["qwen3-asr"] (subtable)
    # but [asr] creates data["asr"] with common keys. Extract profiles from subtables.
    asr_profiles = {}
    translate_profiles = {}
    known_asr_profiles = {"haas", "haas15", "haas-dialogue", "nemotron-dialogue", "kanaria", "qwen3-asr", "ruby-asr", "whisper", "lfm3-direct"}
    known_translate_profiles = {"gemma4", "plamo", "plamo08b", "plamo8b", "hymt", "hymt3"}
    
    # Check for top-level keys like "asr.qwen3-asr" (non-standard but possible)
    for key in list(data.keys()):
        if key.startswith("asr."):
            backend_name = key.split(".", 1)[1]
            asr_profiles[backend_name] = data.pop(key)
        elif key.startswith("translate."):
            backend_name = key.split(".", 1)[1]
            translate_profiles[backend_name] = data.pop(key)
    
    # Extract profiles from TOML subtables: data["asr"]["qwen3-asr"] etc.
    asr_section = data.get("asr", {})
    for key in list(asr_section.keys()):
        if key not in {f.name for f in fields(AsrConfig)}:
            value = asr_section.pop(key)
            if not isinstance(value, dict):
                if key in known_asr_profiles:
                    raise ValueError(f"Expected a TOML table [asr.{key}], got {type(value).__name__}")
                logger.warning("Ignoring unknown [asr] setting %s (possible typo)", key)
            else:
                if key not in known_asr_profiles:
                    logger.warning("Unregistered ASR backend profile [asr.%s]", key)
                asr_profiles[key] = value
    
    # Handle legacy ASR config keys

    # Extract profiles from TOML subtables: data["translate"]["plamo"] etc.
    translate_section = data.get("translate", {})
    for key in list(translate_section.keys()):
        if key not in {f.name for f in fields(TranslateConfig)}:
            value = translate_section.pop(key)
            if not isinstance(value, dict):
                if key in known_translate_profiles:
                    raise ValueError(f"Expected a TOML table [translate.{key}], got {type(value).__name__}")
                logger.warning("Ignoring unknown [translate] setting %s (possible typo)", key)
            else:
                if key not in known_translate_profiles:
                    logger.warning("Unregistered translation backend profile [translate.%s]", key)
                translate_profiles[key] = value


    return Config(
        models=ModelsConfig(**data.get("models", {})),
        diagnostics=DiagnosticsConfig(**data.get("diagnostics", {})),
        language_filter=LanguageFilterConfig(**data.get("language_filter", {})),
        name_fusion=NameFusionConfig(**data.get("name_fusion", {})),
        itn=ItnConfig(**data.get("itn", {})),
        gpu_budget=GpuBudgetConfig(**data.get("gpu_budget", {})),
        ingest=IngestConfig(**data.get("ingest", {})),
        vad=VadConfig(**data.get("vad", {})),
        asr=AsrConfig(**data.get("asr", {})),
        translate=TranslateConfig(**data.get("translate", {})),
        output=OutputConfig(**data.get("output", {})),
        mpv=MpvConfig(**data.get("mpv", {})),
        asr_profiles=asr_profiles,
        translate_profiles=translate_profiles,
        vad_explicit_keys=frozenset(data.get("vad", {})),
        stats_interval_s=data.get("stats_interval_s", 30.0),
    )


# Model-identity fields that must never be inherited from common config
# when the backend profile is absent. These are backend-specific, not shared.
# server_path (llama-server executable) is NOT model identity — it is a shared
# runtime dependency that may be compatible across backends.
_MODEL_IDENTITY_ASR = {"model_path", "mmproj_path"}
_MODEL_IDENTITY_TRANSLATE = {"model_path"}

# Backends that are compatible with each other for model-identity inheritance.
# Haas is the default ASR; its model identity may be used by haas backend only.
# Gemma4 is the default translation; its model identity may be used by gemma4 only.
# Qwen3-ASR, Whisper, PLaMo, Hy-MT2, and Hy-MT3 must never inherit another backend's model.
_DEFAULT_ASR_BACKEND = "haas"
HAAS15_MODEL_NAME = "haas-ja-v1.5:q6_k"
HAAS15_RUNTIME_PATH = ".runtime/speech-0.20.0/speech.exe"
HAAS_DIALOGUE_MODEL_PATH = "models/haas/Haas-616M-ja-dialogue-v1.0-Q8_0.gguf"
_DEFAULT_TRANSLATE_BACKEND = "gemma4"
_HYMT3_TRANSLATE_DEFAULTS = {
    "model_path": "models/hy-mt/Hy-MT3-1.8B-Q8_0.gguf",
    "context_size": 8192,
    "parallel_slots": 1,
    "max_tokens": 512,  # Subtitle-sized initial cap; existing bounded retry can expand it.
    "temperature": 0.7,
    "top_p": 0.6,
    "top_k": 20,
    "repeat_penalty": 1.05,
    "seed": 42,
}


def _is_compatible_identity(backend_name: str, field: str, common_value: str,
                            backend_type: str) -> bool:
    """Check whether a common config model-identity value is compatible with the target backend.

    A common config value is compatible only if it belongs to the same backend
    (i.e., the target backend IS the default backend for that type).
    This prevents Qwen3-ASR from inheriting Haas's model path, etc.
    """
    if backend_type == "asr":
        return backend_name == _DEFAULT_ASR_BACKEND
    elif backend_type == "translate":
        return backend_name == _DEFAULT_TRANSLATE_BACKEND
    return False


def get_backend_config(cfg: Config, backend_type: str, backend_name: str,
                       explicit_overrides: dict | None = None,
                       selected_backend: str | None = None) -> dict:
    """Merge common config with backend-specific profile and explicit overrides.

    Precedence (highest to lowest):
    1. explicit_overrides (GUI/CLI overrides)
    2. Backend-specific profile ([asr.<name>] or [translate.<name>])
    3. Common config (cfg.asr or cfg.translate dataclass)

    Model-identity fields are resolved per-field:
    - If the backend has a profile with the field, use it.
    - If the backend is the default for its type (haas/gemma4), the common config
      value is used as the compatible default.
    - Otherwise, the field is empty — no cross-backend contamination.
    - Explicit GUI/CLI overrides always win.
    - A Qwen checkpoint override can infer its own projector when only the
      model changes.

    When `selected_backend` is provided, model_path overrides in `explicit_overrides`
    are scoped to that backend only, preventing --mt-model from overriding a different
    backend's model path.
    """
    if backend_type == "asr":
        common = {f.name: getattr(cfg.asr, f.name) for f in fields(cfg.asr)}
        profile = cfg.asr_profiles.get(backend_name, {})
        identity_fields = _MODEL_IDENTITY_ASR
    elif backend_type == "translate":
        common = {f.name: getattr(cfg.translate, f.name) for f in fields(cfg.translate)}
        profile = cfg.translate_profiles.get(backend_name, {})
        identity_fields = _MODEL_IDENTITY_TRANSLATE
    else:
        common = {}
        profile = {}
        identity_fields = set()

    # Layer 1: common config (lowest priority)
    merged = dict(common)

    # Per-field model-identity resolution: prevent cross-backend contamination.
    # For each identity field, check if the profile provides it. If not, only
    # keep the common value if this backend is the default for its type.
    for field_name in identity_fields:
        if field_name in profile:
            # Profile has the field — it will override via update() below
            pass
        elif _is_compatible_identity(backend_name, field_name, common.get(field_name, ""), backend_type):
            # This IS the default backend — common config value is compatible
            pass  # keep the common value
        else:
            # Not the default backend — remove incompatible identity from common
            merged.pop(field_name, None)

    if backend_type == "asr" and backend_name == "haas15":
        # The old Haas executable may not support 1.5; require the upgraded
        # runtime unless an explicit v1.5 profile/CLI path is provided.
        for key in ("cuda_device", "threads"):
            if key in cfg.asr_profiles.get("haas", {}):
                merged[key] = cfg.asr_profiles["haas"][key]
        merged.update(model_path=HAAS15_MODEL_NAME, speech_server_path=HAAS15_RUNTIME_PATH,
                      server_path="", haas_dialogue_recovery=False,
                      haas_transcript_mode="verbatim", haas_chunk_size_ms=0,
                      haas_right_context_ms=640, haas_focus_voice_path="")
    if backend_type == "asr" and backend_name == "haas-dialogue":
        # Share the Haas runtime settings, but never its checkpoint identity.
        original_profile = cfg.asr_profiles.get("haas", {})
        for key in ("speech_server_path", "server_path", "cuda_device", "threads"):
            if key in original_profile:
                merged[key] = original_profile[key]
        merged["model_path"] = HAAS_DIALOGUE_MODEL_PATH
        merged["haas_dialogue_recovery"] = True

    if backend_type == "asr" and backend_name == "nemotron-dialogue":
        for key in ("speech_server_path", "server_path", "cuda_device", "threads"):
            if key in cfg.asr_profiles.get("haas", {}):
                merged[key] = cfg.asr_profiles["haas"][key]
        merged.update(model_path="nemotron-3.5-asr-streaming-0.6b-ja-dialogue",
                      haas_keywords=[], haas_context_keywords=[], haas_noise_reduction="",
                      haas_dialogue_recovery=False)
    if backend_type == "asr" and backend_name == "kanaria":
        merged.update(model_path="models/kanaria/onnx/v1_0", cuda_device=-1,
                      threads=4, context_retry_limit=0)
    if backend_type == "translate" and backend_name == "plamo08b":
        merged.update(gpu_layers=-1, context_size=4096, parallel_slots=1,
                      adaptive_output_tokens=True)
    # Apply Tencent's sampling settings with a shorter subtitle output budget.
    # A backend profile can override these, and explicit CLI overrides still win.
    if backend_type == "translate" and backend_name == "hymt3":
        for field_name, default in _HYMT3_TRANSLATE_DEFAULTS.items():
            if field_name not in profile:
                merged[field_name] = default

    # Qwen is Japanese-first. A shared [asr] language="auto" from an older
    # config must not silently disable its backend-specific default.
    # Explicit Qwen profile or CLI choices still take precedence.
    if backend_type == "asr" and backend_name == "qwen3-asr":
        merged["language"] = "ja"
    if backend_type == "asr" and backend_name == "ruby-asr":
        from .ruby_models import DECODER
        merged.update(model_path=f"models/ruby-asr/{DECODER}", language="auto",
                      context_size=4096, response_timeout_s=30.0,
                      qwen_context_bias=False, qwen_reliable_decode=True,
                      qwen_recovery_attempts=1,
                      qwen_token_min=128, qwen_token_max=1024, qwen_tokens_per_second=80.0)
    if backend_type == "asr" and backend_name == "lfm3-direct":
        from .lfm3_models import DECODER
        merged.update(model_path=f"models/lfm3-audio/{DECODER}", language="ja",
                      context_size=4096, response_timeout_s=30.0,
                      qwen_context_bias=False, qwen_reliable_decode=True,
                      qwen_recovery_attempts=1, qwen_cache_prompt=False,
                      qwen_recover_empty_short=False,
                      qwen_token_min=256, qwen_token_max=1024, qwen_tokens_per_second=64.0)
    # Layer 2: backend-specific profile overrides common
    merged.update(profile)
    # Layer 3: explicit GUI/CLI overrides (highest priority)
    # Scope model_path to the selected backend to prevent cross-backend contamination
    if explicit_overrides:
        scoped_overrides = dict(explicit_overrides)
        if selected_backend is not None and backend_name != selected_backend:
            # Remove model_path override for non-selected backends
            scoped_overrides.pop("model_path", None)
            scoped_overrides.pop("mmproj_path", None)
        if (backend_type == "asr" and backend_name in {"qwen3-asr", "ruby-asr", "lfm3-direct"}
                and "model_path" in scoped_overrides
                and scoped_overrides["model_path"] != merged.get("model_path")
                and "mmproj_path" not in scoped_overrides):
            merged.pop("mmproj_path", None)
        merged.update(scoped_overrides)
    if backend_type == "asr" and backend_name != "haas15":
        # Never send v1.5-only HTTP fields to the older model or other families.
        merged.update(haas_transcript_mode="", haas_chunk_size_ms=0,
                      haas_right_context_ms=640, haas_focus_voice_path="")
    # LFM3 is a fixed Japanese-to-English translation task, not auto-language ASR.
    if backend_type == "asr" and backend_name == "lfm3-direct":
        merged["language"] = "ja"
    # Gemma 4, PLaMo, and Hy-MT3 use their native translation styles.
    if backend_type == "translate" and backend_name in {"gemma4", "plamo", "plamo08b", "plamo8b", "hymt3"}:
        merged["style"] = ""
    return merged


def resolve_model_identity(cfg: Config, backend_type: str, backend_name: str,
                           explicit_overrides: dict | None = None) -> dict:
    """Return model-identity fields from explicit override, backend profile, or compatible default.

    Resolves per field with precedence:
    1. Explicit override (GUI/CLI)
    2. Backend-specific profile
    3. Common config default (only if backend is the default for its type)
    4. Empty string (no compatible source)

    Returns the model_path and, for ASR, mmproj_path fields.
    """
    if backend_type == "asr":
        identity_keys = _MODEL_IDENTITY_ASR
    elif backend_type == "translate":
        identity_keys = _MODEL_IDENTITY_TRANSLATE
    else:
        return {}
    merged = get_backend_config(cfg, backend_type, backend_name, explicit_overrides)
    return {key: merged.get(key, "") for key in identity_keys}


__all__ = [
    "AsrConfig",
    "Config",
    "DiagnosticsConfig",
    "GpuBudgetConfig",
    "IngestConfig",
    "LanguageFilterConfig",
    "ModelsConfig",
    "MpvConfig",
    "OutputConfig",
    "TranslateConfig",
    "VadConfig",
    "get_backend_config",
    "load_config",
    "mpv_youtube_format",
    "resolve_model_identity",
    "vad_for_haas_game_audio",
    "vad_for_source",
]
