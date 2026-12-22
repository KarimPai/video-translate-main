"""Model registry — discover, register, and instantiate backends by name.

The registry holds factory functions for ASR, translation, and VAD backends.
Each backend declares its capabilities (runtime, device, language) so the
pipeline can validate compatibility before loading.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)
_QWEN3_ASR_DEFAULT_MODEL = "Qwen3-ASR-1.7B-Q8_0.gguf"
_QWEN3_ASR_BF16_PROJECTOR = "mmproj-Qwen3-ASR-1.7B-BF16.gguf"


@dataclass(frozen=True)
class BackendCapabilities:
    """What a backend can do."""

    # Inference runtime: "speech_cpp", "llama_cpp", "faster_whisper", "native", etc.
    runtime: str
    # Device: "cpu", "cuda", "vulkan", or "auto"
    device: str = "auto"
    # Source language for ASR; target language for translation
    source_lang: str = "ja"
    target_lang: str = "en"
    # Estimated VRAM usage in GB (0 for CPU-only)
    vram_gb: float = 0.0
    # Description shown in GUI
    description: str = ""


@dataclass
class BackendEntry:
    """Registered backend with factory and capabilities."""

    name: str
    backend_type: str  # "asr", "translate", "vad"
    factory: Callable[..., Any]  # (config_dict, **kwargs) -> backend instance
    capabilities: BackendCapabilities
    config_schema: dict[str, Any] = field(default_factory=dict)


class ModelRegistry:
    """Central registry for all available backends.

    Usage:
        registry = ModelRegistry()
        registry.register_asr("haas", haas_factory, capabilities)
        backend = registry.create_asr("haas", config_dict)
    """

    def __init__(self) -> None:
        self._backends: dict[str, dict[str, BackendEntry]] = {
            "asr": {},
            "translate": {},
            "vad": {},
        }

    def register_asr(
        self,
        name: str,
        factory: Callable[..., Any],
        capabilities: BackendCapabilities,
        config_schema: dict[str, Any] | None = None,
    ) -> None:
        """Register an ASR backend."""
        self._backends["asr"][name] = BackendEntry(
            name=name,
            backend_type="asr",
            factory=factory,
            capabilities=capabilities,
            config_schema=config_schema or {},
        )
        logger.info(
            "Registered ASR backend '%s' (runtime=%s, device=%s)",
            name, capabilities.runtime, capabilities.device,
        )

    def register_translate(
        self,
        name: str,
        factory: Callable[..., Any],
        capabilities: BackendCapabilities,
        config_schema: dict[str, Any] | None = None,
    ) -> None:
        """Register a translation backend."""
        self._backends["translate"][name] = BackendEntry(
            name=name,
            backend_type="translate",
            factory=factory,
            capabilities=capabilities,
            config_schema=config_schema or {},
        )
        logger.info(
            "Registered translation backend '%s' (runtime=%s, device=%s)",
            name, capabilities.runtime, capabilities.device,
        )

    def register_vad(
        self,
        name: str,
        factory: Callable[..., Any],
        capabilities: BackendCapabilities,
        config_schema: dict[str, Any] | None = None,
    ) -> None:
        """Register a VAD backend."""
        self._backends["vad"][name] = BackendEntry(
            name=name,
            backend_type="vad",
            factory=factory,
            capabilities=capabilities,
            config_schema=config_schema or {},
        )
        logger.info(
            "Registered VAD backend '%s' (runtime=%s, device=%s)",
            name, capabilities.runtime, capabilities.device,
        )

    def list_backends(self, backend_type: str | None = None) -> dict[str, list[str]]:
        """List registered backend names by type."""
        if backend_type:
            return {backend_type: list(self._backends[backend_type].keys())}
        return {k: list(v.keys()) for k, v in self._backends.items()}

    def get_entry(self, backend_type: str, name: str) -> BackendEntry | None:
        """Get a registered backend entry."""
        return self._backends.get(backend_type, {}).get(name)

    def create_asr(self, name: str, config: dict[str, Any], **kwargs: Any) -> Any:
        """Create an ASR backend by name."""
        entry = self.get_entry("asr", name)
        if entry is None:
            available = list(self._backends["asr"].keys())
            raise ValueError(
                f"Unknown ASR backend '{name}'. Available: {available}"
            )
        logger.info("Creating ASR backend '%s'", name)
        return entry.factory(config, **kwargs)

    def create_translate(self, name: str, config: dict[str, Any], **kwargs: Any) -> Any:
        """Create a translation backend by name."""
        entry = self.get_entry("translate", name)
        if entry is None:
            available = list(self._backends["translate"].keys())
            raise ValueError(
                f"Unknown translation backend '{name}'. Available: {available}"
            )
        logger.info("Creating translation backend '%s'", name)
        return entry.factory(config, **kwargs)

    def create_vad(self, name: str, config: dict[str, Any], **kwargs: Any) -> Any:
        """Create a VAD backend by name."""
        entry = self.get_entry("vad", name)
        if entry is None:
            available = list(self._backends["vad"].keys())
            raise ValueError(
                f"Unknown VAD backend '{name}'. Available: {available}"
            )
        logger.info("Creating VAD backend '%s'", name)
        return entry.factory(config, **kwargs)

    def create_backend(self, backend_type: str, name: str, config: Any, **kwargs: Any) -> Any:
        """Create a backend by type and name. Dispatches to the specific create method."""
        if backend_type == "asr":
            return self.create_asr(name, config, **kwargs)
        elif backend_type == "translate":
            return self.create_translate(name, config, **kwargs)
        elif backend_type == "vad":
            return self.create_vad(name, config, **kwargs)
        else:
            raise ValueError(f"Unknown backend type '{backend_type}'. Available: asr, translate, vad")

    def get_capabilities(self, backend_type: str, name: str) -> BackendCapabilities | None:
        """Get capabilities for a registered backend."""
        entry = self.get_entry(backend_type, name)
        if entry is None:
            return None
        return entry.capabilities


# Global default registry instance
_default_registry: ModelRegistry | None = None


def get_default_registry() -> ModelRegistry:
    """Get the global default registry, creating it if needed."""
    global _default_registry
    if _default_registry is None:
        _default_registry = ModelRegistry()
        _register_builtin_backends(_default_registry)
    return _default_registry


def _register_builtin_backends(registry: ModelRegistry) -> None:
    """Register built-in backends that are always available."""
    # Silero VAD is always available
    registry.register_vad(
        "silero",
        factory=_silero_vad_factory,
        capabilities=BackendCapabilities(
            runtime="silero",
            device="cpu",
            description="Silero streaming VAD (ONNX, CPU)",
        ),
    )

    # Haas ASR
    registry.register_asr(
        "haas",
        factory=_haas_asr_factory,
        capabilities=BackendCapabilities(
            runtime="speech_cpp",
            device="vulkan",
            source_lang="ja",
            vram_gb=0.6,
            description="Haas-ja-v1.0 via speech.cpp (Vulkan GPU)",
        ),
    )

    registry.register_asr(
        "haas15", factory=_haas15_asr_factory,
        capabilities=BackendCapabilities(runtime="speech_cpp", device="vulkan",
            source_lang="ja", vram_gb=0.8,
            description="Haas-ja-v1.5 via speech.cpp 0.20.0 (Vulkan GPU)"),
    )

    # DeNA dialogue-tuned Haas shares the runtime, not the original checkpoint.
    registry.register_asr(
        "haas-dialogue",
        factory=_haas_dialogue_asr_factory,
        capabilities=BackendCapabilities(
            runtime="speech_cpp",
            device="vulkan",
            source_lang="ja",
            vram_gb=0.6,
            description="DeNA Haas-ja-v1.0-dialogue (experimental, local GGUF)",
        ),
    )

    registry.register_asr(
        "nemotron-dialogue", factory=_nemotron_dialogue_factory,
        capabilities=BackendCapabilities(runtime="speech_cpp", device="vulkan",
            source_lang="ja", vram_gb=0.8, description="Nemotron 3.5 0.6B JA Dialogue"),
    )
    registry.register_asr(
        "kanaria", factory=_kanaria_factory,
        capabilities=BackendCapabilities(runtime="onnx", device="cpu",
            source_lang="ja", vram_gb=0.0, description="Kanaria v1.0 Japanese CPU INT8"),
    )

    # Qwen3-ASR
    registry.register_asr(
        "qwen3-asr",
        factory=_qwen3_asr_factory,
        capabilities=BackendCapabilities(
            runtime="llama_cpp",
            device="cuda",
            source_lang="ja",
            vram_gb=2.0,
            description="Qwen3-ASR 1.7B via llama.cpp (CUDA GPU, multimodal)",
        ),
    )

    registry.register_asr(
        "ruby-asr", factory=_ruby_asr_factory,
        capabilities=BackendCapabilities(runtime="llama_cpp", device="cuda", source_lang="ja",
                                         description="Ruby-ASR 1.7B Subtitle (CUDA, local GGUF)",
                                         vram_gb=2.0),
    )

    registry.register_asr(
        "lfm3-direct", factory=_lfm3_direct_factory,
        capabilities=BackendCapabilities(
            runtime="llama_cpp", device="cuda", source_lang="ja", target_lang="en",
            vram_gb=5.0, description="LFM3 Audio 2B — direct English subtitles (no MT model)",
        ),
    )

    # Whisper Large-v3 Turbo
    registry.register_asr(
        "whisper",
        factory=_whisper_asr_factory,
        capabilities=BackendCapabilities(
            runtime="faster_whisper",
            device="cuda",
            source_lang="ja",
            vram_gb=1.7,
            description="Whisper Large-v3 Turbo via faster-whisper (CPU/CUDA)",
        ),
    )

    # Gemma 4 E4B translation
    registry.register_translate(
        "gemma4",
        factory=_gemma4_translate_factory,
        capabilities=BackendCapabilities(
            runtime="llama_cpp",
            device="cuda",
            source_lang="ja",
            target_lang="en",
            vram_gb=5.0,
            description="Gemma 4 E4B via llama.cpp (CUDA GPU)",
        ),
    )

    # PLaMo 3 Translate
    registry.register_translate(
        "plamo",
        factory=_plamo_translate_factory,
        capabilities=BackendCapabilities(
            runtime="llama_cpp",
            device="cuda",
            source_lang="ja",
            target_lang="en",
            vram_gb=1.8,
            description="PLaMo 3 Translate 2B via llama.cpp (CUDA GPU)",
        ),
    )

    registry.register_translate(
        "plamo08b", factory=_plamo08b_translate_factory,
        capabilities=BackendCapabilities(runtime="llama_cpp", device="cuda",
            source_lang="ja", target_lang="en", vram_gb=1.0,
            description="PLaMo 3 Translate 0.8B"),
    )

    # PLaMo 3 Translate 8B
    # VRAM breakdown for Q3_K_M 8B with context_size=8192, parallel_slots=2:
    #   - Model weights: ~4.0 GB (Q3_K_M quantization)
    #   - KV cache: ~1.0 GB (8192 context × 2 slots × ~64B per token)
    #   - Compute buffers: ~0.5 GB (FP16 intermediate activations)
    #   - Total: ~5.5 GB
    registry.register_translate(
        "plamo8b",
        factory=_plamo8b_translate_factory,
        capabilities=BackendCapabilities(
            runtime="llama_cpp",
            device="cuda",
            source_lang="ja",
            target_lang="en",
            vram_gb=5.5,
            description="PLaMo 3 Translate 8B via llama.cpp (CUDA GPU)",
        ),
    )

    # Hy-MT2 7B translation
    registry.register_translate(
        "hymt",
        factory=_hymt_translate_factory,
        capabilities=BackendCapabilities(
            runtime="llama_cpp",
            device="cuda",
            source_lang="ja",
            target_lang="en",
            vram_gb=4.5,
            description="Hy-MT2 7B via llama.cpp (CUDA GPU)",
        ),
    )

    registry.register_translate(
        "hymt3",
        factory=_hymt3_translate_factory,
        capabilities=BackendCapabilities(
            runtime="llama_cpp",
            device="cuda",
            source_lang="ja",
            target_lang="en",
            vram_gb=3.5,
            description="Hy-MT3 1.8B Q8_0 via llama.cpp (CUDA GPU)",
        ),
    )


def _silero_vad_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for Silero VAD Segmenter."""
    from .config import VadConfig
    from .vad import Segmenter
    if isinstance(config, dict):
        config = VadConfig(**config)
    return Segmenter(config)


def _haas_asr_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for Haas-ja-v1.0 ASR."""
    from .asr.haas import HaasASR
    from .config import AsrConfig
    if isinstance(config, dict):
        config = dict(config)
        # Haas is the default ASR backend — if model_path is missing, use the
        # compatible default "haas-ja-v1.0". But if it was explicitly cleared
        # (empty string), keep it empty so the backend constructor raises a
        # clear missing-model error.
        if "model_path" not in config:
            config["model_path"] = "haas-ja-v1.0"
        config = AsrConfig(**config)
    context = kwargs.pop("context", "")
    # Support both positional and keyword args for context
    if isinstance(context, str):
        return HaasASR(config, context=context)
    # If context was passed as positional (old signature), use kwargs
    kwargs.pop("glossary", None)
    return HaasASR(config, context=context)


def _haas15_asr_factory(config: Any, **kwargs: Any) -> Any:
    """Use the independent v1.5 checkpoint and its upgraded runtime."""
    from .config import HAAS15_MODEL_NAME, HAAS15_RUNTIME_PATH, AsrConfig

    if isinstance(config, dict):
        config = AsrConfig(**({"model_path": HAAS15_MODEL_NAME,
                              "speech_server_path": HAAS15_RUNTIME_PATH,
                              "haas_transcript_mode": "verbatim"} | config))
    if not config.model_path.strip():
        raise ValueError("Haas v1.5 requires its model name or a local v1.5 GGUF")
    if config.model_path.casefold().startswith("haas-ja-v1.0"):
        raise ValueError("Haas v1.5 cannot use the original Haas model name")
    config = replace(config, haas_dialogue_recovery=False,
                     haas_transcript_mode=config.haas_transcript_mode or "verbatim")
    return _haas_asr_factory(config, **kwargs)


def _haas_dialogue_asr_factory(config: Any, **kwargs: Any) -> Any:
    """Require a local Dialogue GGUF; never silently start original Haas."""
    from .config import HAAS_DIALOGUE_MODEL_PATH, AsrConfig

    if isinstance(config, dict):
        config = dict(config)
        config.setdefault("model_path", HAAS_DIALOGUE_MODEL_PATH)
        config.setdefault("haas_dialogue_recovery", True)
        config = AsrConfig(**config)
    path = Path(config.model_path).expanduser()
    if path.suffix.casefold() != ".gguf" or not path.is_file():
        raise ValueError(
            "DeNA Haas Dialogue needs a verified speech.cpp-compatible local GGUF. "
            "Set the ASR model path in the GUI or [asr.haas-dialogue] model_path "
            f"in config.toml. Expected: {path}"
        )
    config = replace(config, model_path=str(path.resolve()))
    return _haas_asr_factory(config, **kwargs)


def _nemotron_dialogue_factory(config: Any, **kwargs: Any) -> Any:
    from .config import AsrConfig
    if isinstance(config, dict):
        config = AsrConfig(**({"model_path": "nemotron-3.5-asr-streaming-0.6b-ja-dialogue"} | config))
    if not config.model_path:
        raise ValueError("Nemotron Dialogue model path or speech.cpp model name required")
    # Reuse the owned speech server and Japanese safety filters; no Haas-only options.
    config = replace(config, haas_keywords=[], haas_context_keywords=[],
                     haas_noise_reduction="", haas_dialogue_recovery=False)
    return _haas_asr_factory(config, **kwargs)


def _kanaria_factory(config: Any, **kwargs: Any) -> Any:
    from .asr.kanaria import KanariaASR
    from .config import AsrConfig
    if isinstance(config, dict):
        config = AsrConfig(**({"model_path": "models/kanaria/onnx/v1_0", "threads": 4} | config))
    return KanariaASR(replace(config, cuda_device=-1))


def _qwen3_asr_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for Qwen3-ASR.

    Qwen3-ASR must never inherit Haas's model path from dataclass defaults.
    Defaults to the standard local Q8_0 checkpoint with BF16 audio projector
    when available; explicit projector choices are preserved.
    """
    from .asr.qwen3_asr import Qwen3ASR
    from .config import AsrConfig
    if isinstance(config, dict):
        config = dict(config)
        # Qwen3-ASR is NOT the default ASR — do NOT inherit Haas model path.
        config.setdefault("model_path", "")
        config = AsrConfig(**config)
    model_path = config.model_path.strip() or _find_qwen3_asr_model()
    if not model_path:
        raise ValueError(
            f"Qwen3-ASR default model {_QWEN3_ASR_DEFAULT_MODEL} was not found and no model is configured. "
            "Set asr.model_path to a Qwen3-ASR GGUF model file, "
            "or configure [asr.qwen3-asr] model_path in config.toml."
        )
    mmproj_path = config.mmproj_path.strip() or _find_qwen3_asr_mmproj(model_path)
    if not mmproj_path:
        model = Path(model_path).expanduser()
        expected_projector = model.with_name(f"mmproj-{model.name}")
        raise ValueError(
            f"Qwen3-ASR has no audio projector (mmproj) configured and no matching "
            f"sibling at {expected_projector}. Place the matching projector beside "
            "the checkpoint or set [asr.qwen3-asr] mmproj_path or --asr-mmproj explicitly."
        )

    model_family = _qwen3_asr_family(model_path)
    mmproj_family = _qwen3_asr_family(mmproj_path)
    if model_family and mmproj_family and model_family != mmproj_family:
        raise ValueError(
            f"Qwen3-ASR model ({model_family}) and mmproj ({mmproj_family}) "
            "are from different model sizes. Configure a matching pair."
        )
    model_name = Path(model_path).name
    projector_name = f"mmproj-{model_name}"
    allowed_projectors = {name.casefold() for name in _qwen3_projector_names(model_name)}
    if (model_name.casefold().startswith("mmproj-")
            or Path(mmproj_path).name.casefold() not in allowed_projectors):
        raise ValueError(
            f"Qwen3-ASR model and mmproj do not match: {model_name} and "
            f"{Path(mmproj_path).name}. Use the matching projector {projector_name}."
        )
    config = replace(config, model_path=model_path, mmproj_path=mmproj_path)

    context = kwargs.pop("context", "")
    return Qwen3ASR(config, context=context)


def _ruby_asr_factory(config: Any, **kwargs: Any) -> Any:
    from .asr.ruby_asr import RubyASR
    from .config import AsrConfig, Config, get_backend_config
    from .model_discovery import models_root
    from .ruby_models import DECODER, PROJECTOR, validate_pair

    if isinstance(config, dict):
        defaults = get_backend_config(Config(), "asr", "ruby-asr")
        config = AsrConfig(**(defaults | config))
    model = Path(config.model_path).expanduser() if config.model_path else models_root() / "ruby-asr" / DECODER
    if model == Path("models/ruby-asr") / DECODER and not model.is_file():
        model = models_root() / "ruby-asr" / DECODER
    projector = Path(config.mmproj_path) if config.mmproj_path else model.with_name(PROJECTOR)
    validate_pair(model, projector)
    return RubyASR(replace(config, model_path=str(model), mmproj_path=str(projector)))


def _lfm3_direct_factory(config: Any, **kwargs: Any) -> Any:
    from .asr.lfm3_direct import LFM3Direct
    from .config import AsrConfig, Config, get_backend_config
    from .lfm3_models import DECODER, PROJECTOR, validate_pair
    from .model_discovery import models_root

    if isinstance(config, dict):
        defaults = get_backend_config(Config(), "asr", "lfm3-direct")
        config = AsrConfig(**(defaults | config))
    model = Path(config.model_path).expanduser() if config.model_path else models_root() / "lfm3-audio" / DECODER
    if model == Path("models/lfm3-audio") / DECODER and not model.is_file():
        model = models_root() / "lfm3-audio" / DECODER
    projector = Path(config.mmproj_path).expanduser() if config.mmproj_path else model.with_name(PROJECTOR)
    validate_pair(model, projector)
    return LFM3Direct(replace(config, model_path=str(model), mmproj_path=str(projector),
                              language="ja", qwen_context_bias=False, qwen_cache_prompt=False,
                              qwen_reliable_decode=True, qwen_recover_empty_short=False))


def _qwen3_asr_family(path: str) -> str | None:
    """Recognize Qwen3-ASR model size in an official-style GGUF filename."""
    import re
    match = re.search(r"qwen3[-_.]?asr[-_.]?(0\.6|1\.7)b", Path(path).name, re.IGNORECASE)
    return match.group(1) if match else None


def _qwen3_asr_candidates() -> list[str]:
    """Find local GGUF candidates without downloading files or trusting the CWD."""
    import glob
    project_root = Path(__file__).resolve().parents[2]
    roots = (project_root / "models", Path.cwd() / "models")
    found: set[Path] = set()
    for base in roots:
        if not base.is_dir():
            continue
        for pattern in ("*.gguf", "*.GGUF"):
            for path in glob.glob(str(base / "**" / pattern), recursive=True):
                if _qwen3_asr_family(path):
                    found.add(Path(path))
    return sorted(map(str, found))


def _find_qwen3_asr_model() -> str:
    """Select the standard checkpoint only. Other checkpoints require an override."""
    candidates = [
        path for path in _qwen3_asr_candidates()
        if Path(path).name.casefold() == _QWEN3_ASR_DEFAULT_MODEL.casefold()
    ]
    if len(candidates) == 1:
        logger.info("Found Qwen3-ASR model: %s", candidates[0])
        return candidates[0]
    if len(candidates) > 1:
        raise ValueError(
            "Multiple Qwen3-ASR GGUF copies of the standard checkpoint found. "
            "Set [asr.qwen3-asr] model_path explicitly: "
            + ", ".join(candidates)
        )
    return ""


def _qwen3_projector_names(model_name: str) -> list[str]:
    """Only exact checkpoint identity; allow higher precision for known pairs."""
    if model_name.casefold() == _QWEN3_ASR_DEFAULT_MODEL.casefold():
        return [_QWEN3_ASR_BF16_PROJECTOR, f"mmproj-{model_name}"]
    # The JA fine-tune has a distinct encoder. Never use the base Qwen mmproj
    # just because the model size is the same. These optional names are accepted
    # only for an explicitly selected JA checkpoint and must come from its weights.
    if model_name.casefold() == "qwen3-asr-1.7b-ja-q8_0.gguf":
        return ["mmproj-Qwen3-ASR-1.7B-JA-BF16.gguf",
                "mmproj-Qwen3-ASR-1.7B-JA-F16.gguf", f"mmproj-{model_name}"]
    return [f"mmproj-{model_name}"]


def _find_qwen3_asr_mmproj(model_path: str) -> str:
    """Prefer a higher-precision projector from the exact checkpoint."""
    model = Path(model_path).expanduser()
    names = _qwen3_projector_names(model.name)
    for name in names:
        projector = model.with_name(name)
        if projector.is_file() and projector.resolve().parent == model.resolve().parent:
            return str(projector)
    return ""


def _whisper_asr_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for Whisper Large-v3 Turbo.

    Passes is_explicit flag so Whisper knows whether the model path was
    explicitly configured (GUI/CLI override or backend profile) vs inherited
    from common config (e.g., Haas default).

    Whisper must never inherit Haas's model path from dataclass defaults.
    """
    from .asr.whisper_turbo import WhisperASR
    from .config import AsrConfig
    if isinstance(config, dict):
        config = dict(config)
        # Determine if model_path was explicitly set for this backend
        is_explicit = kwargs.pop("_whisper_is_explicit", False)
        # Whisper is NOT the default ASR — do NOT inherit Haas model path.
        # If model_path is present in config (even empty), use it as-is.
        # If absent, set empty so Whisper searches its own HF cache.
        if "model_path" not in config:
            config["model_path"] = ""
            is_explicit = False
        config = AsrConfig(**config)
    else:
        is_explicit = False
    context = kwargs.pop("context", "")
    return WhisperASR(config, context=context, is_explicit=is_explicit)


def _gemma4_translate_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for Gemma 4 E4B translation."""
    from .config import TranslateConfig
    from .glossary import Glossary
    from .stream_context import StreamContext
    from .translate.gemma4 import Gemma4Translator
    if isinstance(config, dict):
        config = dict(config)
        # Gemma4 is the default translation backend — if model_path is missing,
        # use the compatible default. But if explicitly cleared, keep it empty.
        if "model_path" not in config:
            config["model_path"] = "models/gemma4/google_gemma-4-E4B-it-Q4_K_M.gguf"
        config = TranslateConfig(**config)
    glossary = kwargs.get("glossary", Glossary({}))
    stream = kwargs.get("stream", StreamContext())
    gpu_layers = kwargs.get("gpu_layers", None)
    return Gemma4Translator(config, glossary, stream=stream, gpu_layers=gpu_layers)


def resolve_local_plamo_model_path(backend_name: str, configured_path: str = "") -> str:
    """Find an installed PLaMo GGUF only when no model was configured.

    Keep 2B ('plamo') and 8B ('plamo8b') isolated. Never choose a random
    quantization when multiple matching files are installed, and never
    override a user-selected path (including an invalid one).
    """
    import re
    from pathlib import Path

    if configured_path and configured_path.strip():
        return configured_path
    size = {"plamo": "2", "plamo08b": "0.8", "plamo8b": "8"}.get(backend_name)
    if size is None:
        return configured_path or ""

    project_models = Path(__file__).resolve().parents[2] / "models"
    roots = (project_models, Path.cwd() / "models")
    candidates: set[Path] = set()
    model_size = re.compile(rf"(?:^|[-_]){re.escape(size)}b(?:[-_.]|$)")
    for root in roots:
        if not root.is_dir():
            continue
        for pattern in ("*.gguf", "*.GGUF"):
            for path in root.rglob(pattern):
                name = path.name.casefold()
                if ("plamo" in name and "translate" in name
                        and model_size.search(name) and path.is_file()):
                    candidates.add(path.resolve())

    matches = sorted(candidates)
    if len(matches) == 1:
        logger.info("Found PLaMo %sB translation model: %s", size, matches[0])
        return str(matches[0])
    if len(matches) > 1:
        raise ValueError(
            f"Multiple PLaMo {size}B GGUF models found; specify "
            f"[translate.{backend_name}] model_path explicitly: "
            + ", ".join(str(path) for path in matches)
        )
    return ""


def _plamo_translate_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for PLaMo 3 Translate translation.

    PLaMo must never inherit Gemma4's model path from dataclass defaults.
    Raises a clear error if no PLaMo model is configured.
    """
    from .config import TranslateConfig
    from .glossary import Glossary
    from .stream_context import StreamContext
    from .translate.plamo import PlamoTranslator
    if isinstance(config, dict):
        config = dict(config)
        # PLaMo is NOT the default translation backend — do NOT inherit Gemma4 path.
        if "model_path" not in config:
            config["model_path"] = ""
        config = TranslateConfig(**config)
    # Resolve installed PLaMo 2B without borrowing Gemma or PLaMo 8B paths.
    resolved = resolve_local_plamo_model_path("plamo", config.model_path)
    if resolved != config.model_path:
        from dataclasses import replace
        config = replace(config, model_path=resolved)
    if not config.model_path or not config.model_path.strip():
        raise ValueError(
            "PLaMo translation backend selected but no PLaMo model is configured. "
            "Set translate.model_path to a PLaMo 3 Translate GGUF model file, "
            "or configure [translate.plamo] model_path in config.toml."
        )
    glossary = kwargs.get("glossary", Glossary({}))
    stream = kwargs.get("stream", StreamContext())
    gpu_layers = kwargs.get("gpu_layers", None)
    return PlamoTranslator(config, glossary, stream=stream, gpu_layers=gpu_layers)


def _plamo08b_translate_factory(config: Any, **kwargs: Any) -> Any:
    from .config import TranslateConfig
    from .glossary import Glossary
    from .stream_context import StreamContext
    from .translate.plamo import PlamoTranslator
    if isinstance(config, dict):
        config = TranslateConfig(**({"model_path": "", "gpu_layers": -1} | config))
    model = resolve_local_plamo_model_path("plamo08b", config.model_path)
    if not model:
        raise ValueError("Install PLaMo 3 Translate 0.8B GGUF or specify [translate.plamo08b] model_path")
    return PlamoTranslator(replace(config, model_path=model),
                           kwargs.get("glossary", Glossary({})),
                           stream=kwargs.get("stream", StreamContext()),
                           gpu_layers=kwargs.get("gpu_layers"))


def _hymt_translate_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for Hy-MT2 7B translation.

    Hy-MT2 must never inherit Gemma4's model path from dataclass defaults.
    Raises a clear error if no Hy-MT2 model is configured.
    """
    from .config import TranslateConfig
    from .glossary import Glossary
    from .stream_context import StreamContext
    from .translate.hymt import HymtTranslator
    if isinstance(config, dict):
        config = dict(config)
        # Hy-MT2 is NOT the default translation backend — do NOT inherit Gemma4 path.
        if "model_path" not in config:
            config["model_path"] = ""
        config = TranslateConfig(**config)
    # Validate Hy-MT2 model is configured before attempting to load it
    if not config.model_path or not config.model_path.strip():
        raise ValueError(
            "Hy-MT2 translation backend selected but no Hy-MT2 model is configured. "
            "Set translate.model_path to a Hy-MT2 7B GGUF model file, "
            "or configure [translate.hymt] model_path in config.toml."
        )
    glossary = kwargs.get("glossary", Glossary({}))
    stream = kwargs.get("stream", StreamContext())
    gpu_layers = kwargs.get("gpu_layers", None)
    return HymtTranslator(config, glossary, stream=stream, gpu_layers=gpu_layers)


def _hymt3_translate_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for Hy-MT3 1.8B translation using the shared Hy-MT runtime."""
    from .config import TranslateConfig
    from .glossary import Glossary
    from .stream_context import StreamContext
    from .translate.hymt3 import HyMT3Translator
    if isinstance(config, dict):
        config = dict(config)
        config.setdefault("model_path", "models/hy-mt/Hy-MT3-1.8B-Q8_0.gguf")
        config = TranslateConfig(**config)
    if not config.model_path or not config.model_path.strip():
        raise ValueError(
            "Hy-MT3 translation backend selected but no Hy-MT3 model is configured. "
            "Set translate.model_path to the official Hy-MT3 1.8B Q8_0 GGUF file, "
            "or configure [translate.hymt3] model_path in config.toml."
        )
    glossary = kwargs.get("glossary", Glossary({}))
    stream = kwargs.get("stream", StreamContext())
    gpu_layers = kwargs.get("gpu_layers", None)
    return HyMT3Translator(config, glossary, stream=stream, gpu_layers=gpu_layers)


def _plamo8b_translate_factory(config: Any, **kwargs: Any) -> Any:
    """Factory for PLaMo 3 Translate 8B.

    Reuses the same PlamoTranslator class as PLaMo 2B but with a different
    model path. PLaMo 8B must never inherit Gemma4's or PLaMo 2B's model path.
    """
    from .config import TranslateConfig
    from .glossary import Glossary
    from .stream_context import StreamContext
    from .translate.plamo import PlamoTranslator
    if isinstance(config, dict):
        config = dict(config)
        # PLaMo 8B is NOT the default translation backend — do NOT inherit Gemma4 path.
        if "model_path" not in config:
            config["model_path"] = ""
        config = TranslateConfig(**config)
    # Resolve installed PLaMo 8B without borrowing PLaMo 2B paths.
    resolved = resolve_local_plamo_model_path("plamo8b", config.model_path)
    if resolved != config.model_path:
        from dataclasses import replace
        config = replace(config, model_path=resolved)
    if not config.model_path or not config.model_path.strip():
        raise ValueError(
            "PLaMo 8B translation backend selected but no PLaMo 8B model is configured. "
            "Set translate.model_path to a PLaMo 3 Translate 8B GGUF model file, "
            "or configure [translate.plamo8b] model_path in config.toml."
        )
    glossary = kwargs.get("glossary", Glossary({}))
    stream = kwargs.get("stream", StreamContext())
    gpu_layers = kwargs.get("gpu_layers", None)
    return PlamoTranslator(config, glossary, stream=stream, gpu_layers=gpu_layers)


__all__ = [
    "BackendCapabilities",
    "BackendEntry",
    "ModelRegistry",
    "_plamo8b_translate_factory",
    "get_default_registry",
]
