"""CLI entry point: uv run video-translate <youtube-url | audio file> [options]."""

import argparse
import importlib.util
import logging
import math
import os
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path


def main() -> None:
    with ExitStack() as resources:
        from .runtime_diagnostics import record_event
        try:
            _main(resources)
        except BaseException as exc:
            record_event("application_shutdown", expected=isinstance(exc, (KeyboardInterrupt, SystemExit)),
                         error=type(exc).__name__)
            raise
        else:
            record_event("application_shutdown", expected=True)


def _main(resources: ExitStack) -> None:
    parser = argparse.ArgumentParser(prog="video-translate")
    parser.add_argument("source", nargs="?", default=os.getenv("VIDEO_URL"),
                        help="YouTube URL (live or VOD) or a local audio/video file")
    parser.add_argument("--config", type=Path, default=Path("config.toml"))
    parser.add_argument("--mode", choices=["auto", "live", "vod"], default="auto",
                        help="auto (default) asks yt-dlp whether the URL is live right now")
    parser.add_argument("--start", metavar="TIME",
                        help="vod: start here (962, 16:02, 1:02:03, 16m2s); default: the URL's t= value")
    parser.add_argument("--fast", action="store_true",
                        help="vod: process as fast as possible instead of at 1x speed")
    parser.add_argument("--no-web", action="store_true", help="don't start the browser viewer")
    parser.add_argument("--simple-terminal", action="store_true",
                        help="print only JP/EN transcript lines (no timing columns)")
    parser.add_argument("--mpv", action="store_true",
                        help="watch in mpv, delayed so subtitles appear exactly when each line is spoken")
    parser.add_argument("--shared-gpu-playback", action="store_true",
                        help="limit VOD inference read-ahead during shared-GPU playback")
    parser.add_argument("--context-lines", type=int, choices=range(21), metavar="0..20",
                        help="previous dialogue lines given to the translator")
    parser.add_argument("--vad-max-utterance-s", type=float, metavar="SECONDS",
                        help="VOD stress-test override for VAD soft segment length; preserves config.toml")
    parser.add_argument("--vad-threshold", type=float, metavar="PROBABILITY",
                        help="benchmark-only VAD onset threshold override; preserves config.toml")
    parser.add_argument("--asr-language", choices=("ja", "auto"), help="Qwen recognition language (default: forced Japanese)")
    parser.add_argument("--asr-model", type=Path, help="ASR model path")
    parser.add_argument("--asr-mmproj", type=Path, help="Matching Qwen or Ruby audio projector GGUF")
    parser.add_argument("--speech-server", type=Path, help="speech.cpp executable path")
    parser.add_argument("--mt-model", type=Path, help="Translation GGUF model")
    parser.add_argument("--llama-server", type=Path, help="llama.cpp llama-server executable (CUDA)")
    parser.add_argument("--delay", type=float, metavar="SECONDS",
                        help="mpv: how far playback stays behind the pipeline")
    parser.add_argument("--video-quality", type=int, choices=(360, 480, 720, 1080),
                        help="YouTube maximum playback height; lower-quality fallback")
    parser.add_argument("--hwdec", choices=("no", "auto-safe"),
                        help="MPV hardware decode mode")
    parser.add_argument("--gui-control", action="store_true",
                        help="accept validated Qt player controls over loopback")
    parser.add_argument("--gui-control-port", type=int)
    parser.add_argument("--gui-control-token")
    parser.add_argument("--mpv-wid", type=int, metavar="HWND",
                        help="embed MPV into the supplied Windows native widget handle")
    diagnostics_option = parser.add_mutually_exclusive_group()
    diagnostics_option.add_argument("--diagnostics", action="store_true", default=None,
                                    help="record bounded application diagnostics")
    diagnostics_option.add_argument("--no-diagnostics", dest="diagnostics", action="store_false")
    parser.add_argument("--list-backends", action="store_true",
                        help="List available ASR and translation backends")
    parser.add_argument("--list-models", action="store_true",
                        help="List locally installed compatible GGUF and Whisper CT2 models")
    parser.add_argument("--asr-backend", type=str,
                        help="ASR backend name (e.g. haas, qwen3-asr, ruby-asr)")
    parser.add_argument("--translate-backend", type=str,
                        help="Translation backend name (e.g. gemma4, plamo, hymt, hymt3)")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    # Setup logging early
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    # Show available backends (before config load)
    if args.list_backends:
        from .registry import get_default_registry
        registry = get_default_registry()
        backends = registry.list_backends()
        print("\nAvailable backends:")
        for btype, names in backends.items():
            print(f"  {btype}: {', '.join(names) if names else '(none)'}")
        for btype, names in backends.items():
            for name in names:
                caps = registry.get_capabilities(btype, name)
                if caps:
                    print(f"    {name}: {caps.description} (runtime={caps.runtime}, device={caps.device})")
        print()
        return

    if args.list_models:
        from .model_discovery import inventory, models_root
        local_root = models_root()
        ggufs, whisper_folders = inventory(local_root)
        print(f"Local models directory: {local_root}", flush=True)
        print(f"Compatible GGUF files ({len(ggufs)}):", flush=True)
        for path in ggufs:
            print(f"  {path}", flush=True)
        print(f"Whisper CTranslate2 directories ({len(whisper_folders)}):", flush=True)
        for path in whisper_folders:
            print(f"  {path}", flush=True)
        if not ggufs and not whisper_folders:
            print("No structurally compatible model files found.", flush=True)
        return

    from urllib.parse import urlsplit
    source = args.source or ""
    try:
        parts = urlsplit(source)
        remote = parts.scheme in ("http", "https") and parts.hostname and '"' not in source
        valid = remote or Path(source).is_file()
    except (ValueError, OSError):
        valid = False
    if not valid:
        parser.error("Enter an HTTP(S) URL or an existing media file")

    handlers = [logging.StreamHandler()]
    if os.getenv("VIDEO_TRANSLATE_CLI_LOG"):
        console = handlers[0]
        console.setLevel(logging.WARNING)
        from logging.handlers import RotatingFileHandler
        Path("logs").mkdir(exist_ok=True)
        handlers.append(RotatingFileHandler("logs/run.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"))
        def report_failure(kind, error, traceback):
            logging.getLogger("auto_translate").critical("Translator stopped", exc_info=(kind, error, traceback))
        sys.excepthook = report_failure
    logging.basicConfig(
        handlers=handlers,
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s.%(msecs)03d %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    for noisy in ("httpx",):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from .windows_job import bind_process_tree
    bind_process_tree()
    stop = threading.Event()
    control = None
    from .windows_subprocess import check_running, guard_gui_spawns
    if args.gui_control:
        if not (args.gui_control_token and args.gui_control_port and 0 < args.gui_control_port <= 65535):
            parser.error("Missing GUI control connection")
        from .gui_control import BackendControl
        guard_gui_spawns()
        control = BackendControl(args.gui_control_port, args.gui_control_token, stop)
        resources.callback(control.close)

    from .config import load_config, mpv_youtube_format
    from .glossary import Glossary
    from .ingest import Ingest, resolve_source
    from .output.base import Output
    from .output.terminal import TerminalOutput
    from .output.web import WebOutput
    from .pipeline import run
    from .session_cache import SessionSubtitleCache

    cfg = load_config(args.config)
    if args.vad_max_utterance_s is not None:
        if not math.isfinite(args.vad_max_utterance_s) or not 3.0 <= args.vad_max_utterance_s <= 30.0:
            parser.error("--vad-max-utterance-s must be a finite number between 3 and 30")
        if args.mode == "live":
            parser.error("--vad-max-utterance-s is a VOD-only benchmark override")
        cfg.vad.max_utterance_s = args.vad_max_utterance_s
    if args.vad_threshold is not None:
        if (not math.isfinite(args.vad_threshold)
                or not cfg.vad.neg_threshold <= args.vad_threshold <= 1.0):
            parser.error("--vad-threshold must be finite and between VAD neg_threshold and 1.0")
        if args.mode == "live":
            parser.error("--vad-threshold is a VOD-only benchmark override")
        cfg.vad.threshold = args.vad_threshold

    # Collect explicit CLI overrides for backend config precedence.
    # These must override both common config AND backend-specific profiles.
    asr_cli_overrides = {}
    translate_cli_overrides = {}
    for option, section, field_name, override_dict in (
        ("asr_language", cfg.asr, "language", asr_cli_overrides),
        ("asr_model", cfg.asr, "model_path", asr_cli_overrides),
        ("asr_mmproj", cfg.asr, "mmproj_path", asr_cli_overrides),
        ("speech_server", cfg.asr, "speech_server_path", asr_cli_overrides),
        ("mt_model", cfg.translate, "model_path", translate_cli_overrides),
        ("llama_server", cfg.translate, "server_path", translate_cli_overrides),
        ("context_lines", cfg.translate, "context_lines", translate_cli_overrides),
    ):
        value = getattr(args, option)
        if value is not None:
            str_value = str(value) if isinstance(value, Path) else value
            setattr(section, field_name, str_value)
            override_dict[field_name] = str_value
    if args.diagnostics is not None:
        cfg.diagnostics.enabled = args.diagnostics
    if args.asr_backend is not None:
        cfg.models.asr_backend = args.asr_backend
    if args.translate_backend is not None:
        cfg.models.translate_backend = args.translate_backend
    from .runtime_diagnostics import configure_diagnostics, record_event
    diagnostics = configure_diagnostics(cfg.diagnostics)
    resources.callback(diagnostics.close)
    def record_cleanup():
        from .windows_subprocess import owned_process_status
        record_event("subprocess_cleanup", processes=owned_process_status())
    resources.callback(record_cleanup)
    record_event("application_start", context_lines=cfg.translate.context_lines)
    if os.getenv("VIDEO_TRANSLATE_CLI_LOG"):
        import shutil

        from .output.mpv import find_mpv
        for tool in ("ffmpeg", "deno"):
            if not shutil.which(tool):
                parser.error(f"{tool} missing from PATH. See README.md for runtime setup.")
        if importlib.util.find_spec("yt_dlp") is None:
            parser.error("yt-dlp is not installed in this Python environment")
        if args.mpv or cfg.mpv.enabled:
            find_mpv(cfg.mpv.path)

    if args.delay is not None:
        cfg.mpv.delay_s = args.delay
    if args.hwdec is not None:
        cfg.mpv.hwdec = args.hwdec
    if args.gui_control and not (args.gui_control_token and args.gui_control_port
                                 and 0 < args.gui_control_port <= 65535):
        parser.error("GUI control socket missing. Update the GUI launcher and backend together.")
    if args.gui_control and not args.mpv_wid:
        parser.error("--gui-control requires --mpv-wid")
    if args.mpv_wid is not None:
        if sys.platform != "win32" or args.mpv_wid <= 0:
            parser.error("--mpv-wid requires a positive Windows HWND")
        cfg.mpv.window_id = args.mpv_wid

    log = logging.getLogger("auto_translate")
    if args.shared_gpu_playback:
        cfg.ingest.vod_max_audio_lead_s = min(cfg.ingest.vod_max_audio_lead_s, 30.0)
        log.info("Shared GPU playback: VOD audio lead capped at %.1fs",
                 cfg.ingest.vod_max_audio_lead_s)
    check_running()
    source = resolve_source(
        args.source,
        args.mode,
        args.start,
        args.fast,
        cfg.ingest,
    )

    if args.video_quality is not None and not Path(args.source).exists():
        cfg.mpv.ytdlp_format = mpv_youtube_format(
            args.video_quality, live=source.live,
        )
        log.info(
            "MPV YouTube quality: up to %dp, lower fallback (%s)",
            args.video_quality,
            "live HLS" if source.live else "VOD HTTPS/DASH first",
        )

    # Video metadata biases ASR spellings and gives translation scene context.
    from .config import vad_for_source

    # Load models before starting ingest: ASR first (fixed size), then size
    # translation offload from measured free memory.
    from .gpu_budget import GpuBudget
    from .registry import get_default_registry
    from .stream_context import describe_stream
    check_running()
    vad_backend_name = cfg.models.vad_backend
    vad_cfg = vad_for_source(cfg.vad, live=bool(source.live))
    if cfg.models.asr_backend == "haas-dialogue":
        from .config import vad_for_haas_dialogue
        vad_cfg = vad_for_haas_dialogue(vad_cfg)
        log.info(
            "Haas Dialogue VAD: shared Qwen settings model=%s onset=%.2f exit=%.2f "
            "min_speech=%dms min_silence=%dms smoothing=%d cap=%.1fs "
            "dynamic=%s VAD-negative probing=%s",
            vad_cfg.model_dir or "Lite bundled",
            vad_cfg.threshold, vad_cfg.neg_threshold, vad_cfg.min_speech_ms,
            vad_cfg.min_silence_ms, vad_cfg.prob_smooth_frames,
            vad_cfg.max_utterance_s, vad_cfg.dynamic_threshold,
            "on" if vad_cfg.fallback_s > 0 else "off",
        )
    elif cfg.models.asr_backend == "lfm3-direct":
        from .config import vad_for_ruby_game_audio
        cli_vad = set()
        if args.vad_max_utterance_s is not None:
            cli_vad.add("max_utterance_s")
        if args.vad_threshold is not None:
            cli_vad.add("threshold")
        vad_cfg = vad_for_ruby_game_audio(
            vad_cfg, live=bool(source.live), profile={},
            explicit_keys=set(cfg.vad_explicit_keys), profile_keys=set(), cli_keys=cli_vad,
        )
        vad_cfg.fallback_s = 0.0
    elif cfg.models.asr_backend == "ruby-asr":
        from .config import get_backend_config, vad_for_ruby_game_audio
        ruby_vad_profile = get_backend_config(cfg, "asr", "ruby-asr",
                                              explicit_overrides=asr_cli_overrides)
        explicit_vad = set(cfg.vad_explicit_keys)
        cli_vad = set()
        if args.vad_max_utterance_s is not None:
            cli_vad.add("max_utterance_s")
        if args.vad_threshold is not None:
            cli_vad.add("threshold")
        vad_cfg = vad_for_ruby_game_audio(
            vad_cfg, live=bool(source.live), profile=ruby_vad_profile,
            explicit_keys=explicit_vad,
            profile_keys=set(cfg.asr_profiles.get("ruby-asr", {})), cli_keys=cli_vad,
        )
    elif cfg.models.asr_backend == "qwen3-asr":
        from .config import get_backend_config, vad_for_qwen_game_audio
        qwen_vad_profile = get_backend_config(cfg, "asr", cfg.models.asr_backend,
                                              explicit_overrides=asr_cli_overrides)
        vad_cfg = vad_for_qwen_game_audio(
            vad_cfg, live=bool(source.live), explicit_keys=(cfg.vad_explicit_keys | (
                {"max_utterance_s"} if args.vad_max_utterance_s is not None else set())),
            live_cap_s=qwen_vad_profile["qwen_live_max_utterance_s"],
            threshold=(args.vad_threshold if args.vad_threshold is not None
                       else qwen_vad_profile["qwen_vad_threshold"]))
    elif cfg.models.asr_backend in {"haas", "haas15"}:
        from .config import vad_for_haas_game_audio
        original_threshold = vad_cfg.threshold
        vad_cfg = vad_for_haas_game_audio(
            vad_cfg, explicit_threshold=(args.vad_threshold is not None or "threshold" in cfg.vad_explicit_keys),
        )
        log.info(
            "Haas game-audio guard: VAD threshold %.2f -> %.2f; "
            "VAD-negative probing disabled; short Japanese replies preserved",
            original_threshold, vad_cfg.threshold,
        )
    if cfg.models.asr_backend == "whisper" and vad_cfg.fallback_s > 0:
        # Forced-Japanese Whisper tends to invent text on speech-negative
        # game audio/music. Preserve ordinary VAD and short-speech recovery,
        # but do not generate speculative VAD-negative probes for Whisper.
        vad_cfg.fallback_s = 0.0
        log.info("Whisper anti-hallucination: VAD-negative probing disabled")
    log.info("Effective VAD: ASR=%s threshold=%.3f exit=%.3f min_speech=%dms "
             "min_silence=%dms padding=%dms soft_cap=%.1fs hard_cap=%.1fs "
             "dynamic=%s negative_probe=%s explicit=%s",
             cfg.models.asr_backend, vad_cfg.threshold, vad_cfg.neg_threshold,
             vad_cfg.min_speech_ms, vad_cfg.min_silence_ms, vad_cfg.speech_pad_ms,
             vad_cfg.max_utterance_s, vad_cfg.max_utterance_s + vad_cfg.max_split_extension_s,
             vad_cfg.dynamic_threshold, vad_cfg.fallback_s > 0, sorted(cfg.vad_explicit_keys))
    registry = get_default_registry()
    try:
        # Pass the complete VadConfig so all user-configured settings are
        # preserved (thresholds, padding, short-reply, probability smoothing,
        # adaptive splitting, live/VOD limits, pause/split-context, fallback,
        # model directory, and device).
        from dataclasses import asdict
        segmenter = registry.create_vad(vad_backend_name, asdict(vad_cfg))
        log.info("VAD backend '%s' created via registry", vad_backend_name)
    except ValueError as exc:
        log.error("Failed to create VAD backend '%s': %s", vad_backend_name, exc)
        raise SystemExit(f"VAD backend '{vad_backend_name}' is not available: {exc}") from exc
    from .config import get_backend_config, resolve_model_identity
    mt_profile = get_backend_config(cfg, "translate", cfg.models.translate_backend,
                                    explicit_overrides=translate_cli_overrides)
    direct = cfg.models.asr_backend == "lfm3-direct"
    budget_profile = (get_backend_config(cfg, "asr", "lfm3-direct",
                                         explicit_overrides=asr_cli_overrides) if direct else mt_profile)
    budget = GpuBudget(cfg.gpu_budget, device=budget_profile["cuda_device"])
    resources.callback(budget.close)
    glossary = Glossary.load(Path(cfg.translate.glossary))
    metadata = source.timeline
    meta = metadata or {}
    glossary = glossary.for_stream("\n".join((str(meta.get("title") or ""),
                                              " ".join(map(str, meta.get("tags") or [])))))
    if glossary.active_topics:
        log.info("Glossary topics: %s", ", ".join(glossary.active_topics))
    stream_context = describe_stream(metadata, glossary)
    if stream_context.host or stream_context.cast:
        log.info("Stream context: host=%s cast=%s", stream_context.host or "-",
                 "、".join(stream_context.cast) or "-")
    t0 = time.perf_counter()
    check_running()

    # Create ASR backend via registry with backend-specific profile first,
    # then derive timeout from the effective merged profile.
    from .llama_server import LlamaServerError
    from .registry import get_default_registry
    registry = get_default_registry()
    asr_backend_name = cfg.models.asr_backend
    asr_profile = get_backend_config(cfg, "asr", asr_backend_name,
                                     explicit_overrides=asr_cli_overrides if asr_cli_overrides else None,
                                     selected_backend=asr_backend_name)
    from .model_discovery import log_inventory, resolve_selected_model_paths
    log_inventory()
    # Resolve configured Qwen paths independently so an explicit checkpoint
    # or projector is never silently replaced by model discovery.
    if asr_backend_name in {"qwen3-asr", "ruby-asr", "lfm3-direct"}:
        configured = {key: value for key, value in asr_profile.items()
                      if key not in asr_cli_overrides}
        relocated = resolve_selected_model_paths("asr", asr_backend_name, configured)
        asr_profile.update({key: relocated[key] for key in configured})
    elif "model_path" not in asr_cli_overrides:
        asr_profile = resolve_selected_model_paths("asr", asr_backend_name, asr_profile)
    if asr_backend_name in {"haas", "haas15", "haas-dialogue"}:
        from .stream_context import scoped_haas_keywords
        scoped = scoped_haas_keywords(stream_context, asr_profile.get("haas_context_keywords", []))
        manual = asr_profile.get("haas_keywords", [])
        asr_profile["haas_keywords"] = list(dict.fromkeys([*manual, *scoped]))
        log.info("Haas keyword selection: manual=%d stream=%d", len(manual), len(scoped))
    # Derive timeout from the already-merged profile (backend-specific values
    # take precedence over common config). For live mode, use the shorter
    # live_response_timeout_s; for VOD, use response_timeout_s.
    response_timeout = asr_profile.get("response_timeout_s", cfg.asr.response_timeout_s)
    live_timeout = asr_profile.get("live_response_timeout_s", cfg.asr.live_response_timeout_s)
    decode_timeout = min(response_timeout, live_timeout) if source.live else response_timeout
    asr_profile["response_timeout_s"] = decode_timeout
    # For Whisper, determine if model_path was explicitly configured
    asr_identity = resolve_model_identity(cfg, "asr", asr_backend_name,
                                          explicit_overrides=asr_cli_overrides if asr_cli_overrides else None)
    whisper_kwargs = {}
    if asr_backend_name == "whisper" and asr_identity.get("model_path"):
        whisper_kwargs["_whisper_is_explicit"] = True
    # Keep Whisper-specific dependencies lazy when Haas/Qwen are selected.
    expected_asr_errors = (ValueError, LlamaServerError)
    if asr_backend_name == "whisper":
        from .asr.whisper_turbo import WhisperError
        expected_asr_errors += (WhisperError,)
    elif asr_backend_name in {"haas", "haas15", "haas-dialogue", "nemotron-dialogue"}:
        from .asr.haas import HaasError
        from .speech_server import SpeechServerError
        expected_asr_errors += (HaasError, SpeechServerError)
    if asr_backend_name == "kanaria":
        from .asr.kanaria import KanariaError
        expected_asr_errors += (KanariaError,)
    try:
        asr = registry.create_backend("asr", asr_backend_name, asr_profile,
                                      context=stream_context.recognition_text(),
                                      **whisper_kwargs)
    except expected_asr_errors as exc:
        # Expected configuration and model-file errors should be shown in the
        # GUI without an unhandled traceback. ExitStack still cleans resources.
        log.error("ASR backend '%s' failed to initialize: %s", asr_backend_name, exc)
        print(f"Error: ASR backend '{asr_backend_name}' cannot start: {exc}", file=sys.stderr)
        sys.exit(1)
    resources.callback(asr.close)
    if direct and asr.cfg.lfm3_name_hints:
        from .stream_context import lfm3_stream_name_pairs
        pairs = lfm3_stream_name_pairs(stream_context, glossary)
        asr.set_name_hints(pairs)
        log.info("LFM3 scoped name spellings: %d candidates", len(pairs))
    if asr_backend_name == "ruby-asr" and asr.cfg.qwen_context_bias:
        from .stream_context import qwen_stream_vocabulary
        asr.set_vocabulary_hint(", ".join(qwen_stream_vocabulary(stream_context, glossary)))
    if asr_backend_name == "qwen3-asr":
        from .stream_context import qwen_stream_vocabulary
        asr.set_context("、".join(qwen_stream_vocabulary(stream_context, glossary)))
        log.info("Qwen effective language=%s scoped vocabulary=%d cache_prompt=%s",
                 asr.cfg.language, len(asr._vocabulary_hint.split(", ")) if asr._vocabulary_hint else 0,
                 asr.cfg.qwen_cache_prompt)
        log.info("Qwen name-only recognition hints: %s",
                 asr._vocabulary_hint or "(none)")

    # Optional OverlaySubs-style fusion: Whisper alone supports safe, bounded
    # initial_prompt updates. Keep the regular stream metadata and glossary
    # in the translator for *all* backends, including Haas and Qwen3-ASR.
    name_fusion = None
    if cfg.name_fusion.enabled:
        if asr_backend_name == "whisper":
            from .name_fusion import NameFusion
            metadata_text = "\n".join((
                str(meta.get("title") or ""),
                " ".join(map(str, meta.get("tags") or [])),
            ))
            name_fusion = NameFusion(
                glossary, metadata_text, stream_context.recognition_text(),
                max_hints=cfg.name_fusion.max_hints,
                max_chars=cfg.name_fusion.max_prompt_chars,
                confirmations=cfg.name_fusion.confirmations,
            )
            log.info("Name fusion enabled (Whisper; %d scoped initial hints)",
                     len(name_fusion.hints()))
        else:
            log.info("Name fusion ASR hints unavailable for %s; "
                     "retaining normal translation glossary", asr_backend_name)
    qwen_name_correction = None
    if asr_backend_name in {"qwen3-asr", "ruby-asr"} and asr.cfg.qwen_name_correction:
        from .qwen_name_correction import QwenNameCorrection
        qwen_name_correction = QwenNameCorrection(glossary, stream_context)
        log.info("%s reading-aware post-ASR name correction enabled", asr_backend_name)
    budget.refresh()
    record_event("asr_loaded", backend=asr_backend_name, gpu=budget.snapshot())
    log.info("ASR %s ready in %.1fs (effective timeout %.1fs); measured GPU free=%s GB",
             asr_backend_name, time.perf_counter()-t0, decode_timeout, budget.free)

    t0 = time.perf_counter()
    check_running()
    if direct:
        translator = None
        layers_str = "N/A"
        log.info("LFM3 direct speech translation: no separate MT model will be loaded")
    else:
        translator = _load_translator(cfg, glossary, stream_context, budget, log, registry,
                                      translate_cli_overrides if translate_cli_overrides else None)
        record_event("mt_loaded", backend=cfg.models.translate_backend, gpu=budget.snapshot(),
                     gpu_layers=getattr(translator, "gpu_layers", None))
        translator_layers = getattr(translator, "gpu_layers", None)
        translator_total = getattr(translator, "layer_count", None)
        layers_str = f"{translator_layers}/{translator_total}" if translator_layers is not None else "N/A"
        log.info("Translation %s ready at %s GPU layers (%d glossary terms) in %.1fs; GPU free=%s GB",
                 cfg.models.translate_backend, layers_str, len(glossary.terms),
                 time.perf_counter()-t0, budget.free)
        resources.callback(translator.close)
    from .subtitle_clean import subtitle_language_policy
    resources.enter_context(subtitle_language_policy(False if direct else not mt_profile["suppress_japanese_in_english"]))
    use_mpv = args.mpv or cfg.mpv.enabled
    if use_mpv and not source.live and source.paced:
        from dataclasses import replace as dc_replace
        source = dc_replace(source, paced=False)
        log.info("MPV VOD: fast audio ingestion enabled for seek rebuffering")

    shared_live_hls = bool(use_mpv and source.live)
    if shared_live_hls:
        log.info("MPV live: synchronized shared local HLS audio/video enabled")
    ingest = Ingest(
        source,
        cfg.ingest,
        video_out="fmp4" if shared_live_hls else None,
        video_format=cfg.mpv.ytdlp_format if shared_live_hls else "",
    )

    outputs: list[Output] = []
    subtitle_cache = SessionSubtitleCache() if use_mpv and not source.live else None

    if cfg.output.terminal:
        outputs.append(TerminalOutput(simple=args.simple_terminal))

    if cfg.output.web and not args.no_web:
        outputs.append(
            WebOutput(
                cfg.output.web_host,
                cfg.output.web_port,
            )
        )

    # Optional, CPU-only spoken-language gate.
    language_filter = None
    if cfg.language_filter.enabled and not direct:
        try:
            from .text_filter import LanguageFilter
            language_filter = LanguageFilter(cfg.language_filter)
        except ImportError:
            log.warning(
                "Spoken-language filter module not available; continuing without "
                "English/Indonesian filtering. Install a language detection backend "
                "to enable this feature."
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "Spoken-language filter unavailable; continuing without "
                "English/Indonesian filtering: %s", exc,
            )

    check_running()
    playback_position = None
    if use_mpv:
        from .output.mpv import MpvOutput
        try:
            player = MpvOutput(cfg.mpv, ingest, stop, subtitle_cache=subtitle_cache)
            resources.enter_context(player)
            outputs.append(player)
            playback_position = player.playback_position
            if control:
                control.player = player
        except BaseException:
            ingest.stop()
            raise

    def relieve_pressure():
        request = getattr(translator, "request_gpu_relief", None)
        accepted = bool(callable(request) and request())
        record_event("gpu_headroom_relief_requested", accepted=accepted, gpu=budget.snapshot())
        return accepted

    budget.refresh()
    if budget.pressure_level in ("low", "critical"):
        relieve_pressure()
    asr_name = asr_backend_name
    source_language = ("direct Japanese-to-English" if direct
                       else "native auto-detection" if asr_name == "ruby-asr"
                       else "Japanese-first" if asr_name == "qwen3-asr"
                       else "Japanese only")
    mt_label = "bypassed (direct English)" if direct else f"{cfg.models.translate_backend}, {layers_str} GPU layers"
    print(f"ASR: {asr_name} | {source_language}"
          f" (CPU language filter: {'on' if language_filter else 'off'}) | "
          f"MT: {mt_label}", flush=True)
    # Apply effective backend profile values to shared config so the pipeline
    # sees backend-specific settings (context_lines, merge_fragments, timeouts, etc.)
    # instead of only common defaults. This preserves the precedence:
    # explicit CLI override > backend profile > common config.
    translate_profile = get_backend_config(cfg, "translate", cfg.models.translate_backend,
                                           explicit_overrides=translate_cli_overrides,
                                           selected_backend=cfg.models.translate_backend)
    for key in ("context_lines", "merge_fragments", "merge_max_gap_s", "merge_max_s",
                "live_merge_margin_s", "max_identical_cues", "timeout_s", "vod_merge_timeout_s"):
        if key in translate_profile:
            setattr(cfg.translate, key, translate_profile[key])

    if direct:
        cfg.translate.merge_fragments = False
        cfg.translate.context_lines = 0
    asr_profile = get_backend_config(cfg, "asr", asr_backend_name,
                                     explicit_overrides=asr_cli_overrides,
                                     selected_backend=asr_backend_name)
    for key in ("response_timeout_s", "live_response_timeout_s"):
        if key in asr_profile:
            setattr(cfg.asr, key, asr_profile[key])

    check_running()
    budget.start(relieve_pressure)
    try:
        run(
            ingest,
            cfg,
            asr,
            translator,
            outputs,
            stop,
            segmenter=segmenter,
            session_cache=subtitle_cache,
            playback_position=playback_position,
            language_filter=language_filter,
            diagnostics=diagnostics if cfg.diagnostics.enabled else None,
            name_fusion=name_fusion,
            qwen_name_correction=qwen_name_correction,
        )
    finally:
        budget.close()


def _load_translator(cfg, glossary, stream_context, budget, log, registry,
                     translate_cli_overrides=None):
    """Start translation backend, adapting GPU layers for llama.cpp-based models."""
    from .config import get_backend_config
    from .llama_server import LlamaServerError, gguf_block_count, require_gguf
    from .registry import resolve_local_plamo_model_path

    translate_backend_name = cfg.models.translate_backend
    translate_profile = get_backend_config(cfg, "translate", translate_backend_name,
                                           explicit_overrides=translate_cli_overrides,
                                           selected_backend=translate_backend_name)

    # Resolve the installed model BEFORE computing GPU layer allocation.
    # The factory also resolves paths for callers that bypass _load_translator.
    if translate_backend_name in ("plamo", "plamo08b", "plamo8b"):
        try:
            resolved_path = resolve_local_plamo_model_path(
                translate_backend_name, translate_profile.get("model_path", "")
            )
        except ValueError as exc:
            log.error("Translation backend '%s' model selection failed: %s", translate_backend_name, exc)
            print(f"Error: Translation backend '{translate_backend_name}' cannot start:\n  {exc}", file=sys.stderr)
            sys.exit(1)
        if resolved_path:
            translate_profile["model_path"] = resolved_path

    from .model_discovery import resolve_selected_model_paths
    if not translate_cli_overrides or "model_path" not in translate_cli_overrides:
        translate_profile = resolve_selected_model_paths("translate", translate_backend_name, translate_profile)

    headroom = cfg.gpu_budget.startup_headroom_gb
    auto = translate_profile.get("gpu_layers", -1) < 0
    layers = None if auto else translate_profile.get("gpu_layers", -1)
    if auto and budget.free is not None:
        layers = 0
        if budget.free > headroom:
            model_path = translate_profile.get("model_path")
            # Only compute GPU layers if we have a valid model path.
            # For non-default backends without a configured model, skip
            # the auto-layer calculation — the backend constructor will
            # raise a clear missing-model error instead of loading the
            # wrong model from cfg.translate.model_path.
            if model_path:
                model = require_gguf(model_path, "Translation model")
                layer_count = gguf_block_count(model) or 32
                from .gpu_budget import estimate_translation_layers
                layers = estimate_translation_layers(
                    budget.free, headroom, os.path.getsize(model), layer_count,
                    translate_profile.get("context_size", 4096))
                log.info("Initial MT GPU allocation: %d/%d layers, free=%.2f GB, reserve=%.2f GB",
                         layers, layer_count, budget.free, headroom)
    while True:
        try:
            translator = registry.create_backend("translate", translate_backend_name,
                                                 translate_profile, glossary=glossary, stream=stream_context,
                                                 gpu_layers=layers)
            break
        except ValueError as exc:
            # Backend factory validation failure (e.g. missing model path)
            log.error("Translation backend '%s' failed to initialize: %s", translate_backend_name, exc)
            print(f"Error: Translation backend '{translate_backend_name}' cannot start:\n  {exc}", file=sys.stderr)
            sys.exit(1)
        except LlamaServerError:
            if layers == 0 or not auto:
                raise
            layers = 16 if layers is None else layers // 2
            log.warning("Translation startup failed; retrying with %d GPU layers", layers, exc_info=True)
    try:
        if not auto:
            budget.refresh()
            return translator
        translator_layers = getattr(translator, "gpu_layers", None)
        translator_total = getattr(translator, "layer_count", None)
        if translator_layers is None or translator_total is None:
            return translator
        model_path = getattr(translator, "model", None)
        if model_path is None:
            return translator
        per_layer_gb = os.path.getsize(model_path) / (translator_total + 2) / 1e9
        for _ in range(3):
            budget.refresh()
            if budget.free is None or budget.free >= headroom or translator.gpu_layers == 0:
                break
            trim = math.ceil((headroom - budget.free) / per_layer_gb) + 1
            reload_fn = getattr(translator, "reload", None)
            if callable(reload_fn):
                translator.reload(translator.gpu_layers - trim,
                                  f"GPU free {budget.free:.2f} GB below {headroom:.2f} GB headroom")
        return translator
    except BaseException:
        translator.close()
        raise


if __name__ == "__main__":
    main()
