"""CPU-only regression coverage for Ruby-ASR Subtitle integration."""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import prepare_ruby_asr
import pytest

from auto_translate.asr import qwen3_asr
from auto_translate.asr.ruby_asr import RubyASR
from auto_translate.config import (
    AsrConfig,
    Config,
    VadConfig,
    get_backend_config,
    vad_for_ruby_game_audio,
)
from auto_translate.furigana import Reading, parse_furigana
from auto_translate.glossary import Glossary
from auto_translate.itn import normalize_japanese_numbers
from auto_translate.model_discovery import resolve_selected_model_paths
from auto_translate.qwen_name_correction import QwenNameCorrection
from auto_translate.ruby_models import (
    DECODER,
    FALLBACK,
    MANIFEST,
    PROJECTOR,
    REPO,
    REVISION,
    validate_pair,
)
from auto_translate.stream_context import StreamContext


def _completion(content: str, *, reasoning: str | None = None,
                finish: str = "stop", tokens: int | None = None) -> httpx.Response:
    message = {"content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    body = {"choices": [{"message": message, "finish_reason": finish}]}
    if tokens is not None:
        body["usage"] = {"completion_tokens": tokens}
    return httpx.Response(200, json=body, request=httpx.Request("POST", "http://localhost"))


@pytest.fixture
def ruby(monkeypatch):
    server = Mock(base_url="http://localhost")
    monkeypatch.setattr(qwen3_asr, "require_gguf", lambda path, label: Path(path))
    monkeypatch.setattr(qwen3_asr, "resolve_executable", Path)
    monkeypatch.setattr(qwen3_asr, "detect_device", lambda *args: "CUDA0")
    monkeypatch.setattr(qwen3_asr, "LlamaServer", lambda **kwargs: server)
    monkeypatch.setattr(qwen3_asr.Qwen3ASR, "_warmup", lambda *args: None)
    monkeypatch.setattr(qwen3_asr, "check_running", lambda: None)
    settings = get_backend_config(Config(), "asr", "ruby-asr")
    settings.update(model_path="ruby.gguf", mmproj_path="ruby-mmproj.gguf")
    asr = RubyASR(AsrConfig(**settings))
    server.reset_mock()
    yield asr, server
    asr.close()


def test_furigana_removal_preserves_raw_alignment_and_adjacent_readings():
    source = "七[なな]年間[ねんかん]でロスにも友達[ともだち]できたし、"
    surface, readings = parse_furigana(source)

    assert surface == "七年間でロスにも友達できたし、"
    assert [(item.surface, item.kana) for item in readings] == [
        ("七", "なな"), ("年間", "ねんかん"), ("友達", "ともだち"),
    ]
    assert [(item.start, item.end) for item in readings] == [
        (surface.index("七"), surface.index("七") + 1),
        (surface.index("年間"), surface.index("年間") + 2),
        (surface.index("友達"), surface.index("友達") + 2),
    ]


def test_furigana_parser_keeps_literal_brackets_and_handles_malformed_tails():
    literal = "Alice said [hi], 168 is a number."
    assert parse_furigana(literal) == (literal, ())
    malformed = "友達[とも[だち]。"
    assert parse_furigana(malformed) == (malformed, ())
    assert parse_furigana("友達[ともだち") == ("友達", ())
    assert parse_furigana("友達[ともだち", truncated=True) == ("友達", ())


def test_furigana_keeps_english_and_numeric_surfaces():
    surface, readings = parse_furigana("Alice[アリス] 168[いろは]!")
    assert surface == "Alice 168!"
    assert [item.surface for item in readings] == ["Alice", "168"]
    assert normalize_japanese_numbers("168年間") == "168年間"
    assert normalize_japanese_numbers("十六年間") == "16年間"


def test_ruby_profile_is_independent_and_uses_native_budget():
    profile = get_backend_config(Config(), "asr", "ruby-asr")

    assert profile["model_path"] == f"models/ruby-asr/{DECODER}"
    assert profile["language"] == "auto"
    assert profile["context_size"] == 4096
    assert profile["qwen_context_bias"] is False
    assert profile["qwen_token_min"] == 128
    assert profile["qwen_token_max"] == 1024
    assert profile["qwen_tokens_per_second"] == 80.0
    assert profile["response_timeout_s"] == 30
    assert profile["qwen_recovery_attempts"] == 1


def test_ruby_cli_selection_scopes_model_overrides_to_selected_backend():
    config = Config()
    ruby_profile = get_backend_config(
        config, "asr", "ruby-asr",
        explicit_overrides={"model_path": "models/ruby-asr/custom.gguf"},
        selected_backend="ruby-asr",
    )
    qwen_profile = get_backend_config(
        config, "asr", "qwen3-asr",
        explicit_overrides={"model_path": "models/ruby-asr/custom.gguf"},
        selected_backend="ruby-asr",
    )

    assert ruby_profile["model_path"] == "models/ruby-asr/custom.gguf"
    assert qwen_profile.get("model_path") in (None, "")


def test_ruby_token_profile_respects_explicit_overrides_and_context_capacity():
    profile = get_backend_config(
        Config(asr_profiles={"ruby-asr": {"qwen_token_max": 700,
                                          "qwen_tokens_per_second": 64.0,
                                          "response_timeout_s": 22.0}}),
        "asr", "ruby-asr",
    )
    assert profile["qwen_token_max"] == 700
    assert profile["qwen_tokens_per_second"] == 64.0
    assert profile["response_timeout_s"] == 22

    settings = get_backend_config(Config(), "asr", "ruby-asr")
    settings.update(model_path="ruby.gguf", mmproj_path="ruby-mmproj.gguf", context_size=1024)
    asr = RubyASR.__new__(RubyASR)
    asr.cfg = AsrConfig(**settings)
    asr.last_requested_token_budget = None
    asr.last_effective_token_budget = None
    assert asr._token_budget(np.zeros(20 * 16000, dtype=np.float32)) == 396
    assert asr.last_requested_token_budget == 1024
    assert asr.last_effective_token_budget == 396


def test_ruby_vad_defaults_and_vod_live_overrides_are_independent():
    profile = get_backend_config(Config(), "asr", "ruby-asr")
    defaults = vad_for_ruby_game_audio(
        VadConfig(), live=False, profile=profile, explicit_keys=set(), profile_keys=set(),
    )
    assert (defaults.threshold, defaults.neg_threshold) == (0.28, 0.16)
    assert (defaults.min_speech_ms, defaults.min_silence_ms, defaults.speech_pad_ms) == (120, 350, 300)
    assert (defaults.max_utterance_s, defaults.max_split_extension_s) == (8, 2)
    assert defaults.dynamic_threshold is True
    assert defaults.fallback_s == 0

    profile.update(ruby_vad_live_soft_cap_s=6.0, ruby_vad_live_hard_cap_s=9.0)
    live = vad_for_ruby_game_audio(
        VadConfig(), live=True, profile=profile, explicit_keys=set(),
        profile_keys={"ruby_vad_live_soft_cap_s", "ruby_vad_live_hard_cap_s"},
    )
    assert (live.max_utterance_s, live.max_split_extension_s) == (6, 3)

    explicit = vad_for_ruby_game_audio(
        VadConfig(threshold=0.4, min_silence_ms=450, max_utterance_s=12,
                  max_split_extension_s=1, fallback_s=3),
        live=False, profile=profile,
        explicit_keys={"threshold", "min_silence_ms", "max_utterance_s",
                       "max_split_extension_s", "fallback_s"},
        profile_keys=set(),
    )
    assert (explicit.threshold, explicit.min_silence_ms) == (0.4, 450)
    assert (explicit.max_utterance_s, explicit.max_split_extension_s, explicit.fallback_s) == (12, 1, 3)


def test_ruby_is_registered_separately():
    from auto_translate.registry import get_default_registry

    registry = get_default_registry()
    assert "ruby-asr" in registry.list_backends()["asr"]
    assert "Ruby-ASR 1.7B Subtitle" in registry.get_capabilities("asr", "ruby-asr").description


def _write_pair(directory: Path, model_name: str = DECODER) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    model = directory / model_name
    projector = directory / PROJECTOR
    model.write_bytes(b"GGUFdecoder")
    projector.write_bytes(b"GGUFprojector")
    manifest_path = directory / MANIFEST
    previous = json.loads(manifest_path.read_text(encoding="utf-8"))["files"] if manifest_path.exists() else {}
    files = {
        path.name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for path in (model, projector)
    }
    (directory / MANIFEST).write_text(json.dumps({
        "repo": REPO, "revision": REVISION, "variant": "subtitle", "files": previous | files,
    }), encoding="utf-8")
    return model, projector


def test_ruby_projector_must_be_exact_sibling_and_manifest_verified(tmp_path):
    model, projector = _write_pair(tmp_path)
    validate_pair(model, projector)
    fallback, _ = _write_pair(tmp_path, FALLBACK)
    validate_pair(fallback, projector)

    with pytest.raises(ValueError, match="requires its own decoder"):
        validate_pair(model, tmp_path / "mmproj-Qwen3-ASR-1.7B-BF16.gguf")
    with pytest.raises(ValueError, match="requires its own decoder"):
        validate_pair(tmp_path / "Qwen3-ASR-1.7B-Q8_0.gguf", projector)

    projector.write_bytes(b"modified")
    with pytest.raises(ValueError, match="integrity check failed"):
        validate_pair(model, projector)


def test_ruby_model_discovery_relocates_only_its_matching_pair(tmp_path):
    model, projector = _write_pair(tmp_path / "models" / "ruby-asr")
    result = resolve_selected_model_paths(
        "asr", "ruby-asr", {"model_path": f"models/ruby-asr/{DECODER}"}, root=tmp_path,
    )

    assert result == {"model_path": str(model.resolve()), "mmproj_path": str(projector.resolve())}


def test_preparation_selects_only_subtitle_weights_and_checks_tensor_mapping(tmp_path, monkeypatch):
    source = tmp_path / "subtitle"
    source.mkdir()
    (source / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3ASRForConditionalGeneration"],
        "thinker_config": {"text_config": {"vocab_size": 2}, "audio_token_id": 0},
    }), encoding="utf-8")
    (source / "chat_template.json").write_text(
        json.dumps({"chat_template": "system <|audio_pad|>"}), encoding="utf-8",
    )
    index = {
        "thinker.model.embed_tokens.weight": prepare_ruby_asr.SHARDS[0],
        "thinker.lm_head.weight": prepare_ruby_asr.SHARDS[1],
        "thinker.audio_tower.proj.weight": prepare_ruby_asr.SHARDS[2],
    }
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": index}), encoding="utf-8",
    )
    keys_by_shard = {shard: {key for key, value in index.items() if value == shard}
                     for shard in prepare_ruby_asr.SHARDS}

    class SafeFile:
        def __init__(self, path, framework):
            self.path = path

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def keys(self):
            return keys_by_shard[self.path.name]

    safetensors = ModuleType("safetensors")
    safetensors.safe_open = SafeFile
    monkeypatch.setitem(sys.modules, "safetensors", safetensors)

    for name in prepare_ruby_asr.SHARDS:
        (source / name).write_bytes(b"safe")

    summary = prepare_ruby_asr.inspect_source(source)

    assert summary["decoder_tensors"] == 2
    assert summary["audio_tensors"] == 1
    assert summary["vocab_size"] == 2
    assert all("ctc" not in name.casefold() and "verbatim" not in name.casefold()
               for name in prepare_ruby_asr.INPUTS)


def test_prepare_inspects_decoder_and_projector_metadata(tmp_path, monkeypatch):
    class Field:
        def __init__(self, value):
            self.value = value
            self.data = value if isinstance(value, list) else [value]

        def contents(self, index=None):
            return self.value[index] if index is not None else self.value

    def tensor(name, kind):
        return SimpleNamespace(name=name, data_offset=4, n_bytes=4,
                               tensor_type=SimpleNamespace(name=kind))

    class Reader:
        def __init__(self, path):
            self.fields = {
                "general.architecture": Field("qwen3vl"),
                "general.file_type": Field(7),
                "tokenizer.ggml.tokens": Field(["<|audio_pad|>", "<unk>"]),
                "tokenizer.chat_template": Field("<asr_text>"),
            }
            self.tensors = [tensor(name, "Q8_0") for name in (
                "token_embd.weight", "blk.27.attn_q.weight", "output_norm.weight",
            )]

    gguf = ModuleType("gguf")
    gguf.GGUFReader = Reader
    monkeypatch.setitem(sys.modules, "gguf", gguf)
    model = tmp_path / DECODER
    model.write_bytes(b"GGUF" + b"\0" * 12)
    summary = {"vocab_size": 2, "audio_token": 0, "decoder_tensors": 2}

    record = prepare_ruby_asr.inspect_gguf(model, "Q8_0", summary)

    assert record["architecture"] == "qwen3vl"
    assert record["tensor_count"] == 3

    class ProjectorReader:
        def __init__(self, path):
            self.fields = {
                "general.architecture": Field("clip"),
                "general.file_type": Field(32),
                "clip.audio.projector_type": Field("qwen3a"),
            }
            self.tensors = [tensor("mm.a.mlp.2.weight", "BF16")]

    gguf.GGUFReader = ProjectorReader
    projector = tmp_path / PROJECTOR
    projector.write_bytes(b"GGUF" + b"\0" * 12)
    assert prepare_ruby_asr.inspect_gguf(
        projector, "projector", {"audio_tensors": 1},
    )["architecture"] == "clip"


def test_ruby_requires_auto_language_and_does_not_accept_context_hints():
    with pytest.raises(ValueError, match="language = 'auto'"):
        RubyASR(AsrConfig(language="ja", qwen_context_bias=False))
    with pytest.raises(ValueError, match="context hints"):
        RubyASR(AsrConfig(language="auto", qwen_context_bias=True,
                           model_path="ruby.gguf", mmproj_path="ruby-mmproj.gguf"))


def test_native_ruby_prompt_sends_empty_system_turn_and_audio_only(ruby):
    asr, server = ruby
    server.client.post.return_value = _completion(
        "七[なな]年間でロスにも友達[ともだち]できたし、", reasoning="language Japanese",
        tokens=37,
    )

    result = asr._transcribe_impl(
        np.zeros(16000, dtype=np.float32), deadline=time.monotonic() + 2,
        generation=asr._generation,
    )

    payload = server.client.post.call_args.kwargs["json"]
    assert result == "七年間でロスにも友達できたし、"
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    assert payload["messages"][0] == {"role": "system", "content": ""}
    assert payload["messages"][1]["content"][0]["type"] == "input_audio"
    assert "<asr_text>" in asr.last_raw_transcript
    assert "[なな]" in asr.last_raw_transcript
    assert "[なな]" not in result
    assert asr.last_requested_tokens == 128
    assert asr.last_completion_tokens == 37
    assert asr.last_finish_reason == "stop"


def test_ruby_preserves_english_detection_without_japanese_prefill(ruby):
    asr, server = ruby
    server.client.post.return_value = _completion("Hello, everyone!", reasoning="language English")

    assert asr._transcribe_impl(
        np.zeros(16000, dtype=np.float32), deadline=time.monotonic() + 2,
        generation=asr._generation,
    ) == "Hello, everyone!"
    assert asr.last_detected_language == "en"
    payload = server.client.post.call_args.kwargs["json"]
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]


def test_ruby_short_japanese_reply_survives_english_language_tag(ruby):
    asr, _ = ruby
    assert asr._parse_transcript("language English<asr_text>はい") == ("ja", "はい")
    assert asr._parse_transcript("language English<asr_text>Hello, everyone!") == (
        "en", "Hello, everyone!",
    )


def test_ruby_token_budget_and_absolute_deadline(ruby):
    asr, _ = ruby
    assert asr._token_budget(np.zeros(20 * 16000, dtype=np.float32)) == 1024
    assert asr.last_requested_token_budget == 1024
    assert asr.last_effective_token_budget == 1024
    assert asr._token_budget(np.zeros(10 * 16000, dtype=np.float32)) == 832

    asr.cfg.qwen_token_max = 512
    asr.cfg.qwen_tokens_per_second = 40
    assert asr._token_budget(np.zeros(20 * 16000, dtype=np.float32)) == 512
    with pytest.raises(qwen3_asr._UtteranceDeadline):
        asr._transcribe_impl(
            np.zeros(16000, dtype=np.float32), deadline=time.monotonic() - 1,
            generation=asr._generation,
        )


def test_ruby_short_empty_recovery_is_bounded_and_audio_grounded(ruby):
    asr, _ = ruby
    asr._reliable_decode = True
    asr.cfg.qwen_recover_empty_short = True
    asr.cfg.qwen_recovery_attempts = 1
    asr.last_rejection = "empty"

    def decode(_audio, **kwargs):
        asr.last_detected_language = "ja"
        asr.last_raw_transcript = "language Japanese<asr_text>やばい"
        return "やばい"

    asr._decode = Mock(side_effect=decode)
    audio = np.full(16000, 0.1, dtype=np.float32)
    deadline = time.monotonic() + 10

    assert asr.recover_dialogue(
        audio, "", probe=False, vad_confidence=0.85, deadline=deadline,
    ) == "やばい"
    assert asr.last_rejection is None
    assert asr._decode.call_args.kwargs["no_context"] is True
    assert asr._decode.call_args.kwargs["deadline"] <= deadline
    assert len(asr._decode.call_args.args[0]) == len(audio) + 3200


def test_ruby_token_limit_recovers_only_complete_annotation_free_prefix(ruby):
    asr, server = ruby
    server.client.post.return_value = _completion(
        "language Japanese<asr_text>今日[きょう]は友達[ともだち]と一緒[いっしょ]にゲームをします。未完",
        finish="length",
    )

    transcript = asr._transcribe_impl(
        np.zeros(2 * 16000, dtype=np.float32), deadline=time.monotonic() + 2,
        generation=asr._generation,
    )

    assert transcript == "今日は友達と一緒にゲームをします。"
    assert "[きょう]" in asr.last_raw_transcript
    assert "[ともだち]" in asr.last_raw_transcript
    assert "[いっしょ]" in asr.last_raw_transcript
    assert [item.kana for item in asr.readings_for(transcript)] == ["きょう", "ともだち", "いっしょ"]


def test_ruby_split_recovery_preserves_readings_and_token_metadata(ruby):
    asr, _ = ruby
    responses = iter((qwen3_asr.Qwen3ASRTruncationError("length"), "今日は友達", "の家に行った。"))

    def decode(_audio, **kwargs):
        response = next(responses)
        if isinstance(response, Exception):
            raise response
        raw = ("language Japanese<asr_text>今日[きょう]は友達[ともだち]"
               if response == "今日は友達" else "language Japanese<asr_text>の家[いえ]に行った。")
        asr.last_raw_transcript = raw
        asr.last_model_output = raw
        asr.last_detected_language = "ja"
        asr._diagnostic_surface, asr._diagnostic_readings = parse_furigana(raw.split("<asr_text>", 1)[1])
        asr.last_completion_tokens = 41
        asr.last_finish_reason = "stop"
        return response

    asr._decode = Mock(side_effect=decode)
    audio = np.full(8 * 16000, 0.1, dtype=np.float32)
    result = asr._decode_with_recovery(
        audio, False, time.monotonic() + 10, asr._generation,
    )

    assert result == "今日は友達の家に行った。"
    assert [item.kana for item in asr.readings_for(result)] == ["きょう", "ともだち", "いえ"]
    assert asr.last_completion_tokens == 82
    assert asr.last_finish_reason == "stop,stop"
    assert "[ともだち]" in asr.last_raw_transcript and "[いえ]" in asr.last_raw_transcript
    assert asr._decode.call_count == 3


def test_ruby_recovery_overlap_deduplicates_only_clear_overlap_not_reactions():
    assert RubyASR._overlap_duplicate("今日は会議に行く", "会議に行く予定。", "ja") == 5
    assert RubyASR._overlap_duplicate("いやいや", "いやいや", "ja") == 0
    assert RubyASR._overlap_duplicate("そうですね", "そうですね", "ja") == 0
    assert RubyASR._overlap_duplicate("I said hello", "hello again", "en") == 0


def test_ruby_repeated_output_recovery_is_bounded_and_deadline_limited(ruby):
    asr, _ = ruby
    asr.last_rejection = "repeated_output"
    responses = iter(("今日は会議に行く", "会議に行く予定。"))

    def decode(_audio, **kwargs):
        text = next(responses)
        raw = ("language Japanese<asr_text>今日は会議に行く" if text == "今日は会議に行く"
               else "language Japanese<asr_text>会議に行く予定。")
        asr.last_raw_transcript = raw
        asr.last_model_output = raw
        asr.last_detected_language = "ja"
        asr._diagnostic_surface = text
        asr._diagnostic_readings = ()
        asr.last_completion_tokens = 20
        asr.last_finish_reason = "stop"
        return text

    asr._decode = Mock(side_effect=decode)
    result = asr.recover_dialogue(
        np.full(8 * 16000, 0.1, dtype=np.float32), "", probe=False,
        vad_confidence=0.9, deadline=time.monotonic() + 10,
    )

    assert result == "今日は会議に行く予定。"
    assert asr._decode.call_count == 2
    assert asr._recovery_used is True


def test_ruby_opt_in_quality_salvage_does_not_retry_the_full_window(ruby):
    asr, _ = ruby
    asr.cfg.recover_rejected_speech = True
    responses = iter(("今日は仕事です。", "次の場所へ行く。"))

    def decode(_audio, **kwargs):
        text = next(responses)
        raw = f"language Japanese<asr_text>{text}"
        asr.last_raw_transcript = raw
        asr.last_model_output = raw
        asr.last_detected_language = "ja"
        asr._diagnostic_surface = text
        asr._diagnostic_readings = ()
        asr.last_completion_tokens = 20
        asr.last_finish_reason = "stop"
        return text

    asr._decode = Mock(side_effect=decode)
    audio = np.full(8 * 16000, 0.1, dtype=np.float32)
    recovered = asr._salvage(
        audio, "今日は別の内容です。", time.monotonic() + 10, asr._generation,
    )

    assert recovered == "今日は仕事です。次の場所へ行く。"
    assert asr._decode.call_count == 2
    assert asr._recovery_used is True


def test_ruby_token_recovery_does_not_run_after_deadline(ruby):
    asr, _ = ruby
    asr._decode = Mock(side_effect=qwen3_asr.Qwen3ASRTruncationError("length"))

    with pytest.raises(qwen3_asr._UtteranceDeadline):
        asr._decode_with_recovery(
            np.ones(8 * 16000, dtype=np.float32), False,
            time.monotonic() - 1, asr._generation,
        )
    asr._decode.assert_called_once()


def test_ruby_empty_and_repetitive_transcripts_are_rejected(ruby):
    asr, _ = ruby
    audio = np.zeros(3 * 16000, dtype=np.float32)
    asr._transcribe_with_retries = lambda *args: ""
    assert asr._recognize(audio, False, time.monotonic() + 2, asr._generation) == ""
    assert asr.last_rejection in ("empty", "no_speech")

    asr._transcribe_with_retries = lambda *args: "あ" * 80
    assert asr._recognize(audio, False, time.monotonic() + 2, asr._generation) == ""
    assert asr.last_rejection is not None


def test_ruby_seek_cancellation_clears_reading_and_raw_output_state(ruby):
    asr, _ = ruby
    asr.last_raw_transcript = "language Japanese<asr_text>友達[ともだち]"
    asr.last_model_output = asr.last_raw_transcript
    assert asr.readings_for("友達")

    asr.cancel_pending(asr._generation + 1)

    assert asr.last_raw_transcript == ""
    assert asr.last_model_output == ""
    assert asr.readings_for("友達") == ()


def test_ruby_lifecycle_closes_its_mocked_server(ruby):
    asr, server = ruby

    asr.close()

    server.close.assert_called_once_with()


def test_ruby_readings_are_available_after_nfc_and_whitespace_normalization(ruby):
    asr, _ = ruby
    asr.last_raw_transcript = "language Japanese<asr_text> か\u3099 友達[ともだち]  できた。"

    readings = asr.readings_for("が 友達 できた。")

    assert readings == (Reading(2, 4, "友達", "ともだち"),)


@pytest.mark.parametrize(("surface", "reading", "canonical", "expected"), [
    ("ベコラ", "ぺこら", "兎田ぺこら", "ペコラさん"),
    ("ラプター", "らぷらす", "ラプラス・ダークネス", "ラプラスさん"),
    ("168", "いろは", "風真いろは", "いろはさん"),
    ("ボタン", "ぼたん", "獅白ぼたん", "ぼたんさん"),
])
def test_reading_aware_name_correction_requires_verified_reading_and_cast(
    surface, reading, canonical, expected,
):
    glossary = Glossary({}, talents={canonical: {}})
    correction = QwenNameCorrection(glossary, StreamContext(cast=(canonical,)))
    transcript = surface + "さん"
    annotation = Reading(0, len(surface), surface, reading)

    assert correction.apply(
        transcript, 1, vad_confidence=0.9, readings=(annotation,),
    ) == expected
    unannotated = "ペコラさん" if surface == "ベコラ" else transcript
    assert correction.apply(
        transcript, 2, vad_confidence=0.9,
    ) == unannotated


def test_reading_aware_correction_preserves_unannotated_numbers_and_english():
    glossary = Glossary({}, talents={"風真いろは": {}, "獅白ぼたん": {}})
    correction = QwenNameCorrection(
        glossary, StreamContext(cast=("風真いろは", "獅白ぼたん")),
    )

    assert correction.apply("168年間", 1, vad_confidence=0.9) == "168年間"
    assert correction.apply("ボタンを押す", 2, vad_confidence=0.9) == "ボタンを押す"
    assert correction.apply("Use the button", 3, vad_confidence=0.9) == "Use the button"


def test_reading_aware_correction_accepts_published_laplus_and_iroha_forms():
    glossary = Glossary({}, talents={
        "ラプラス・ダークネス": {}, "風真いろは": {},
    })
    correction = QwenNameCorrection(
        glossary, StreamContext(cast=("ラプラス・ダークネス", "風真いろは")),
    )
    laplus = "ラプターもそんな座るわけないじゃない。"
    laplus_reading = Reading(0, 4, "ラプター", "らぷらす")
    iroha = "あ、今ちょうど来た168。"
    iroha_start = iroha.index("168")
    iroha_reading = Reading(iroha_start, iroha_start + 3, "168", "いろは")

    assert correction.apply(
        laplus, 1, vad_confidence=0.9, readings=(laplus_reading,), backend="ruby-asr",
    ) == "ラプラスもそんな座るわけないじゃない。"
    assert correction.apply(
        iroha, 2, vad_confidence=0.9, readings=(iroha_reading,), backend="ruby-asr",
    ) == "あ、今ちょうど来たいろは。"


def test_reading_aware_correction_does_not_rewrite_prices_or_real_raptors():
    glossary = Glossary({}, talents={"ラプラス・ダークネス": {}, "風真いろは": {}})
    correction = QwenNameCorrection(
        glossary, StreamContext(cast=("ラプラス・ダークネス", "風真いろは")),
    )
    price = "168円の値段です。"
    price_start = price.index("168")
    price_reading = Reading(price_start, price_start + 3, "168", "いろは")
    raptor = "ラプターを見た。"
    raptor_reading = Reading(0, 4, "ラプター", "らぷたー")

    assert correction.apply(
        price, 1, vad_confidence=0.9, readings=(price_reading,),
    ) == price
    assert correction.apply(
        raptor, 2, vad_confidence=0.9, readings=(raptor_reading,),
    ) == raptor


def test_iroha_alias_is_scoped_to_name_correction_and_translation():
    glossary = Glossary.load(Path("glossary.toml"))
    correction = QwenNameCorrection(glossary, StreamContext(cast=("風真いろは",)))
    annotation = Reading(0, 3, "168", "いろは")

    assert correction.apply(
        "168さん", 1, vad_confidence=0.9, readings=(annotation,),
    ) == "いろはさん"
    assert glossary.nicknames["いろは"] == "Iroha"
    assert glossary.talent_aliases["いろは"] == "風真いろは"

def test_ruby_vad_specific_profile_overrides_shared_and_legacy_defaults():
    profile = get_backend_config(Config(), "asr", "ruby-asr")
    profile.update(ruby_vad_soft_cap_s=7.0, ruby_vad_hard_cap_s=9.0,
                   ruby_vad_min_silence_ms=320)
    effective = vad_for_ruby_game_audio(
        VadConfig(threshold=0.24), live=False, profile=profile,
        explicit_keys={"threshold", "max_utterance_s", "max_split_extension_s", "min_silence_ms"},
        profile_keys={"ruby_vad_soft_cap_s", "ruby_vad_hard_cap_s", "ruby_vad_min_silence_ms"},
    )
    assert effective.threshold == 0.24
    assert (effective.max_utterance_s, effective.max_split_extension_s) == (7, 2)
    assert effective.min_silence_ms == 320
    cli = vad_for_ruby_game_audio(
        VadConfig(threshold=0.24), live=False, profile=profile,
        explicit_keys={"max_utterance_s"}, profile_keys={"ruby_vad_soft_cap_s"},
        cli_keys={"max_utterance_s"},
    )
    assert cli.max_utterance_s == 14
    legacy = vad_for_ruby_game_audio(
        VadConfig(threshold=0.24), live=False,
        profile=get_backend_config(Config(), "asr", "ruby-asr"),
        explicit_keys={"threshold", "max_utterance_s", "max_split_extension_s", "min_silence_ms"},
        profile_keys=set(),
    )
    assert (legacy.max_utterance_s, legacy.max_split_extension_s, legacy.min_silence_ms) == (8, 2, 350)


def test_ruby_outside_metadata_cast_and_ambiguous_numbers():
    glossary = Glossary.load(Path("glossary.toml"))
    correct = QwenNameCorrection(glossary, StreamContext(host="白上フブキ"))

    def apply(text, position, readings=()):
        return correct.apply(text, position, vad_confidence=0.9,
                             readings=readings, backend="ruby-asr")

    assert apply("ラプターもそんな座るわけない。ラプター座って。", 1) == (
        "ラプラスもそんな座るわけない。ラプラス座って。"
    )
    assert apply("ラプターを運転する。", 2) == "ラプターを運転する。"
    assert apply("ススバル所長に連絡する。", 3) == "スバル所長に連絡する。"
    assert apply("ボタンちゃんがリツイートしてるよ。", 4) == "ぼたんちゃんがリツイートしてるよ。"
    assert apply("ボタンを押す。", 5) == "ボタンを押す。"
    assert apply("カナダに行く。", 6) == "カナダに行く。"
    assert apply("168円です。", 7) == "168円です。"
    source = "あ、今ちょうど来た168。"
    start = source.index("168")
    assert apply(source, 8, (Reading(start, start + 3, "168", "いろは"),)) == "あ、今ちょうど来たいろは。"
    assert apply("車両番号168。", 9) == "車両番号168。"
    assert apply("今ちょうど来た168。", 10) == "今ちょうど来た168。"


def test_blackjack_translation_terms_are_scene_scoped():
    glossary = Glossary.load(Path("glossary.toml"))
    assert dict(glossary.find("バースト。", context="カジノでカードを引く"))["バースト"] == "bust (exceed 21)"
    assert dict(glossary.find("バースト。"))["バースト"] == "burst damage"
    assert dict(glossary.find("スタンドする。", context="ブラックジャック"))["スタンド"] == "stand (stop drawing cards)"
    assert "スタンド" not in dict(glossary.find("スタンドする。"))
    assert dict(glossary.find("ヒットヒット。", context="ギャンブルでカードを引く"))["ヒット"] == "hit (draw another card)"
    assert dict(glossary.find("バースト。敵を攻撃する。", context="ブラックジャック"))["バースト"] == "burst damage"
