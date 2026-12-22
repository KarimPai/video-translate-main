"""Haas 1.5 profile isolation and HTTP contract; no downloaded weights needed."""
from pathlib import Path
from unittest.mock import patch

import pytest

from auto_translate.config import (
    HAAS15_MODEL_NAME,
    HAAS15_RUNTIME_PATH,
    AsrConfig,
    Config,
    get_backend_config,
    load_config,
    resolve_model_identity,
)
from auto_translate.registry import get_default_registry
from auto_translate.speech_server import SpeechCppServer


def test_haas15_profile_is_separate(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[asr.haas]\nmodel_path = "old.gguf"\nspeech_server_path = "old.exe"\nthreads = 3\n'
        '[asr.haas15]\nhaas_transcript_mode = "intended"\nhaas_chunk_size_ms = 80\n'
        'haas_right_context_ms = 240\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    new = get_backend_config(cfg, "asr", "haas15")
    old = get_backend_config(cfg, "asr", "haas")
    assert new["model_path"] == HAAS15_MODEL_NAME
    assert new["speech_server_path"] == HAAS15_RUNTIME_PATH
    assert new["threads"] == 3
    assert new["haas_transcript_mode"] == "intended"
    assert new["haas_chunk_size_ms"] == 80
    assert old["model_path"] == "old.gguf"
    assert old["speech_server_path"] == "old.exe"
    assert old["haas_transcript_mode"] == ""
    assert old["haas_chunk_size_ms"] == 0
    assert resolve_model_identity(Config(), "asr", "haas15")["model_path"] == HAAS15_MODEL_NAME


def test_haas15_registry_uses_new_model_and_not_legacy():
    registry = get_default_registry()
    assert "haas15" in registry.list_backends("asr")["asr"]
    with patch("auto_translate.asr.haas.HaasASR") as backend:
        registry.create_asr("haas15", {})
        cfg = backend.call_args.args[0]
        assert cfg.model_path == HAAS15_MODEL_NAME
        assert cfg.speech_server_path == HAAS15_RUNTIME_PATH
        assert cfg.haas_transcript_mode == "verbatim"
    with pytest.raises(ValueError, match="original"):
        registry.create_asr("haas15", {"model_path": "haas-ja-v1.0"})


@pytest.mark.parametrize("field,value", [
    ("haas_transcript_mode", "rewrite"),
    ("haas_chunk_size_ms", True),
    ("haas_chunk_size_ms", 120),
    ("haas_right_context_ms", -80),
    ("haas_right_context_ms", 200),
    ("haas_right_context_ms", 1120),
])
def test_haas15_option_validation(field, value):
    with pytest.raises(ValueError):
        AsrConfig(**{field: value})


def test_haas15_http_contract(tmp_path):
    server = SpeechCppServer(HAAS15_MODEL_NAME, Path("speech.exe"))
    try:
        assert server._audio_form(b"wav") == {"file": ("audio.wav", b"wav", "audio/wav")}
        server.transcript_mode = "intended"
        server.chunk_size_ms = 160
        server.right_context_ms = 640
        server.focus_voice_path = tmp_path / "reference.gguf"
        server.keywords = ("名前=ナマエ",)
        fields = dict(server._audio_form(b"wav"))
        assert fields["transcript_mode"] == (None, "intended")
        assert fields["chunk_size_ms"] == (None, "160")
        assert fields["right_context_ms"] == (None, "640")
        assert fields["voice"] == (None, "focus")
        assert fields["keywords[]"] == (None, "名前=ナマエ")
        assert "keywords[]" not in dict(server._audio_form(b"wav", use_keywords=False))
        server.chunk_size_ms = 0
        assert "right_context_ms" not in dict(server._audio_form(b"wav"))
    finally:
        server.close()
