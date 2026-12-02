"""DeNA checkpoint selection must never silently load the original model."""
from unittest.mock import patch

import pytest

from auto_translate.config import (
    HAAS_DIALOGUE_MODEL_PATH,
    Config,
    get_backend_config,
    load_config,
    resolve_model_identity,
)
from auto_translate.registry import get_default_registry


def test_dialogue_default_and_original_model_are_isolated():
    cfg = Config()
    assert HAAS_DIALOGUE_MODEL_PATH == "models/haas/Haas-616M-ja-dialogue-v1.0-Q8_0.gguf"
    assert resolve_model_identity(cfg, "asr", "haas")["model_path"] == "haas-ja-v1.0"
    assert resolve_model_identity(cfg, "asr", "haas-dialogue")["model_path"] == HAAS_DIALOGUE_MODEL_PATH
    cfg.asr_profiles["haas"] = {
        "model_path": "models/haas/original.gguf",
        "speech_server_path": "speech.exe",
        "threads": 3,
    }
    dialogue = get_backend_config(cfg, "asr", "haas-dialogue")
    assert dialogue["model_path"] == HAAS_DIALOGUE_MODEL_PATH
    assert dialogue["speech_server_path"] == "speech.exe"
    assert dialogue["threads"] == 3


def test_dialogue_profile_and_explicit_override(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text(
        '[asr.haas-dialogue]\nmodel_path = "custom.gguf"\nthreads = 2\n',
        encoding="utf-8",
    )
    cfg = load_config(path)
    assert get_backend_config(cfg, "asr", "haas-dialogue")["threads"] == 2
    assert resolve_model_identity(cfg, "asr", "haas-dialogue")["model_path"] == "custom.gguf"
    explicit = {"model_path": "override.gguf"}
    assert get_backend_config(
        cfg, "asr", "haas-dialogue", explicit_overrides=explicit,
        selected_backend="haas-dialogue",
    )["model_path"] == "override.gguf"
    assert get_backend_config(
        cfg, "asr", "haas", explicit_overrides=explicit,
        selected_backend="haas-dialogue",
    )["model_path"] == "haas-ja-v1.0"


@pytest.mark.parametrize("path", ["", "haas-ja-v1.0", "missing.gguf"])
def test_dialogue_rejects_missing_or_builtin_model(tmp_path, monkeypatch, path):
    monkeypatch.chdir(tmp_path)
    registry = get_default_registry()
    with patch("auto_translate.registry._haas_asr_factory") as factory:
        with pytest.raises(ValueError, match="DeNA Haas Dialogue"):
            registry.create_asr("haas-dialogue", {"model_path": path})
        factory.assert_not_called()


def test_dialogue_uses_selected_local_checkpoint(tmp_path):
    model = tmp_path / "dialogue.gguf"
    model.write_bytes(b"GGUF")
    registry = get_default_registry()
    assert "haas-dialogue" in registry.list_backends("asr")["asr"]
    with patch("auto_translate.registry._haas_asr_factory") as factory:
        result = registry.create_asr(
            "haas-dialogue", {"model_path": str(model)}, context="test",
        )
        assert result is factory.return_value
        assert factory.call_args.args[0].model_path == str(model.resolve())
        assert factory.call_args.kwargs == {"context": "test"}
