"""Verify the opt-in private config migration without changing real settings."""
import tomllib

from update_config_haas15 import LLAMA, MODEL, SPEECH, migrate, update_file

from auto_translate.config import get_backend_config, load_config

OLD = """# User settings
[models]
asr_backend = "haas" # original selection
translate_backend = "gemma4"

[asr]
model_path = "haas-ja-v1.0"
server_path = ".runtime/llama-b12912-cuda12/llama-server.exe"
speech_server_path = ""
threads = 7

[translate]
model_path = "models/custom.gguf"
server_path = ".runtime/llama-b12912-cuda12/llama-server.exe"
gpu_layers = 31

[translate.plamo]
server_path = "D:/Custom/server.exe"
"""


def test_migrate_preserves_private_values(tmp_path):
    path = tmp_path / "config.toml"
    raw = OLD.replace("\n", "\r\n").encode()
    path.write_bytes(raw)
    backup = update_file(path)
    assert backup.read_bytes() == raw
    out = path.read_bytes()
    assert b"\r\n" in out
    assert b"# original selection" in out
    data = tomllib.loads(out.decode())
    assert data["models"] == {"asr_backend": "haas15", "translate_backend": "gemma4"}
    assert data["asr"]["model_path"] == "haas-ja-v1.0"
    assert data["asr"]["threads"] == 7
    assert data["translate"]["model_path"] == "models/custom.gguf"
    assert data["translate"]["gpu_layers"] == 31
    assert data["translate"]["plamo"]["server_path"] == "D:/Custom/server.exe"
    cfg = load_config(path)
    profile = get_backend_config(cfg, "asr", "haas15")
    assert profile["model_path"] == MODEL
    assert profile["speech_server_path"] == SPEECH
    assert get_backend_config(cfg, "translate", "gemma4")["server_path"] == LLAMA
    assert update_file(path) is None


def test_existing_profile_preserves_nondefault_mode():
    config = OLD + '\n[asr.haas15]\nhaas_transcript_mode = "intended"\n'
    assert tomllib.loads(migrate(config))["asr"]["haas15"]["haas_transcript_mode"] == "intended"


def test_missing_profile_and_tables():
    data = tomllib.loads(migrate("# Empty file\n"))
    assert data["models"]["asr_backend"] == "haas15"
    assert data["asr"]["haas15"]["model_path"] == MODEL
