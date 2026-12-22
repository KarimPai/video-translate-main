"""CPU-only tests for optional backends and the December maintenance."""
import asyncio
import hashlib
import threading
import zipfile

import httpx
import numpy as np
import pytest
from install_windows_runtimes import extract_verified

from auto_translate.asr.kanaria import KanariaASR, KanariaError
from auto_translate.config import AsrConfig, Config, get_backend_config
from auto_translate.gpu_budget import estimate_translation_layers
from auto_translate.llama_server import DeadlineHttpClient
from auto_translate.registry import get_default_registry, resolve_local_plamo_model_path


def test_http_pool_reuses_client_and_event_loop(monkeypatch):
    clients, loops, closed = [], [], []

    class Client:
        def __init__(self, **kwargs):
            clients.append(self)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            closed.append(self)

        async def request(self, method, url, **kwargs):
            loops.append(asyncio.get_running_loop())
            return httpx.Response(200, json={"ok": True})

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    transport = DeadlineHttpClient()
    try:
        assert transport.get("http://localhost", timeout=1).json()["ok"]
        assert transport.post("http://localhost", timeout=1).status_code == 200
        assert len(clients) == 1
        assert loops[0] is loops[1]
    finally:
        transport.close()
    assert closed == clients
    assert not transport._thread.is_alive()


def test_plamo_sizes_discovered_independently(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    models = tmp_path / "models"
    models.mkdir()
    paths = [models / f"plamo-3-translate-{size}b-Q4_K_M.gguf" for size in ("0.8", "2", "8")]
    for path in paths:
        path.write_bytes(b"GGUF")
    assert resolve_local_plamo_model_path("plamo08b") == str(paths[0])
    assert resolve_local_plamo_model_path("plamo") == str(paths[1])
    assert resolve_local_plamo_model_path("plamo8b") == str(paths[2])
    cfg = get_backend_config(Config(), "translate", "plamo08b")
    assert "gemma" not in cfg.get("model_path", "")
    assert cfg["style"] == ""
    assert cfg["adaptive_output_tokens"] is True


def test_optional_asr_defaults_isolate_model_and_cpu():
    cfg = Config(asr=AsrConfig(model_path="original.gguf", cuda_device=1, haas_keywords=["test"]))
    cpu = get_backend_config(cfg, "asr", "kanaria")
    nemotron = get_backend_config(cfg, "asr", "nemotron-dialogue")
    assert cpu["model_path"] == "models/kanaria/onnx/v1_0"
    assert cpu["cuda_device"] == -1
    assert nemotron["model_path"] == "nemotron-3.5-asr-streaming-0.6b-ja-dialogue"
    assert nemotron["haas_keywords"] == []
    assert {"kanaria", "nemotron-dialogue"} <= set(get_default_registry().list_backends("asr")["asr"])
    with pytest.raises(KanariaError, match="Missing Kanaria"):
        KanariaASR(AsrConfig(model_path="not-a-real-kanaria"))


def test_kanaria_greedy_context_and_silence(monkeypatch):
    import auto_translate.asr.kanaria as module

    class Options:
        terminate = False

    class Encoder:
        def run(self, names, feed, options):
            return np.zeros((1, 3, 512), np.float32), np.array([3])

    contexts = []
    class Decoder:
        def run(self, names, feed, options):
            contexts.append(feed["y"].tolist())
            return [np.zeros((1, 512), np.float32)]

    class Joiner:
        outputs = iter([1, 0, 2])
        def run(self, names, feed, options):
            scores = np.zeros((1, 3))
            scores[0, next(self.outputs)] = 1
            return [scores]

    from types import SimpleNamespace
    backend = KanariaASR.__new__(KanariaASR)
    backend.cfg = AsrConfig()
    backend._ort = SimpleNamespace(RunOptions=Options)
    backend._knf = None
    backend._lock = threading.Lock()
    backend._closed, backend._generation, backend._active = False, 0, None
    backend._tokens = {0: "", 1: "こん", 2: "にちは"}
    backend._encoder, backend._decoder, backend._joiner = Encoder(), Decoder(), Joiner()
    monkeypatch.setattr(module, "_features", lambda *args: np.zeros((100, 80), np.float32))
    assert backend.transcribe(np.zeros(16000, np.float32)) == ""
    assert backend.transcribe(np.full(16000, 0.1, np.float32)) == "こんにちは"
    assert contexts == [[[-1, 0]], [[0, 1]]]
    assert backend._active is None
    backend.close()


def test_vram_estimate_accounts_for_context_and_free_memory():
    args = (7.0, 0.75, 5_000_000_000, 32)
    assert estimate_translation_layers(*args, 4096) >= estimate_translation_layers(*args, 32768)
    assert estimate_translation_layers(0.2, .75, 5_000_000_000, 32, 4096) == 0
    assert estimate_translation_layers(8, .75, 500_000_000, 32, 4096) == 32


def test_runtime_archive_rejects_wrong_hash_and_traversal(tmp_path):
    archive = tmp_path / "test.zip"
    with zipfile.ZipFile(archive, "w") as output:
        output.writestr("../escape.exe", b"x")
    with pytest.raises(ValueError, match="SHA256"):
        extract_verified(archive, "0" * 64, tmp_path / "stage")
    with pytest.raises(ValueError, match="Unsafe"):
        extract_verified(archive, hashlib.sha256(archive.read_bytes()).hexdigest(), tmp_path / "stage")
    assert not (tmp_path / "escape.exe").exists()
