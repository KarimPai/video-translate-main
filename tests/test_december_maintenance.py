"""CPU-only tests for the December maintenance."""
import asyncio
import hashlib
import zipfile

import httpx
import pytest
from install_windows_runtimes import extract_verified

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
    assert resolve_local_plamo_model_path("plamo") == str(paths[1])
    assert resolve_local_plamo_model_path("plamo8b") == str(paths[2])



def test_haas15_is_the_only_new_backend():
    registry = get_default_registry()
    backends = registry.list_backends()
    assert set(backends["asr"]) == {"haas", "haas15", "haas-dialogue", "qwen3-asr",
                                    "ruby-asr", "whisper", "lfm3-direct"}
    assert set(backends["translate"]) == {"gemma4", "plamo", "plamo8b", "hymt", "hymt3"}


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
