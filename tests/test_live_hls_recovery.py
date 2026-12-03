"""Live HLS buffering and recovery regressions (no network or model required)."""
import queue
import threading
from concurrent.futures import CancelledError
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from auto_translate import ingest as ingest_module
from auto_translate.ingest import Ingest, _is_hls_url
from auto_translate.output.mpv import MpvOutput, _LivePlaybackHealth, _live_buffer_ready


@pytest.mark.parametrize(("url", "expected"), [
    ("https://manifest.googlevideo.com/api/manifest/hls_playlist/id/foo", True),
    ("https://example.test/live/index.m3u8?token=x", True),
    ("https://example.test/videoplayback?mime=video%2Fmp4", False),
])
def test_hls_retry_detection(url, expected):
    assert _is_hls_url(url) is expected


def test_video_writer_retries_and_preserves_timestamps(tmp_path):
    writer = Ingest.__new__(Ingest)
    writer.source = SimpleNamespace(live=True, start_s=0)
    writer.video_out = str(tmp_path / "index.m3u8")
    writer._resolve_video_inputs = lambda: [
        "https://example.test/video.m3u8", "https://example.test/audio.m3u8"
    ]
    writer._video_encoder = "libx264"
    cmd = writer._video_command()
    assert cmd.count("-seg_max_retry") == 2
    assert cmd[cmd.index("-seg_max_retry") + 1] == "4"
    assert cmd[cmd.index("-hls_list_size") + 1] == "90"
    assert "temp_file" in cmd[cmd.index("-hls_flags") + 1]
    assert not any("setpts=" in arg for arg in cmd)


@pytest.mark.parametrize(("buffer_s", "ready"), [
    (None, False), (False, False), (float("nan"), False),
    (0, False), (19.9, False), (20, True), (23, True),
])
def test_startup_requires_actual_media(buffer_s, ready):
    assert _live_buffer_ready(buffer_s, 20) is ready


def test_rebuffer_progress_does_not_trigger_stall():
    health = _LivePlaybackHealth()
    for second in range(70):
        assert health.sample(10.0, False, second, second / 4, True) is None
    assert health.sample(10.0, False, 115, 69 / 4, True) == "stalled"


def test_recovery_uses_last_verified_position():
    mpv = MpvOutput.__new__(MpvOutput)
    mpv.ingest = Mock()
    mpv.ingest.source = SimpleNamespace(live=True, start_s=750.02)
    mpv.ingest.generation = 3
    mpv.ingest.video_out = "index.m3u8"
    mpv._now = None
    mpv._last_good_live_source_s = 802.02
    mpv._video_retries = 0
    mpv._lock = threading.Lock()
    mpv._lines = []
    mpv._player_command = Mock(return_value=True)
    mpv.reset_buffer = Mock()
    assert mpv._recover_video_stream()
    mpv.ingest.request_restart.assert_called_once_with(802.02)
    assert mpv._direct_video_loaded is False


def test_shutdown_cancelled_before_pcm_loop(monkeypatch):
    writer = Ingest.__new__(Ingest)
    writer._proc_lock = threading.Condition()
    writer._generation = 0
    writer._stopped = False
    writer.source = SimpleNamespace(live=True)
    writer.video_out = "index.m3u8"
    writer._read_session = Mock(side_effect=CancelledError("stopping"))
    monkeypatch.setattr(ingest_module, "stopping", threading.Event())
    ingest_module.stopping.set()
    out = queue.Queue()
    writer.run(out)
    assert out.get_nowait() is None
