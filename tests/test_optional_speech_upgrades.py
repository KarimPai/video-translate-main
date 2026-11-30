"""CPU-only checks for optional speech upgrades (no external model downloads)."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from auto_translate.config import AsrConfig
from auto_translate.speech_server import SpeechCppServer
from auto_translate.vad.onnx_model import SileroOnnxModel


def test_onnx_context_state_and_reset(tmp_path, monkeypatch):
    feeds = []

    class Session:
        def __init__(self, path, sess_options, providers):
            assert providers == ["CPUExecutionProvider"]
            assert sess_options.intra_op_num_threads == 1
            assert sess_options.inter_op_num_threads == 1

        def get_inputs(self):
            return [SimpleNamespace(name=n) for n in ("input", "state", "sr")]

        def get_outputs(self):
            return [SimpleNamespace(name=n) for n in ("output", "stateN")]

        def run(self, names, inputs):
            assert names == ["output", "stateN"]
            feeds.append({k: v.copy() for k, v in inputs.items()})
            return np.array([[0.75]], dtype=np.float32), inputs["state"] + 1

    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(
        SessionOptions=SimpleNamespace, InferenceSession=Session,
    ))
    path = tmp_path / "silero_vad.onnx"
    path.touch()
    vad = SileroOnnxModel(str(path))
    samples = np.arange(512, dtype=np.float32) / 512
    assert vad.process(samples) == 0.75
    assert vad.process(np.zeros(512, dtype=np.float32)) == 0.75
    np.testing.assert_array_equal(feeds[0]["input"][0, :64], np.zeros(64))
    np.testing.assert_array_equal(feeds[1]["input"][0, :64], samples[-64:])
    np.testing.assert_array_equal(feeds[1]["state"], np.ones((2, 1, 128)))
    assert feeds[0]["sr"].item() == 16000
    vad.reset()
    vad.process(samples)
    np.testing.assert_array_equal(feeds[2]["state"], np.zeros((2, 1, 128)))
    np.testing.assert_array_equal(feeds[2]["input"][0, :64], np.zeros(64))
    with pytest.raises(ValueError):
        vad.process(np.zeros(511, dtype=np.float32))


def test_onnx_missing_path(tmp_path):
    with pytest.raises(FileNotFoundError):
        SileroOnnxModel(str(tmp_path / "missing.onnx"))


def test_haas_multipart_opt_in():
    server = object.__new__(SpeechCppServer)
    server.keywords = ()
    server.noise_reduction = ""
    audio = ("audio.wav", b"wav", "audio/wav")
    assert server._audio_form(b"wav") == {"file": audio}
    server.keywords = ("みこち=ミコチ", "ラプ様=ラプサマ")
    server.noise_reduction = "near_field"
    assert server._audio_form(b"wav") == [
        ("file", audio),
        ("keywords[]", (None, "みこち=ミコチ")),
        ("keywords[]", (None, "ラプ様=ラプサマ")),
        ("noise_reduction", (None, "near_field")),
    ]
    assert server._audio_form(b"wav", use_keywords=False) == [
        ("file", audio), ("noise_reduction", (None, "near_field")),
    ]


@pytest.mark.parametrize("settings", [
    {"haas_keywords": [""]},
    {"haas_keywords": ["a\nb"]},
    {"haas_keywords": "not a list"},
    {"haas_noise_reduction": "invalid"},
])
def test_invalid_haas_options(settings):
    with pytest.raises(ValueError):
        AsrConfig(**settings)


def test_speech_response_schema_distinguishes_empty_from_invalid():
    from auto_translate.speech_server import SpeechServerError

    assert SpeechCppServer._response_text({"text": ""}) == ""
    assert SpeechCppServer._response_text({"text": None}) == ""
    assert SpeechCppServer._response_text({"text": "  こんにちは  "}) == "こんにちは"
    for payload in ({}, {"error": "bad"}, {"text": 42}, []):
        with pytest.raises(SpeechServerError):
            SpeechCppServer._response_text(payload)
