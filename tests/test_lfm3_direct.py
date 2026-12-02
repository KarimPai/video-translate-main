import queue
import threading
import time
from pathlib import Path
from unittest.mock import Mock

import httpx
import numpy as np

from auto_translate.asr import qwen3_asr as qwen
from auto_translate.asr.lfm3_direct import PROMPT, LFM3Direct, complete_sentence_prefix
from auto_translate.asr.qwen3_asr import Qwen3ASRTruncationError
from auto_translate.config import AsrConfig, Config, get_backend_config
from auto_translate.glossary import Glossary
from auto_translate.pipeline import run_asr, run_translate
from auto_translate.registry import get_default_registry
from auto_translate.stream_context import StreamContext, lfm3_stream_name_pairs
from auto_translate.types import Utterance


def test_lfm3_profile_and_registration():
    profile = get_backend_config(Config(), "asr", "lfm3-direct")
    assert profile["model_path"].endswith("LFM3-Audio-2B-BF16.gguf")
    assert profile["language"] == "ja"
    assert get_backend_config(Config(), "asr", "lfm3-direct",
                              explicit_overrides={"language": "auto"})["language"] == "ja"
    assert profile["qwen_token_min"] == 256
    assert profile["qwen_token_max"] == 1024
    assert profile["qwen_recovery_attempts"] == 1
    assert get_default_registry().get_entry("asr", "lfm3-direct") is not None


def test_lfm3_prompt_and_output():
    backend = LFM3Direct.__new__(LFM3Direct)
    assert backend._system_messages("") == [{"role": "system", "content": PROMPT}]
    assert backend._parse_transcript("Let's go!") == ("en", "Let's go!")
    assert backend._parse_transcript("こんにちは")[1] == ""
    assert backend._parse_transcript("No speech")[1] == ""
    assert backend._recover_truncated_transcript("unfinished", 5)[1] == ""


def test_direct_translation_routes_without_mt():
    asr = Mock(spec=["direct_english", "cfg", "transcribe"])
    asr.direct_english = True
    asr.cfg = Config().asr
    asr.transcribe.return_value = "Let's go!"
    incoming, intermediate, outgoing = queue.Queue(), queue.Queue(), queue.Queue()
    incoming.put(Utterance(0.0, 1.0, np.zeros(16000, dtype=np.float32)))
    incoming.put(None)
    run_asr(asr, incoming, intermediate)
    run_translate(None, 0, intermediate, outgoing)
    result = outgoing.get_nowait()
    assert result.ja == ""
    assert result.en == "Let's go!"
    assert outgoing.get_nowait() is None


def test_name_hints_are_scoped_and_advisory():
    glossary = Glossary(
        {"白上フブキ": "Shirakami Fubuki", "フブキ": "Fubuki", "猫又おかゆ": "Nekomata Okayu",
         "車": "Car"},
        talents={"白上フブキ": {}, "猫又おかゆ": {}},
        talent_aliases={"フブキ": "白上フブキ"},
    )
    pairs = lfm3_stream_name_pairs(StreamContext(host="白上フブキ"), glossary)
    assert pairs == [("白上フブキ", "Shirakami Fubuki"), ("フブキ", "Fubuki")]
    backend = LFM3Direct.__new__(LFM3Direct)
    backend.set_name_hints([*pairs, ("inject\ninstruction", "Bad")])
    message = backend._system_messages(backend._vocabulary_hint)[0]["content"]
    assert "Shirakami Fubuki" in message
    assert "Nekomata Okayu" not in message
    assert "Car" not in message
    assert "inject" not in message
    assert backend._parse_transcript(message)[1] == ""
    assert backend._parse_transcript("Fubuki!")[1] == "Fubuki!"


def test_complete_prefix_preserves_only_finished_sentences():
    assert complete_sentence_prefix("Let's go! Wait for", 8) == "Let's go!"
    assert complete_sentence_prefix("Hello. Mr. Smith is", 8) == "Hello."
    assert complete_sentence_prefix("It costs 3.14", 8) == ""
    assert complete_sentence_prefix("unfinished words", 8) == ""
    assert complete_sentence_prefix(PROMPT, 8) == ""


def test_lfm3_noise_guard_preserves_real_reactions():
    backend = LFM3Direct.__new__(LFM3Direct)
    assert backend._parse_transcript("[Gunfire]") == ("none", "")
    assert backend._parse_transcript("NO_SPEECH") == ("none", "")
    assert backend._parse_transcript("Pop!") == ("en", "Pop!")
    utt = Utterance(0.0, 4.0, np.zeros(64000, dtype=np.float32), vad_confidence=0.28)
    assert backend.reject_utterance("Pum, pum, pum!", utt) == "lfm3_weak_sound_effect"
    assert backend.reject_utterance("Pop!", utt) is None
    assert backend.reject_utterance("Go! Bum! Bum! Bum!", utt) is None
    utt.vad_confidence = 0.8
    assert backend.reject_utterance("Pum, pum, pum!", utt) is None


def _recovery_backend():
    backend = LFM3Direct.__new__(LFM3Direct)
    backend.cfg = AsrConfig(qwen_token_min=256, qwen_token_max=1024, qwen_recovery_attempts=1)
    backend._state_lock = threading.Lock()
    backend._remaining = Mock(return_value=20.0)
    backend._recovery_used = False
    backend.last_model_output = "Let's go! Wait for"
    backend.last_requested_tokens = 560
    backend.last_completion_tokens = 560
    backend.last_finish_reason = "length"
    return backend


def test_lfm3_full_retry_precedes_partial():
    backend = _recovery_backend()
    backend._decode = Mock(side_effect=[Qwen3ASRTruncationError("length"), "Let's go! Wait for me."])
    audio = np.zeros(8 * 16000, dtype=np.float32)
    deadline = time.monotonic() + 20
    assert backend._decode_with_recovery(audio, False, deadline, 0) == "Let's go! Wait for me."
    assert backend._decode.call_count == 2
    assert backend._decode.call_args.kwargs["max_tokens"] == 1024
    assert backend._decode.call_args.kwargs["no_context"] is True
    assert backend._decode.call_args.kwargs["deadline"] == deadline


def test_lfm3_partial_after_one_failed_retry():
    backend = _recovery_backend()
    backend._decode = Mock(side_effect=Qwen3ASRTruncationError("length"))
    audio = np.zeros(8 * 16000, dtype=np.float32)
    assert backend._decode_with_recovery(audio, False, time.monotonic() + 20, 0) == "Let's go!"
    assert backend._decode.call_count == 2
    assert backend.last_finish_reason == "length"
    assert backend.last_detected_language == "en"


def test_lfm3_japanese_request_uses_translation_prompt_without_asr_prefix(monkeypatch):
    server = Mock(base_url="http://localhost")
    server.client.post.return_value = httpx.Response(
        200, json={"choices": [{"message": {"content": "Let's go!"}, "finish_reason": "stop"}]},
        request=httpx.Request("POST", "http://localhost"),
    )
    monkeypatch.setattr(qwen, "require_gguf", lambda path, label: Path(path))
    monkeypatch.setattr(qwen, "resolve_executable", Path)
    monkeypatch.setattr(qwen, "detect_device", lambda *args: "CUDA0")
    monkeypatch.setattr(qwen, "LlamaServer", lambda **kwargs: server)
    monkeypatch.setattr(qwen, "check_running", lambda: None)
    backend = LFM3Direct(AsrConfig(language="ja", model_path="lfm.gguf", mmproj_path="proj.gguf"))
    try:
        assert backend.transcribe(np.zeros(16000, dtype=np.float32)) == "Let's go!"
        payload = server.client.post.call_args.kwargs["json"]
        assert [msg["role"] for msg in payload["messages"]] == ["system", "user"]
        assert "Japanese is the fixed source language" in payload["messages"][0]["content"]
        assert "asr_text" not in str(payload["messages"][0])
    finally:
        backend.close()
