"""CPU-only regression coverage for the conservative Qwen reliability policy."""
import threading
import time
from unittest.mock import Mock

import numpy as np
import pytest

from auto_translate.asr.qwen3_asr import (
    Qwen3ASR,
    Qwen3ASRTruncationError,
    recover_truncated_prefix,
)
from auto_translate.config import AsrConfig, VadConfig, vad_for_qwen_game_audio
from auto_translate.stream_context import StreamContext, scoped_haas_keywords


def backend(**kwargs):
    model = Qwen3ASR.__new__(Qwen3ASR)
    model.cfg = AsrConfig(**kwargs)
    model._reliable_decode = model.cfg.qwen_reliable_decode
    model._recovery_used = False
    model._generation = 0
    model._closed = False
    model._state_lock = threading.Lock()
    model._inference_lock = threading.Lock()
    model.last_raw_transcript = ""
    model.last_detected_language = "none"
    model.last_rejection = "empty"
    return model


@pytest.mark.parametrize("tail", ["", "あい"])
def test_partial_final_loop_can_keep_independent_dialogue(tail):
    raw = "language Japanese<asr_text>病院に行こう。" + "あいう" * 12 + tail
    assert recover_truncated_prefix(raw, 5.0) == ("ja", "病院に行こう。")


def test_keeps_complete_sentence_not_cut_off_word():
    assert recover_truncated_prefix(
        "language Japanese<asr_text>病院に行こう。次はあ", 4.0
    ) == ("ja", "病院に行こう。")


@pytest.mark.parametrize("raw", [
    "language Japanese",
    "language Japanese<asr_text>あいう" + "あいう" * 12,
    "language Japanese<asr_text>途中までの",
    "language Japanese<asr_text>はいはいはいはいはいはいはいはい",
    "language None<asr_text>",
    "bad metadata<asr_text>病院に行こう。",
])
def test_rejects_unverified_or_incomplete_prefix(raw):
    assert recover_truncated_prefix(raw, 4.0) == ("und", "")


def test_token_budget_scales_with_audio_and_respects_bounds():
    model = backend()
    assert model._token_budget(np.zeros(16000)) == 96
    assert model._token_budget(np.zeros(8 * 16000)) == 192
    assert model._token_budget(np.zeros(20 * 16000)) == 256


def test_sampler_controls_are_unset_by_default():
    cfg = AsrConfig()
    assert cfg.qwen_repeat_penalty is None
    assert cfg.qwen_dry_multiplier is None
    with pytest.raises(ValueError):
        AsrConfig(qwen_recovery_attempts=2)
    with pytest.raises(ValueError):
        AsrConfig(qwen_token_min=300, qwen_token_max=256)


def test_truncation_retries_only_once_without_context():
    model = backend()
    model._decode = Mock(side_effect=[
        Qwen3ASRTruncationError("first"), Qwen3ASRTruncationError("second"),
    ])
    model._recover_truncated_utterance = Mock()
    deadline = time.monotonic() + 10
    audio = np.zeros(8 * 16000)
    with pytest.raises(Qwen3ASRTruncationError):
        model._decode_with_recovery(audio, False, deadline, 0)
    assert model._decode.call_count == 2
    assert model._decode.call_args.kwargs["no_context"] is True
    assert model._decode.call_args.kwargs["deadline"] == deadline
    model._recover_truncated_utterance.assert_not_called()
    assert model._recovery_used


def test_disabled_recovery_does_not_retry():
    model = backend(qwen_recovery_attempts=0)
    model._decode = Mock(side_effect=Qwen3ASRTruncationError("first"))
    with pytest.raises(Qwen3ASRTruncationError):
        model._decode_with_recovery(np.zeros(16000), False, time.monotonic() + 10, 0)
    assert model._decode.call_count == 1


@pytest.mark.parametrize("confidence,probe,amplitude", [(0.64, False, .1), (.9, True, .1), (.9, False, 0)])
def test_short_retry_ignores_weak_vad_probe_or_silence(confidence, probe, amplitude):
    model = backend()
    model._decode = Mock()
    result = model.recover_dialogue(np.full(16000, amplitude, dtype=np.float32), "",
                                   probe=probe, vad_confidence=confidence,
                                   deadline=time.monotonic() + 10)
    assert result == ""
    model._decode.assert_not_called()


def test_short_retry_preserves_metadata_and_consumes_allowance_on_failure():
    model = backend()
    def fail(*args, **kwargs):
        model.last_detected_language = "ja"
        model.last_raw_transcript = "ああああああああ"
        return model.last_raw_transcript
    model._decode = Mock(side_effect=fail)
    audio = np.full(16000, .1, dtype=np.float32)
    deadline = time.monotonic() + 10
    assert model.recover_dialogue(audio, "", probe=False, vad_confidence=.85, deadline=deadline) == ""
    assert (model.last_raw_transcript, model.last_detected_language, model.last_rejection) == ("", "none", "empty")
    assert model.recover_dialogue(audio, "", probe=False, vad_confidence=.85, deadline=deadline) == ""
    assert model._decode.call_count == 1


def test_short_retry_accepts_valid_audio_candidate():
    model = backend()
    def decode(*args, **kwargs):
        model.last_detected_language = "ja"
        model.last_raw_transcript = "やばい"
        return "やばい"
    model._decode = Mock(side_effect=decode)
    assert model.recover_dialogue(np.full(16000, .1, dtype=np.float32), "",
                                 probe=False, vad_confidence=.85,
                                 deadline=time.monotonic() + 10) == "やばい"
    assert model.last_rejection is None
    assert len(model._decode.call_args.args[0]) == 19200


def test_vod_cap_does_not_override_explicit_or_live_settings():
    cfg = VadConfig()
    assert vad_for_qwen_game_audio(cfg, live=False, explicit_keys=set()).max_utterance_s == 12.0
    assert vad_for_qwen_game_audio(cfg, live=False, explicit_keys={"max_utterance_s"}) == cfg
    assert vad_for_qwen_game_audio(cfg, live=True, explicit_keys=set()) == cfg


def test_stream_keywords_use_only_supplied_readings_and_are_bounded():
    context = StreamContext(host="さくらみこ", cast=("白上フブキ",))
    pairs = ["さくらみこ=さくらみこ", "白上フブキ=しらかみふぶき", "星街すいせい=ほしまちすいせい"]
    assert scoped_haas_keywords(context, pairs, limit=1) == [pairs[0]]
    assert scoped_haas_keywords(context, pairs) == pairs[:2]
    with pytest.raises(ValueError):
        AsrConfig(haas_context_keywords=["さくらみこ"])


@pytest.mark.parametrize("confidence,expected", [(.84, ""), (.85, "やばい")])
def test_subsecond_reply_uses_stronger_vad_requirement(confidence, expected):
    model = backend()
    def decode(*args, **kwargs):
        model.last_detected_language = "ja"
        model.last_raw_transcript = "やばい"
        return "やばい"
    model._decode = Mock(side_effect=decode)
    assert model.recover_dialogue(np.full(8000, .1, dtype=np.float32), "",
                                 probe=False, vad_confidence=confidence,
                                 deadline=time.monotonic() + 10) == expected
    assert model._decode.call_count == int(bool(expected))
