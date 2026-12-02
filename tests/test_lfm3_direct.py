import queue
from unittest.mock import Mock

import numpy as np

from auto_translate.asr.lfm3_direct import PROMPT, LFM3Direct
from auto_translate.config import Config, get_backend_config
from auto_translate.pipeline import run_asr, run_translate
from auto_translate.registry import get_default_registry
from auto_translate.types import Utterance


def test_lfm3_profile_and_registration():
    profile = get_backend_config(Config(), "asr", "lfm3-direct")
    assert profile["model_path"].endswith("LFM3-Audio-2B-BF16.gguf")
    assert profile["language"] == "auto"
    assert get_default_registry().get_entry("asr", "lfm3-direct") is not None


def test_lfm3_prompt_and_output():
    backend = LFM3Direct.__new__(LFM3Direct)
    assert backend._system_messages("ignored") == [{"role": "system", "content": PROMPT}]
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
