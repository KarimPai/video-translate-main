"""Regression tests for post-ASR correction without acoustic or GPU dependencies."""
import pytest

from auto_translate.glossary import Glossary
from auto_translate.qwen_name_correction import QwenNameCorrection
from auto_translate.stream_context import StreamContext


@pytest.fixture
def glossary():
    return Glossary({"兎田ぺこら": "Usada Pekora", "大空スバル": "Oozora Subaru"},
                    talents={"兎田ぺこら": {}, "大空スバル": {}})


def apply(correction, text, end_s=1.0, confidence=0.9, probe=False):
    return correction.apply(text, end_s, vad_confidence=confidence, probe=probe)


def test_cast_and_honorific_required(glossary):
    c = QwenNameCorrection(glossary, StreamContext(cast=("兎田ぺこら",)))
    assert apply(c, "ベコラさん、来た？") == "ペコラさん、来た？"
    assert apply(c, "ベコラが来た。", 2) == "ベコラが来た。"
    assert apply(c, "ススバルさん。", 3) == "ススバルさん。"


def test_exact_recent_names_corroborate_outside_cast(glossary):
    c = QwenNameCorrection(glossary, StreamContext())
    assert apply(c, "ペコラさん。") == "ペコラさん。"
    assert apply(c, "ベコラさん。", 2) == "ペコラさん。"
    assert apply(c, "ベコラ。", 3) == "ベコラ。"
    assert apply(c, "兎田ぺこら。", 4) == "兎田ぺこら。"
    assert apply(c, "ベコラ。", 5) == "ペコラ。"


def test_corrections_do_not_self_confirm(glossary):
    c = QwenNameCorrection(glossary, StreamContext(cast=("兎田ぺこら",)))
    for t in (1, 2, 3):
        assert apply(c, "ベコラさん。", t) == "ペコラさん。"
    assert apply(c, "ベコラ。", 4) == "ベコラ。"


@pytest.mark.parametrize("text", ["アベコラさん", "ベコラゲーム", "ラプターさん", "ボタンを押す", "ルナさん", "水星先輩"])
def test_compounds_and_ordinary_words_unchanged(glossary, text):
    c = QwenNameCorrection(glossary, StreamContext(cast=("兎田ぺこら",)))
    assert apply(c, text) == text


def test_probe_and_low_vad_do_not_seed_or_rewrite(glossary):
    c = QwenNameCorrection(glossary, StreamContext(cast=("兎田ぺこら",)))
    assert apply(c, "ベコラさん", confidence=0.4) == "ベコラさん"
    assert apply(c, "ベコラさん", probe=True) == "ベコラさん"
    apply(c, "ペコラさん", 2, probe=True)
    assert apply(c, "ベコラ", 3) == "ベコラ"


def test_reset_and_expiry(glossary):
    c = QwenNameCorrection(glossary, StreamContext())
    apply(c, "ペコラさん", 1)
    c.reset()
    assert apply(c, "ベコラさん", 2) == "ベコラさん"
    apply(c, "ペコラさん", 3)
    assert apply(c, "ベコラさん", 19) == "ベコラさん"
    apply(c, "ペコラさん", 20)
    assert apply(c, "ベコラさん", 1) == "ベコラさん"
