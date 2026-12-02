"""Caption diagnostics must not turn noisy subtitles into ground truth."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from compare_vod_captions import caption_window, compare, parse_json3


def test_caption_coverage_is_union_and_repeated_text_not_doubled():
    payload = {"events": [
        {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "こんにちは"}]},
        {"tStartMs": 2000, "dDurationMs": 2000, "segs": [{"utf8": "こんにちは"}]},
        {"tStartMs": 2000, "dDurationMs": 0, "segs": [{"utf8": "ignore"}]},
        {"tStartMs": 1000, "dDurationMs": 1000},
    ]}
    cues = parse_json3(payload)
    assert caption_window(cues, 1, 5) == ("こんにちは", .75)


def test_vod_offset_and_disagreement_flag():
    rows = [{"start_s": 1, "end_s": 3, "text": "", "window": "HG"}]
    cues = [(101., 103., "病院に行こう")]
    result = compare(rows, cues, offset_s=100, source="automatic")[0]
    assert result["caption_agreement"] == 0.0
    assert result["caption_coverage"] == 1.0
    assert result["review"] is True
    assert result["text"] == ""


def test_missing_captions_do_not_imply_inaccuracy():
    rows = [{"start_s": 1, "end_s": 3, "text": "こんにちは"}]
    result = compare(rows, [], offset_s=0, source="manual")[0]
    assert result["caption_agreement"] is None
    assert result["review"] is False


def test_invalid_timing_rejected():
    with pytest.raises(ValueError):
        compare([{"start_s": 2, "end_s": 1}], [], offset_s=0, source="manual")
