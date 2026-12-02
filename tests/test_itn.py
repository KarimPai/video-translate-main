"""Number normalization must preserve quantities, names and dialogue meaning."""
import pytest

from auto_translate.config import ItnConfig, load_config
from auto_translate.itn import normalize_english_numbers, normalize_japanese_numbers
from auto_translate.subtitle_clean import sanitize_english_output


@pytest.mark.parametrize(("raw", "expected"), [
    ("百六十八。", "168。"),
    ("百6十八", "168"),
    ("二十はやばい。", "20はやばい。"),
    ("二十秒", "20秒"),
    ("二十分", "20分"),
    ("3万五千円", "35000円"),
    ("三万円", "30000円"),
    ("百五十", "150"),
    ("二時間", "2時間"),
    ("二億三千万", "230000000"),
    ("二千二十六年十一月三十日", "2026年11月30日"),
    ("三時二十五分", "3時25分"),
    ("三点五", "3.5"),
    ("三点五万", "35000"),
    ("マイナス五", "-5"),
    ("五パーセント", "5パーセント"),
    ("０１２３", "0123"),
    ("一緒に一応確認する。", "一緒に一応確認する。"),
    ("一条莉々華、百鬼あやめ、百灯キョーコ、輪堂千速", "一条莉々華、百鬼あやめ、百灯キョーコ、輪堂千速"),
    ("十分です。一番好き。", "十分です。一番好き。"),
    ("二三人", "二三人"),
    ("二、三人", "二、三人"),
    ("数十人、何百人、十数人", "数十人、何百人、十数人"),
    ("35P", "35P"),
    ("1,234円", "1,234円"),
    ("三つぎに行かなきゃ。", "三つぎに行かなきゃ。"),
    ("三つの箱を買った。", "3つの箱を買った。"),
    ("-10000負けて", "-10000負けて"),
    ("十七スタンド", "十七スタンド"),
    ("今ちょうど来た168", "今ちょうど来た168"),
    ("十百円", "十百円"),
])
def test_japanese_itn(raw, expected):
    assert normalize_japanese_numbers(raw) == expected
    assert normalize_japanese_numbers(expected) == expected


@pytest.mark.parametrize(("raw", "expected"), [
    ("One hundred and six.", "106."),
    ("one hundred 6", "106"),
    ("Twenty-five thousand yen.", "25000 yen."),
    ("a hundred dollars", "100 dollars"),
    ("3 hundred and 8", "308"),
    ("Two thousand twenty-six.", "2026."),
    ("three hours and twenty minutes", "3 hours and 20 minutes"),
    ("three point five", "3.5"),
    ("one point five million", "1500000"),
    ("1.25 million", "1250000"),
    ("minus five", "-5"),
    ("five percent", "5%"),
    ("5 percent", "5%"),
    ("One more time.", "1 more time."),
    ("Hundreds of people.", "Hundreds of people."),
    ("One Piece and One Punch Man", "One Piece and One Punch Man"),
    ("That's the one.", "That's the one."),
    ("one of them", "one of them"),
    ("two and three", "two and three"),
    ("one two three", "one two three"),
    ("006", "006"),
    ("35P", "35P"),
    ("1,234 yen", "1,234 yen"),
])
def test_english_itn(raw, expected):
    assert normalize_english_numbers(raw) == expected
    assert normalize_english_numbers(expected) == expected


def test_itn_config_defaults_and_opt_out(tmp_path):
    path = tmp_path / "config.toml"
    assert load_config(path).itn == ItnConfig()
    path.write_text("[itn]\nenabled = false\njapanese = true\nenglish = false\n")
    assert load_config(path).itn == ItnConfig(enabled=False, japanese=True, english=False)
    with pytest.raises(ValueError):
        ItnConfig(english=1)


def test_output_validation_precedes_itn():
    assert sanitize_english_output("Twenty-five.", normalize_numbers=True) == "25."
    assert sanitize_english_output("Twenty-five.") == "Twenty-five."
    assert sanitize_english_output("五十", normalize_numbers=True) == ""
    assert sanitize_english_output("Output only the English translation, nothing else. Five",
                                   normalize_numbers=True) == ""
