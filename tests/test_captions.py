import re

from roteiro2video.captions import Word, write_ass, write_srt

WORDS = [
    Word(text="a", start=0.0, end=0.2),
    Word(text="floresta", start=0.2, end=0.8),
    Word(text="e", start=0.8, end=0.9),
    Word(text="imensa", start=0.9, end=1.5),
    Word(text="e", start=5.0, end=5.1),
    Word(text="diversa", start=5.1, end=5.8),
]


def test_write_srt_format(tmp_path):
    out = write_srt(WORDS, tmp_path / "out.srt", group_seconds=4.0)
    content = out.read_text(encoding="utf-8")
    assert "1\n" in content
    assert re.search(r"\d{2}:\d{2}:\d{2},\d{3} --> \d{2}:\d{2}:\d{2},\d{3}", content)
    assert "floresta" in content
    assert "diversa" in content


def test_write_srt_groups_split_on_gap(tmp_path):
    out = write_srt(WORDS, tmp_path / "out.srt", group_seconds=4.0)
    content = out.read_text(encoding="utf-8")
    # ha um salto de 1.5 -> 5.0s; isso deve gerar pelo menos 2 blocos de legenda.
    assert content.count(" --> ") >= 2


def test_write_ass_word_highlight(tmp_path):
    out = write_ass(WORDS, tmp_path / "out.ass", style="word_highlight", width=1280, height=720)
    content = out.read_text(encoding="utf-8")
    assert "[Script Info]" in content
    assert "[V4+ Styles]" in content
    assert "[Events]" in content
    assert "Dialogue:" in content
    assert "\\k" in content


def test_write_ass_classic_has_no_karaoke_tags(tmp_path):
    out = write_ass(WORDS, tmp_path / "out.ass", style="classic", width=1280, height=720)
    content = out.read_text(encoding="utf-8")
    assert "Dialogue:" in content
    assert "\\k" not in content
