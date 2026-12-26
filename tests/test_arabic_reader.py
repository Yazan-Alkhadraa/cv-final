from pathlib import Path

from src.reading.arabic_reader import ArabicTemplateLetterReader, render_letter
from src.search.arabic_engine import ArabicStraightLineSearcher


def test_whole_glyph_templates_disambiguate_dot_sensitive_letters():
    reader = ArabicTemplateLetterReader()
    font = next((path for path in reader.fonts if Path(path).name.lower() == "arial.ttf"),
                reader.fonts[0])

    for letter in "تثشغقك":
        image = render_letter(letter, font, font_ratio=0.55)
        reading = reader.classify_cell(image)
        assert reading.letter == letter
        assert reading.confidence >= 0.6


def test_arabic_search_finds_word_with_dot_sensitive_letters():
    reader = ArabicTemplateLetterReader()
    font = reader.fonts[0]
    word = "تثشغقك"
    matrix = [[reader.classify_cell(render_letter(ch, font, font_ratio=0.55))
               for ch in word]]

    result, = ArabicStraightLineSearcher().search(matrix, [word])

    assert result.word == word
    assert result.status.name == "FOUND"
