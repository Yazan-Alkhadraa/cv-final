"""T3b (Arabic): straight-line search in 8 directions.

الكلمة مخزنة بترتيبها المنطقي (أول حرف أولاً)، والقراءة من اليمين إلى اليسار
هي ببساطة الاتجاه (0, -1) ضمن DIRECTIONS، فلا نعكس أي شيء.
"""
import re
from pathlib import Path

from ..contracts import MatchStatus, WordMatch, DIRECTIONS

_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")   # حركات وتطويل
_UNIFY = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
                        "ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه"})


def normalize_word(word):
    word = _DIACRITICS.sub("", word).translate(_UNIFY)
    return "".join(ch for ch in word if "\u0621" <= ch <= "\u064A" and ch != "ء")


def load_words(path):
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return [w for w in (normalize_word(line) for line in lines) if w]


def load_display_words(path):
    """{الكلمة بعد التوحيد: كما كُتبت في الملف} لعرضها على الشاشة."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    return {normalize_word(x): x.strip() for x in lines if normalize_word(x)}


class ArabicStraightLineSearcher:
    MIN_SURE_CONFIDENCE = 0.55     # أقل من هذا: المطابقة DOUBT وليست FOUND

    def _lines(self, matrix, length):
        rows, cols = len(matrix), len(matrix[0])
        for row in range(rows):
            for col in range(cols):
                for drow, dcol in DIRECTIONS:
                    end_row = row + (length - 1) * drow
                    end_col = col + (length - 1) * dcol
                    if 0 <= end_row < rows and 0 <= end_col < cols:
                        yield tuple((row + i * drow, col + i * dcol) for i in range(length))

    def _find_word(self, matrix, word):
        matches = []
        for cells in self._lines(matrix, len(word)):
            readings = [matrix[r][c] for r, c in cells]
            if all(x.letter == letter for x, letter in zip(readings, word)):
                sure = all(x.confidence >= self.MIN_SURE_CONFIDENCE for x in readings)
                status = MatchStatus.FOUND if sure else MatchStatus.DOUBT
                matches.append(WordMatch(word, status, cells))
        return matches

    def _find_word_tolerant(self, matrix, word):
        # الكلمات العربية قصيرة، فلا نسمح بخطأين إلا للكلمات الطويلة
        max_errors = 0 if len(word) < 3 else 1 if len(word) < 5 else 2
        matches = []
        for cells in self._lines(matrix, len(word)):
            errors = 0
            for (r, c), letter in zip(cells, word):
                cell = matrix[r][c]
                if cell.letter == letter:
                    continue
                if letter not in [candidate[0] for candidate in cell.candidates]:
                    break
                errors += 1
                if errors > max_errors:
                    break
            else:
                if errors:
                    matches.append(WordMatch(word, MatchStatus.DOUBT, cells))
        return matches

    def search(self, matrix, words):
        results = []
        for word in words:
            matches = self._find_word(matrix, word) or self._find_word_tolerant(matrix, word)
            results.extend(matches or [WordMatch(word, MatchStatus.NOT_FOUND)])
        return results
