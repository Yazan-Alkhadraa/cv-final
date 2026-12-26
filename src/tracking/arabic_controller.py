"""T4 (Arabic): نفس TrackingController، ونغيّر فقط ما كان يفترض حروف A-Z."""
import numpy as np

from ..contracts import MatchStatus
from ..reading.arabic_alphabet import LETTERS
from .arabic_report import build_report, for_terminal
from .arabic_voting import ArabicTemporalVoting
from .controller import TrackingController


def _valid(cell):
    return str(getattr(cell, "letter", "")) in LETTERS


class ArabicTrackingController(TrackingController):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.voter = ArabicTemporalVoting(
            window_size=self.voter.window_size,
            min_frames=self.voter.min_frames,
            min_confidence=self.voter.min_confidence,
        )

    def _debug_print_result(self, matrix, matches):
        k = self.last_read_rotation
        print("\n" + build_report(matrix, matches, self.words, k, show=for_terminal), flush=True)
        # نسخة مقروءة في الملف؛ U+202D يثبت ترتيب أعمدة الشبكة من اليسار
        with open("result.txt", "w", encoding="utf-8-sig") as file:
            file.write(build_report(matrix, matches, self.words, k, grid_prefix="\u202d"))

    def _read_best_orientation(self, warped, rows, cols):
        best, errors = None, []
        for k in range(4):
            rotated = np.ascontiguousarray(np.rot90(warped, k))
            r, c = (rows, cols) if k % 2 == 0 else (cols, rows)
            try:
                matrix = self.reader.read(rotated, r, c)
                if matrix is None or len(matrix) != r or any(len(row) != c for row in matrix):
                    raise ValueError("OCR returned an invalid grid size")
                found, doubt = self._match_rank(self.searcher.search(matrix, self.words))
                cells = [cell for row in matrix for cell in row]
                valid = [cell for cell in cells if _valid(cell)]
                coverage = len(valid) / max(1, len(cells))
                confidence = float(np.mean([x.confidence for x in valid])) if valid else 0.0
                score = (found, doubt, coverage, confidence)
                if best is None or score > best[0]:
                    best = (score, k, matrix)
            except Exception as exc:
                errors.append(exc)
        if best is None:
            raise errors[-1]
        _score, k, matrix = best
        return np.rot90(np.asarray(matrix, dtype=object), -k).tolist(), k

    @staticmethod
    def _matrix_quality(matrix):
        cells = [cell for row in matrix for cell in row]
        valid = [cell for cell in cells if _valid(cell)]
        if not valid:
            return 0.0
        confidence = float(np.mean([np.clip(x.confidence, 0.0, 1.0) for x in valid]))
        return 0.5 * len(valid) / len(cells) + 0.5 * confidence
