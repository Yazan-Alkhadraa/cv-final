"""Confidence-weighted temporal consensus over repeated OCR samples."""
from collections import defaultdict, deque

from ..contracts import CellReading


class TemporalVoting:
    def __init__(self, window_size=5, min_frames=5, min_confidence=0.6):
        if not 1 <= min_frames <= window_size:
            raise ValueError("Invalid frame settings")
        if not 0.5 < min_confidence <= 1:
            raise ValueError("Invalid confidence")
        self.window_size = int(window_size)
        self.min_frames = int(min_frames)
        self.min_confidence = float(min_confidence)
        self.frames = deque(maxlen=self.window_size)
        self.shape = None

    def reset(self):
        self.frames.clear()
        self.shape = None

    def add_frame(self, matrix, stable=True, blurry=False):
        if not stable or blurry or not matrix or not matrix[0]:
            return False
        rows, cols = len(matrix), len(matrix[0])
        if any(len(row) != cols for row in matrix):
            return False
        shape = (rows, cols)
        if self.shape != shape:
            self.reset()
            self.shape = shape
        self.frames.append([list(row) for row in matrix])
        return True

    def get_frame_count(self):
        return len(self.frames)

    def is_ready(self):
        return len(self.frames) >= self.min_frames

    def get_result(self):
        """Aggregate both the top prediction and alternatives from each OCR frame.

        Keeping alternatives is important for word search: a slightly weaker
        per-frame candidate can become useful when the same letter is supported
        repeatedly across time (for example H vs M in one cell).
        """
        if not self.is_ready():
            return None
        rows, cols = self.shape
        result = []
        frame_count = len(self.frames)
        for row in range(rows):
            result_row = []
            for col in range(cols):
                score_sums = defaultdict(float)
                top_votes = defaultdict(int)
                for matrix in self.frames:
                    cell = matrix[row][col]
                    top = str(cell.letter).strip().upper()
                    if len(top) == 1 and "A" <= top <= "Z":
                        top_votes[top] += 1

                    candidates = cell.candidates or ((top, cell.confidence),)
                    seen = set()
                    for candidate in candidates:
                        if not candidate or len(candidate) < 2:
                            continue
                        letter = str(candidate[0]).strip().upper()
                        if len(letter) != 1 or not ("A" <= letter <= "Z") or letter in seen:
                            continue
                        seen.add(letter)
                        confidence = max(0.0, min(1.0, float(candidate[1])))
                        score_sums[letter] += confidence

                ranked = sorted(
                    score_sums,
                    # Prefer the strongest accumulated confidence across the
                    # whole window. A few isolated top-1 guesses should not
                    # defeat a letter repeatedly supported as a close
                    # alternative in the other frames.
                    key=lambda letter: (score_sums[letter], top_votes[letter]),
                    reverse=True,
                )
                candidates = [
                    (letter, score_sums[letter] / frame_count)
                    for letter in sorted(
                        score_sums,
                        key=lambda item: (score_sums[item], top_votes[item]),
                        reverse=True,
                    )[:3]
                ]
                if ranked:
                    letter = ranked[0]
                    confidence = score_sums[letter] / frame_count
                    if confidence < self.min_confidence:
                        letter = ""
                else:
                    letter, confidence = "", 0.0
                result_row.append(CellReading(letter, confidence, tuple(candidates)))
            result.append(result_row)
        return result

    def is_reliable(self):
        result = self.get_result()
        return result is not None and all(
            cell.letter != "" and cell.confidence >= self.min_confidence
            for row in result for cell in row
        )

    def has_changed(self, previous_matrix):
        if not self.is_reliable():
            return False
        if previous_matrix is None:
            return True
        current = [[cell.letter for cell in row] for row in self.get_result()]
        previous = [[cell.letter for cell in row] for row in previous_matrix]
        return current != previous
