
from collections import defaultdict, deque
from ..contracts import CellReading


class TemporalVoting:

    def __init__(
        self,
        window_size=5,
        min_frames=5,
        min_confidence=0.6
    ):

        if not 1 <= min_frames <= window_size:
            raise ValueError("Invalid frame settings")

        if not 0.5 < min_confidence <= 1:
            raise ValueError("Invalid confidence")

        self.window_size = window_size
        self.min_frames = min_frames
        self.min_confidence = min_confidence

        self.frames = deque(maxlen=window_size)
        self.shape = None

    def reset(self):

        self.frames.clear()
        self.shape = None

    def add_frame(
        self,
        matrix,
        stable=True,
        blurry=False
    ):

        if not stable or blurry:
            return False

        if not matrix or not matrix[0]:
            return False

        rows = len(matrix)
        cols = len(matrix[0])

        if any(len(row) != cols for row in matrix):
            return False

        shape = (rows, cols)

        if self.shape != shape:

            self.reset()
            self.shape = shape

        self.frames.append(
            [list(row) for row in matrix]
        )

        return True

    def get_frame_count(self):

        return len(self.frames)

    def is_ready(self):

        return len(self.frames) >= self.min_frames

    def get_result(self):

        if not self.is_ready():
            return None

        rows, cols = self.shape

        result = []

        for row in range(rows):

            result_row = []

            for col in range(cols):

                scores = defaultdict(float)

                for matrix in self.frames:

                    cell = matrix[row][col]

                    letter = cell.letter.strip().upper()

                    if len(letter) != 1:
                        continue

                    if not "A" <= letter <= "Z":
                        continue

                    confidence = max(
                        0.0,
                        min(1.0, float(cell.confidence))
                    )

                    scores[letter] += confidence

                candidates = sorted(
                    [
                        (letter, score / len(self.frames))
                        for letter, score in scores.items()
                    ],
                    key=lambda item: item[1],
                    reverse=True
                )

                if candidates:

                    letter, confidence = candidates[0]

                    if confidence < self.min_confidence:
                        letter = ""

                else:

                    letter = ""
                    confidence = 0.0

                result_row.append(
                    CellReading(
                        letter=letter,
                        confidence=confidence,
                        candidates=tuple(candidates[:3])
                    )
                )

            result.append(result_row)

        return result

    def is_reliable(self):

        result = self.get_result()

        if result is None:
            return False

        return all(
            cell.letter != ""
            and cell.confidence >= self.min_confidence
            for row in result
            for cell in row
        )

    def has_changed(self, previous_matrix):

        if not self.is_reliable():
            return False

        if previous_matrix is None:
            return True

        result = self.get_result()

        current = [
            [cell.letter for cell in row]
            for row in result
        ]

        previous = [
            [cell.letter for cell in row]
            for row in previous_matrix
        ]

        return current != previous
