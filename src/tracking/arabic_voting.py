"""نفس TemporalVoting، لكن يقبل الحروف العربية بدل A-Z."""
from collections import defaultdict

from ..contracts import CellReading
from ..reading.arabic_alphabet import LETTERS
from .temporal_voting import TemporalVoting


class ArabicTemporalVoting(TemporalVoting):

    def get_result(self):
        if not self.is_ready():
            return None
        rows, cols = self.shape
        frame_count = len(self.frames)
        result = []
        for row in range(rows):
            result_row = []
            for col in range(cols):
                score_sums = defaultdict(float)
                top_votes = defaultdict(int)
                for matrix in self.frames:
                    cell = matrix[row][col]
                    if cell.letter in LETTERS:
                        top_votes[cell.letter] += 1
                    seen = set()
                    for candidate in cell.candidates or ((cell.letter, cell.confidence),):
                        letter = candidate[0]
                        if letter not in LETTERS or letter in seen:
                            continue
                        seen.add(letter)
                        score_sums[letter] += max(0.0, min(1.0, float(candidate[1])))

                ranked = sorted(score_sums, key=lambda x: (score_sums[x], top_votes[x]),
                                reverse=True)
                candidates = tuple((x, score_sums[x] / frame_count) for x in ranked[:3])
                letter, confidence = candidates[0] if candidates else ("", 0.0)
                if confidence < self.min_confidence:
                    letter = ""
                result_row.append(CellReading(letter, confidence, candidates))
            result.append(result_row)
        return result
