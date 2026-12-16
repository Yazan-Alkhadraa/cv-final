"""T3b (Student E). Stub: every word reported as not found. Keep the class name."""
from ..contracts import MatchStatus, WordMatch


class StraightLineSearcher:
    def search(self, matrix, words):
        return [WordMatch(w, MatchStatus.NOT_FOUND) for w in words]
