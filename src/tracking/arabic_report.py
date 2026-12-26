"""تقرير الشبكة والكلمات: يُطبع في الـterminal ويُحفظ في result.txt."""
import numpy as np

from ..contracts import MatchStatus

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except ImportError:
    arabic_reshaper = None

RANK = {MatchStatus.NOT_FOUND: 0, MatchStatus.DOUBT: 1, MatchStatus.FOUND: 2}
LABEL = {MatchStatus.NOT_FOUND: "NOT FOUND", MatchStatus.DOUBT: "DOUBT", MatchStatus.FOUND: "FOUND"}


def for_terminal(word):
    """أغلب terminals ويندوز لا تصل الحروف ولا تعكس الاتجاه."""
    return get_display(arabic_reshaper.reshape(word)) if arabic_reshaper else word


def build_report(matrix, matches, words, rotation_k, show=lambda w: w, grid_prefix=""):
    rows, cols = len(matrix), len(matrix[0])
    # من إحداثيات الـdetector إلى إحداثيات الشبكة بالاتجاه المختار
    index = np.rot90(np.arange(rows * cols).reshape(rows, cols), rotation_k)
    upright = {divmod(int(index[r, c]), cols): (r, c)
               for r in range(index.shape[0]) for c in range(index.shape[1])}
    by_upright = {u: matrix[d[0]][d[1]] for d, u in upright.items()}
    height, width = index.shape

    lines = ["=" * 62,
             f"GRID {height}x{width}   (orientation: {rotation_k * 90} degrees CCW)",
             "     " + " ".join(f"{c + 1:>2}" for c in range(width))]
    for r in range(height):
        letters = "  ".join(by_upright[r, c].letter or "?" for c in range(width))
        lines.append(f"{r + 1:>3} | {grid_prefix} {letters}")

    best = {}
    for match in matches:
        current = best.get(match.word)
        if current is None or RANK[match.status] > RANK[current[0].status]:
            best[match.word] = [match]
        elif match.status == current[0].status:
            current.append(match)

    counts = {s: sum(best.get(w, [None])[0] is not None and best[w][0].status == s for w in words)
              for s in RANK}
    lines += ["", f"WORDS {len(words)}:  FOUND {counts[MatchStatus.FOUND]}  |  "
              f"DOUBT {counts[MatchStatus.DOUBT]}  |  "
              f"NOT FOUND {len(words) - counts[MatchStatus.FOUND] - counts[MatchStatus.DOUBT]}",
              "cells = (row,col), first letter -> last letter", ""]

    for number, word in enumerate(words, 1):
        found = best.get(word)
        status = found[0].status if found else MatchStatus.NOT_FOUND
        lines.append(f"{number:>2}. [{LABEL[status]:^9}]  {show(word)}")
        if status == MatchStatus.NOT_FOUND:
            continue
        for match in found:
            cells = [upright[tuple(cell)] for cell in match.cells]
            lines.append("      cells: " + " ".join(f"({r + 1},{c + 1})" for r, c in cells))
            if status != MatchStatus.DOUBT:
                continue
            for (r, c), expected in zip(cells, word):
                reading = by_upright[r, c]
                options = "   ".join(f"{letter} {score:.2f}" for letter, score in reading.candidates)
                mark = "  <-- differs" if reading.letter != expected else ""
                lines.append(f"        ({r + 1},{c + 1})  expected: {expected}   "
                             f"read: {reading.letter or '?'}   candidates: [ {options} ]{mark}")
    lines.append("=" * 62)
    return "\n".join(lines)
