import random
import string
import time
import statistics

from src.contracts import CellReading, MatchStatus
from src.search.freepath import FreePathSearcher


def make_matrix(lines):

    return [
        [CellReading(c, 1.0, ()) for c in row]
        for row in lines
    ]


def found(matrix, word):

    return [
        m.cells
        for m in FreePathSearcher().search(matrix, [word])
        if m.status == MatchStatus.FOUND
    ]


def test_bent_path():

    matrix = make_matrix(["CXT", "XAX", "XXX"])

    assert ((0, 0), (1, 1), (0, 2)) in found(
        matrix, "CAT"
    )

    print("BENT PATH: OK")


def test_multiple_paths():

    matrix = make_matrix(["AB", "BA"])

    paths = found(matrix, "ABA")

    assert len(paths) == 4
    assert len(set(paths)) == 4

    print("MULTIPLE PATHS: OK")


def test_no_cell_reuse():

    matrix = make_matrix(["ABXA"])

    assert not found(matrix, "ABA")

    print("NO CELL REUSE: OK")


def test_eight_directions():

    matrix = make_matrix(["BBB", "BAB", "BBB"])

    assert len(found(matrix, "AB")) == 8

    print("EIGHT DIRECTIONS: OK")


def test_missing_word():

    matrix = make_matrix(["ABC", "DEF", "GHI"])

    result = FreePathSearcher().search(matrix, ["DOG"])

    assert result[0].status == MatchStatus.NOT_FOUND

    print("MISSING WORD: OK")


def test_shared_prefix():

    matrix = make_matrix(["CXTS", "XAXX"])

    assert found(matrix, "CAT")
    assert found(matrix, "CATS")

    results = FreePathSearcher().search(
        matrix, ["CAT", "CATS"]
    )

    assert {
        m.word for m in results
        if m.status == MatchStatus.FOUND
    } == {"CAT", "CATS"}

    print("TRIE SHARED PREFIX: OK")


def test_benchmark():

    rng = random.Random(42)

    words = [
        "CAMERA", "FILTER", "PIXEL",
        "CORNER", "BLUR", "EDGE",
        "MATCH", "KERNEL", "TRACK", "FRAME"
    ]

    grid = [
        rng.choices(string.ascii_uppercase, k=16)
        for _ in range(16)
    ]

    expected = {}

    for i, word in enumerate(words):

        if i == 0:

            path = [
                (0 if j < 3 else 1, j)
                for j in range(len(word))
            ]

        else:

            path = [
                (i + 1, j)
                for j in range(len(word))
            ]

        for (r, c), letter in zip(path, word):

            grid[r][c] = letter

        expected[word] = tuple(path)

    matrix = make_matrix(grid)
    searcher = FreePathSearcher()
    durations = []

    for _ in range(20):

        start = time.perf_counter()

        results = searcher.search(matrix, words)

        durations.append(
            (time.perf_counter() - start) * 1000
        )

    for word, path in expected.items():

        assert any(
            m.word == word
            and m.status == MatchStatus.FOUND
            and m.cells == path
            for m in results
        )

    for m in results:

        if m.status != MatchStatus.FOUND:
            continue

        assert len(m.cells) == len(set(m.cells))

        assert "".join(
            grid[r][c] for r, c in m.cells
        ) == m.word

        for a, b in zip(m.cells, m.cells[1:]):

            assert max(
                abs(a[0] - b[0]),
                abs(a[1] - b[1])
            ) == 1

    median = statistics.median(durations)

    print("\n===== B2 BENCHMARK =====")
    print("Grid: 16 x 16")
    print("Words:", len(words))
    print("Iterations:", len(durations))
    print("Planted words found: 10/10")
    print("Average time:", round(statistics.mean(durations), 3), "ms")
    print("Median time:", round(median, 3), "ms")
    print("Maximum time:", round(max(durations), 3), "ms")
    print("15 FPS frame budget:", 66.67, "ms")

    if max(durations) <= 66.67:
        print("SEARCH PERFORMANCE TARGET: OK")
    else:
        print("SEARCH PERFORMANCE TARGET: BELOW TARGET")


if __name__ == "__main__":

    test_bent_path()
    test_multiple_paths()
    test_no_cell_reuse()
    test_eight_directions()
    test_missing_word()
    test_shared_prefix()
    test_benchmark()

    print("\nALL B2 TESTS PASSED")
