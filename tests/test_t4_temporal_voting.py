
from src.contracts import CellReading
from src.tracking.temporal_voting import TemporalVoting


def make_matrix(center="E"):

    letters = [
        ["A", "B", "C"],
        ["D", center, "F"],
        ["G", "H", "I"]
    ]

    return [
        [
            CellReading(ch, 1.0, ((ch, 1.0),))
            for ch in row
        ]
        for row in letters
    ]


def test_temporal_voting():

    voter = TemporalVoting()

    for letter in ["E", "E", "B", "F", "E"]:

        voter.add_frame(make_matrix(letter))

    result = voter.get_result()

    assert result[1][1].letter == "E"
    assert result[1][1].confidence == 0.6
    assert voter.is_reliable()

    print("TEMPORAL VOTING: OK")

    print("\nFinal matrix:")

    for row in result:

        print(" ".join(cell.letter for cell in row))

    print(
        "\nCenter confidence:",
        result[1][1].confidence
    )

    assert not voter.has_changed(make_matrix("E"))
    print("SAME MATRIX: OK")

    assert voter.has_changed(make_matrix("X"))
    print("CHANGED MATRIX: OK")


def test_frame_rejection():

    voter = TemporalVoting()

    assert not voter.add_frame(
        make_matrix(),
        blurry=True
    )

    print("BLURRY FRAME REJECTED: OK")

    assert not voter.add_frame(
        make_matrix(),
        stable=False
    )

    print("UNSTABLE FRAME REJECTED: OK")

    assert voter.get_frame_count() == 0


def test_low_confidence():

    voter = TemporalVoting()

    for letter in ["A", "B", "C", "D", "E"]:

        voter.add_frame(make_matrix(letter))

    assert not voter.is_reliable()

    assert voter.get_result()[1][1].letter == ""

    print("LOW CONFIDENCE PROTECTION: OK")


if __name__ == "__main__":

    test_temporal_voting()
    test_frame_rejection()
    test_low_confidence()

    print("\nALL TEMPORAL VOTING TESTS PASSED")
