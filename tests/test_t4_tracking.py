
import cv2
import numpy as np

from src.contracts import Frame, TrackState
from src.fakes import FakeDetector, FakeReader, FakeSearcher
from src.tracking.controller import TrackingController


def make_test_data():

    truth = {
        "rows": 3,
        "cols": 3,

        "corners": [
            [100, 100],
            [400, 100],
            [400, 400],
            [100, 400]
        ],

        "letters": [
            ["C", "A", "T"],
            ["D", "O", "G"],
            ["S", "U", "N"]
        ],

        "placed": {
            "CAT": [[0, 0], [0, 1], [0, 2]],
            "DOG": [[1, 0], [1, 1], [1, 2]],
            "SUN": [[2, 0], [2, 1], [2, 2]]
        }
    }

    image = np.full(
        (480, 640, 3),
        200,
        dtype=np.uint8
    )

    cv2.rectangle(
        image,
        (100, 100),
        (400, 400),
        (255, 255, 255),
        -1
    )

    for i in range(4):

        p = 100 + i * 100

        cv2.line(
            image,
            (p, 100),
            (p, 400),
            (0, 0, 0),
            2
        )

        cv2.line(
            image,
            (100, p),
            (400, p),
            (0, 0, 0),
            2
        )

    for row in range(3):

        for col in range(3):

            letter = truth["letters"][row][col]

            cv2.putText(
                image,
                letter,
                (130 + col * 100, 165 + row * 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 0),
                3
            )

    return truth, image


def test_t4_static_grid():

    truth, image = make_test_data()

    controller = TrackingController(
        FakeDetector(truth),
        FakeReader(truth),
        FakeSearcher(truth),
        ["CAT", "DOG", "SUN"]
    )

    for i in range(30):

        frame = Frame(
            image=image.copy(),
            index=i,
            timestamp=i / 30.0
        )

        scene = controller.step(frame)

        print(
            f"Frame {i + 1}: "
            f"{scene.state.name} | "
            f"Version: {scene.result_version}"
        )

    assert scene.state == TrackState.TRACK

    assert scene.rows == 3
    assert scene.cols == 3

    assert len(scene.matches) == 3

    assert scene.result_version == 1

    print("\nT4 static grid test passed!")


if __name__ == "__main__":

    test_t4_static_grid()

    _, image = make_test_data()

    cv2.imshow("T4 Synthetic Test Data", image)

    cv2.waitKey(0)

    cv2.destroyAllWindows()
