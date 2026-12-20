
import cv2
import numpy as np

from src.tracking.optical_tracker import OpticalTracker


def make_image():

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

    for i, letter in enumerate("CATDOGSUN"):

        row, col = divmod(i, 3)

        cv2.putText(
            image,
            letter,
            (130 + col * 100, 165 + row * 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.5,
            (0, 0, 0),
            3
        )

    corners = np.float32([
        [100, 100],
        [400, 100],
        [400, 400],
        [100, 400]
    ])

    return image, corners


def test_static():

    image, corners = make_image()

    tracker = OpticalTracker()

    assert tracker.initialize(image, corners)

    print("INITIALIZATION: OK")

    for _ in range(20):

        assert tracker.update(image)

    assert tracker.is_stable()

    assert not tracker.is_blurry()

    print("STATIC TRACKING: OK")
    print("STABILITY: OK")
    print("SHARP IMAGE: OK")

    print("Points:", len(tracker.points))
    print("Error:", tracker.error)


def test_translation():

    image, corners = make_image()

    tracker = OpticalTracker()

    assert tracker.initialize(image, corners)

    for i in range(1, 11):

        dx = i * 3
        dy = i * 2

        M = np.float32([
            [1, 0, dx],
            [0, 1, dy]
        ])

        moved = cv2.warpAffine(
            image,
            M,
            (640, 480),
            borderValue=(200, 200, 200)
        )

        assert tracker.update(moved)

    expected = corners + np.float32([30, 20])

    error = np.mean(
        np.linalg.norm(
            tracker.corners - expected,
            axis=1
        )
    )

    print("Translation error:", error)

    assert error < 5.0

    print("MOTION TRACKING: OK")


def test_rotation():

    image, corners = make_image()

    tracker = OpticalTracker()

    assert tracker.initialize(image, corners)

    for angle in range(1, 16):

        M = cv2.getRotationMatrix2D(
            (250, 250),
            angle,
            1.0
        )

        rotated = cv2.warpAffine(
            image,
            M,
            (640, 480),
            borderValue=(200, 200, 200)
        )

        assert tracker.update(rotated)

    expected = cv2.transform(
        corners.reshape(-1, 1, 2),
        M
    ).reshape(4, 2)

    error = np.mean(
        np.linalg.norm(
            tracker.corners - expected,
            axis=1
        )
    )

    print("Rotation error:", error)

    assert error < 5.0

    print("ROTATION TRACKING: OK")


def test_lost():

    image, corners = make_image()

    tracker = OpticalTracker()

    assert tracker.initialize(image, corners)

    empty = np.full_like(image, 200)

    assert not tracker.update(empty)

    print("PAPER LOSS: OK")


if __name__ == "__main__":

    test_static()
    test_translation()
    test_rotation()
    test_lost()

    print("\nALL OPTICAL TRACKER TESTS PASSED")
