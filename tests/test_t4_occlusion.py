
import cv2
import numpy as np

from src.contracts import CELL
from src.tracking.occlusion import OcclusionDetector


def make_grid():

    image = np.full(
        (4 * CELL, 4 * CELL),
        255,
        dtype=np.uint8
    )

    for i, letter in enumerate("CATSDOGSWORDGAME"):

        row, col = divmod(i, 4)

        cv2.putText(
            image,
            letter,
            (col * CELL + 15, row * CELL + 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            0,
            2
        )

    return image


def test_no_occlusion():

    image = make_grid()

    detector = OcclusionDetector()

    detector.set_reference(image, 4, 4)

    mask = detector.detect(image)

    assert not mask.any()

    print("NO OCCLUSION: OK")


def test_partial_occlusion():

    image = make_grid()

    detector = OcclusionDetector()

    detector.set_reference(image, 4, 4)

    covered = image.copy()

    covered[:2 * CELL, :2 * CELL] = 130

    mask = detector.detect(covered)

    expected = np.zeros((4, 4), dtype=bool)

    expected[:2, :2] = True

    print("\nOcclusion mask:")

    print(mask.astype(int))

    assert np.array_equal(mask, expected)

    print("25% OCCLUSION MASK: OK")

    print("Covered cells:", mask.sum())

    print("Occlusion ratio:", mask.mean() * 100, "%")


def test_lighting():

    image = make_grid()

    detector = OcclusionDetector()

    detector.set_reference(image, 4, 4)

    dark = (
        image.astype(np.float32) * 0.6
    ).astype(np.uint8)

    mask = detector.detect(dark)

    assert not mask.any()

    print("LIGHTING RESISTANCE: OK")


if __name__ == "__main__":

    test_no_occlusion()
    test_partial_occlusion()
    test_lighting()

    print("\nALL OCCLUSION TESTS PASSED")
