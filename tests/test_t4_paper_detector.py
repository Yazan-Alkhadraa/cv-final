
import cv2
import numpy as np

from src.contracts import CELL
from src.tracking.paper_detector import PaperDetector


def make_grid(letters):

    image = np.full(
        (3 * CELL, 3 * CELL),
        255,
        dtype=np.uint8
    )

    for i, letter in enumerate(letters):

        row, col = divmod(i, 3)

        cv2.putText(
            image,
            letter,
            (
                col * CELL + 15,
                row * CELL + 45
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            0,
            2
        )

    return image


def test_same_paper():

    image = make_grid("CATDOGSUN")

    detector = PaperDetector()

    detector.set_reference(image, 3, 3)

    for _ in range(10):

        assert not detector.detect(image)

    print("\nSAME PAPER: OK")


def test_paper_replacement():

    old = make_grid("CATDOGSUN")
    new = make_grid("PENBOXKEY")

    detector = PaperDetector()

    detector.set_reference(old, 3, 3)

    assert not detector.detect(new)
    assert not detector.detect(new)

    assert detector.detect(new)

    print("\nPAPER REPLACEMENT: OK")

    print(
        "Changed cells ratio:",
        round(
            detector.last_change_ratio * 100,
            2
        ),
        "%"
    )


def test_single_letter_change():

    old = make_grid("CATDOGSUN")
    new = make_grid("BATDOGSUN")

    detector = PaperDetector()

    detector.set_reference(old, 3, 3)

    for _ in range(10):

        assert not detector.detect(new)

    print("\nSINGLE LETTER CHANGE: OK")


def test_lighting():

    image = make_grid("CATDOGSUN")

    detector = PaperDetector()

    detector.set_reference(image, 3, 3)

    dark = (
        image.astype(np.float32) * 0.6
    ).astype(np.uint8)

    for _ in range(10):

        assert not detector.detect(dark)

    print("\nLIGHTING RESISTANCE: OK")


def test_occlusion():

    image = make_grid("CATDOGSUN")

    detector = PaperDetector()

    detector.set_reference(image, 3, 3)

    covered = image.copy()

    covered[:CELL, :CELL] = 130

    mask = np.zeros(
        (3, 3),
        dtype=bool
    )

    mask[0, 0] = True

    for _ in range(10):

        assert not detector.detect(
            covered,
            occluded=mask
        )

    print("\nOCCLUSION RESISTANCE: OK")


def test_blur_protection():

    old = make_grid("CATDOGSUN")
    new = make_grid("PENBOXKEY")

    detector = PaperDetector()

    detector.set_reference(old, 3, 3)

    for _ in range(10):

        assert not detector.detect(
            new,
            blurry=True
        )

    print("\nBLUR PROTECTION: OK")


if __name__ == "__main__":

    test_same_paper()
    test_paper_replacement()
    test_single_letter_change()
    test_lighting()
    test_occlusion()
    test_blur_protection()

    print("\nALL PAPER DETECTION TESTS PASSED")
