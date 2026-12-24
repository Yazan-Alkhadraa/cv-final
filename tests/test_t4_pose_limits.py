
import cv2
import numpy as np

from src.contracts import TrackState
from test_t4_robustness import setup_controller, feed


def test_rotation():

    controller, truth, image = setup_controller()
    feed(controller, image, 30)

    max_angle = 0

    for angle in range(1, 361):

        M = cv2.getRotationMatrix2D(
            (250, 250), angle, 1.0
        )

        rotated = cv2.warpAffine(
            image, M, (640, 480),
            borderValue=(200, 200, 200)
        )

        scene = feed(controller, rotated)

        if scene.state != TrackState.TRACK:
            break

        max_angle = angle

    print("\nROTATION TEST")
    print("Maximum rotation:", max_angle, "degrees")

    assert max_angle >= 15


def test_distance():

    controller, truth, image = setup_controller()
    feed(controller, image, 30)

    min_cell_size = 100.0

    for scale in np.linspace(1.0, 0.1, 91):

        M = cv2.getRotationMatrix2D(
            (250, 250), 0, float(scale)
        )

        resized = cv2.warpAffine(
            image, M, (640, 480),
            borderValue=(200, 200, 200)
        )

        scene = feed(controller, resized)

        if scene.state != TrackState.TRACK:
            break

        min_cell_size = 100 * scale

    print("\nDISTANCE TEST")
    print(
        "Minimum tracked cell size:",
        round(min_cell_size, 2),
        "pixels"
    )

    assert min_cell_size <= 65


def test_perspective_tilt():

    controller, truth, image = setup_controller()
    feed(controller, image, 30)

    source = np.float32([
        [100, 100],
        [400, 100],
        [400, 400],
        [100, 400]
    ])

    max_deformation = 0

    for offset in range(1, 141):

        target = np.float32([
            [100 + offset, 100 + offset],
            [400 - offset, 100 + offset],
            [400, 400],
            [100, 400]
        ])

        H = cv2.getPerspectiveTransform(
            source, target
        )

        tilted = cv2.warpPerspective(
            image, H, (640, 480),
            borderValue=(200, 200, 200)
        )

        scene = feed(controller, tilted)

        if scene.state != TrackState.TRACK:
            break

        max_deformation = offset

    print("\nPERSPECTIVE TILT TEST")
    print(
        "Maximum perspective deformation:",
        max_deformation,
        "pixels"
    )

    print(
        "Remaining top edge:",
        300 - 2 * max_deformation,
        "pixels"
    )

    assert max_deformation >= 40


if __name__ == "__main__":

    test_rotation()
    test_distance()
    test_perspective_tilt()

    print("\nALL POSE LIMIT TESTS PASSED")
