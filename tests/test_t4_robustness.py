
import cv2
import numpy as np

from src.contracts import Frame, TrackState
from src.fakes import FakeDetector, FakeReader, FakeSearcher
from src.tracking.controller import TrackingController
from test_t4_tracking import make_test_data


def setup_controller():

    truth, image = make_test_data()

    controller = TrackingController(
        FakeDetector(truth),
        FakeReader(truth),
        FakeSearcher(truth),
        ["CAT", "DOG", "SUN"]
    )

    return controller, truth, image


def feed(controller, image, count=1):

    for _ in range(count):

        index = controller.frame_count

        scene = controller.step(
            Frame(
                image=image.copy(),
                index=index,
                timestamp=index / 30.0
            )
        )

    return scene


def test_detection_ratio():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 100)

    stats = controller.get_statistics()

    assert scene.state == TrackState.TRACK
    assert stats["detection_ratio"] <= 20
    assert stats["searches"] == 1

    print("\nDETECTION RATIO: OK")
    print("Frames:", stats["frames"])
    print("Full detections:", stats["detections"])
    print("Detection ratio:", stats["detection_ratio"], "%")
    print("Word searches:", stats["searches"])


def test_movement():

    controller, truth, image = setup_controller()

    feed(controller, image, 30)

    for i in range(1, 11):

        M = np.float32([
            [1, 0, i * 3],
            [0, 1, i * 2]
        ])

        moved = cv2.warpAffine(
            image, M, (640, 480),
            borderValue=(200, 200, 200)
        )

        scene = feed(controller, moved)

        assert scene.state == TrackState.TRACK

    print("\nMOVEMENT: OK")


def test_scale():

    controller, truth, image = setup_controller()

    feed(controller, image, 30)

    for scale in np.linspace(1.0, 0.65, 20):

        M = cv2.getRotationMatrix2D(
            (250, 250), 0, scale
        )

        scaled = cv2.warpAffine(
            image, M, (640, 480),
            borderValue=(200, 200, 200)
        )

        scene = feed(controller, scaled)

        assert scene.state == TrackState.TRACK

    print("\nSCALE CHANGE: OK")


def test_perspective():

    controller, truth, image = setup_controller()

    feed(controller, image, 30)

    source = np.float32(truth["corners"])

    for amount in np.linspace(0, 40, 20):

        target = source.copy()

        target[0] += [amount, amount]
        target[1] += [-amount, amount]

        H = cv2.getPerspectiveTransform(
            source, target
        )

        tilted = cv2.warpPerspective(
            image, H, (640, 480),
            borderValue=(200, 200, 200)
        )

        scene = feed(controller, tilted)

        assert scene.state == TrackState.TRACK

    print("\nPERSPECTIVE CHANGE: OK")


def test_lighting():

    controller, truth, image = setup_controller()

    feed(controller, image, 30)

    for alpha in np.linspace(1.0, 0.55, 20):

        dark = np.clip(
            image.astype(np.float32) * alpha,
            0, 255
        ).astype(np.uint8)

        scene = feed(controller, dark)

        assert scene.state == TrackState.TRACK

    print("\nLIGHTING CHANGE: OK")


def test_occlusion():

    controller, truth, image = setup_controller()

    feed(controller, image, 30)

    covered = image.copy()

    # Cover 25% of the grid area.

    cv2.rectangle(
        covered,
        (100, 100),
        (249, 249),
        (130, 130, 130),
        -1
    )

    scene = feed(controller, covered, 10)

    assert scene.state == TrackState.TRACK

    print("\n25% OCCLUSION TRACKING: OK")


def test_loss_and_recovery():

    controller, truth, image = setup_controller()

    feed(controller, image, 30)

    empty = np.full_like(image, 200)

    scene = feed(controller, empty)

    assert scene.state == TrackState.LOST
    assert not scene.matches

    print("\nPAPER LOSS: OK")

    scene = feed(controller, empty)

    assert scene.state == TrackState.SEARCH

    print("RETURN TO SEARCH: OK")

    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK

    print("PAPER RECOVERY: OK")


def test_matrix_change():

    controller, truth, image = setup_controller()

    feed(controller, image, 30)

    old_version = controller.version

    truth["letters"][0] = ["B", "A", "T"]

    truth["placed"].pop("CAT")

    changed = image.copy()

    cv2.rectangle(
        changed,
        (110, 110),
        (190, 190),
        (255, 255, 255),
        -1
    )

    cv2.putText(
        changed,
        "B",
        (130, 165),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.5,
        (0, 0, 0),
        3
    )

    scene = feed(controller, changed, 60)

    assert scene.state == TrackState.TRACK
    assert controller.search_count == 2
    assert controller.version > old_version

    print("\nMATRIX CHANGE: OK")
    print("Word searches:", controller.search_count)
    print("Result version:", controller.version)


if __name__ == "__main__":

    test_detection_ratio()
    test_movement()
    test_scale()
    test_perspective()
    test_lighting()
    test_occlusion()
    test_loss_and_recovery()
    test_matrix_change()

    print("\nALL ROBUSTNESS TESTS PASSED")
