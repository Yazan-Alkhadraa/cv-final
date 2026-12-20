
from unittest.mock import patch

from src.contracts import TrackState

from test_t4_robustness import (
    setup_controller,
    feed
)


def test_low_tracking_points():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK

    old_detections = controller.detection_count

    # Simulate insufficient tracking points.

    controller.tracker.points = (
        controller.tracker.points[:3]
    )

    scene = feed(controller, image)

    assert scene.state == TrackState.LOST
    assert not scene.matches

    scene = feed(controller, image)

    assert scene.state == TrackState.SEARCH

    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK

    assert controller.detection_count > old_detections

    print("\nLOW TRACKING POINTS: OK")


def test_high_reprojection_error():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK

    old_detections = controller.detection_count

    # Simulate excessive reprojection error.

    def failed_tracking(frame):

        controller.tracker.error = 10.0

        return False

    with patch.object(
        controller.tracker,
        "update",
        side_effect=failed_tracking
    ):

        scene = feed(controller, image)

    assert scene.state == TrackState.LOST

    assert not scene.matches

    scene = feed(controller, image)

    assert scene.state == TrackState.SEARCH

    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK

    assert controller.detection_count > old_detections

    print("\nHIGH REPROJECTION ERROR RECOVERY: OK")


def test_static_detection_efficiency():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 100)

    stats = controller.get_statistics()

    assert scene.state == TrackState.TRACK

    assert stats["detection_ratio"] <= 20

    assert stats["searches"] == 1

    print("\nSTATIC DETECTION EFFICIENCY: OK")

    print("Frames:", stats["frames"])

    print("Detections:", stats["detections"])

    print(
        "Detection ratio:",
        round(stats["detection_ratio"], 2),
        "%"
    )

    print("Searches:", stats["searches"])


if __name__ == "__main__":

    test_low_tracking_points()

    test_high_reprojection_error()

    test_static_detection_efficiency()

    print("\nALL REDETECTION TESTS PASSED")
