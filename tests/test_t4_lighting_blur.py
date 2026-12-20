
import cv2
import numpy as np

from src.contracts import TrackState

from test_t4_robustness import (
    setup_controller,
    feed
)


def test_gradual_darkening():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 30)

    old_searches = controller.search_count

    for alpha in np.linspace(1.0, 0.4, 30):

        dark = np.clip(
            image.astype(np.float32) * alpha,
            0,
            255
        ).astype(np.uint8)

        scene = feed(controller, dark)

        assert scene.state == TrackState.TRACK

    assert controller.search_count == old_searches

    print("\nGRADUAL DARKENING: OK")


def test_gradual_brightness():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 30)

    old_searches = controller.search_count

    for beta in np.linspace(0, 70, 30):

        bright = np.clip(
            image.astype(np.float32) + beta,
            0,
            255
        ).astype(np.uint8)

        scene = feed(controller, bright)

        assert scene.state == TrackState.TRACK

    assert controller.search_count == old_searches

    print("\nGRADUAL BRIGHTNESS: OK")


def test_blur_detection():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 30)

    tracker = controller.tracker

    gray = tracker.gray(image)

    blurred = cv2.GaussianBlur(
        gray,
        (31, 31),
        10
    )

    sharp_score = tracker.calculate_blur(
        gray,
        tracker.corners
    )

    blur_score = tracker.calculate_blur(
        blurred,
        tracker.corners
    )

    assert sharp_score > blur_score

    assert blur_score < 100

    print("\nBLUR DETECTION: OK")

    print("Sharp score:", round(sharp_score, 2))

    print("Blur score:", round(blur_score, 2))


def test_blur_reading_protection():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 30)

    old_reads = controller.read_count
    old_searches = controller.search_count

    blurred = cv2.GaussianBlur(
        image,
        (31, 31),
        10
    )

    for _ in range(20):

        scene = feed(controller, blurred)

    assert controller.read_count == old_reads

    assert controller.search_count == old_searches

    scene = feed(controller, image, 40)

    assert scene.state == TrackState.TRACK

    print("\nBLUR READING PROTECTION: OK")

    print("RECOVERY AFTER BLUR: OK")


if __name__ == "__main__":

    test_gradual_darkening()

    test_gradual_brightness()

    test_blur_detection()

    test_blur_reading_protection()

    print("\nALL LIGHTING AND BLUR TESTS PASSED")
