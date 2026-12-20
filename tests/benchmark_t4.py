
import time
import io
import cv2
import numpy as np

from contextlib import redirect_stdout

from src.contracts import Frame, TrackState
from src.fakes import FakeDetector, FakeReader, FakeSearcher
from src.tracking.controller import TrackingController

from test_t4_tracking import make_test_data


def benchmark():

    truth, image = make_test_data()

    # Resize to the required resolution.
    image = cv2.resize(image, (1280, 720))

    corners = np.float32(truth["corners"])
    corners[:, 0] *= 2.0
    corners[:, 1] *= 1.5

    truth["corners"] = corners.tolist()

    controller = TrackingController(
        FakeDetector(truth),
        FakeReader(truth),
        FakeSearcher(truth),
        ["CAT", "DOG", "SUN"]
    )

    total_frames = 300
    durations = []
    track_frames = 0

    print("Running T4 benchmark...")

    # Hide repeated diagnostic messages.
    with redirect_stdout(io.StringIO()):

        for i in range(total_frames):

            frame = Frame(
                image=image.copy(),
                index=i,
                timestamp=i / 30.0
            )

            start = time.perf_counter()

            scene = controller.step(frame)

            elapsed = time.perf_counter() - start

            durations.append(elapsed)

            if scene.state == TrackState.TRACK:
                track_frames += 1

    stats = controller.get_statistics()

    total_time = sum(durations)

    average_fps = total_frames / total_time

    median_fps = float(
        np.median(1.0 / np.array(durations))
    )

    print("\n===== FINAL T4 BENCHMARK =====")

    print("Resolution: 1280 x 720")
    print("Total frames:", total_frames)
    print("TRACK frames:", track_frames)

    print(
        "Total processing time:",
        round(total_time, 3), "seconds"
    )

    print("Average FPS:", round(average_fps, 2))
    print("Median FPS:", round(median_fps, 2))

    print(
        "Average frame time:",
        round(total_time / total_frames * 1000, 2),
        "ms"
    )

    print("Full detections:", stats["detections"])

    print(
        "Detection ratio:",
        round(stats["detection_ratio"], 2), "%"
    )

    print("Letter reads:", stats["reads"])
    print("Word searches:", stats["searches"])

    print(
        "Paper replacements:",
        stats["paper_replacements"]
    )

    print("Final state:", scene.state.name)

    assert scene.state == TrackState.TRACK
    assert stats["detection_ratio"] <= 20
    assert stats["searches"] == 1

    if median_fps >= 15:
        print("T4 FPS TARGET: OK")
    else:
        print("T4 FPS TARGET: BELOW 15")

    print("\nBENCHMARK COMPLETED")


if __name__ == "__main__":

    benchmark()
