
import json
import cv2
import numpy as np

from src.grid.detector import ContourGridDetector
from src.video.preprocess import BasicPreprocessor


def test_corner_localization_error():
    image_path = "data/examples/live_reference/reference_print.png"
    truth_path = "data/examples/live_reference/ground_truth.json"

    image = cv2.imread(image_path)
    assert image is not None, "Could not load reference image"

    with open(truth_path, "r", encoding="utf-8") as f:
        truth = json.load(f)

    detector = ContourGridDetector(BasicPreprocessor())
    detection = detector.detect(image)

    assert detection is not None, "Grid detection failed"

    detected = np.asarray(detection.corners, dtype=np.float32)
    expected = np.asarray(truth["corners"], dtype=np.float32)

    errors = np.linalg.norm(detected - expected, axis=1)

    mean_error = float(np.mean(errors))
    max_error = float(np.max(errors))

    print("\nMean Corner Localization Error:")
    for i, error in enumerate(errors):
        print(f"Corner {i + 1}: {error:.3f} px")

    print(f"Mean Error: {mean_error:.3f} px")
    print(f"Maximum Error: {max_error:.3f} px")

    assert mean_error < 10.0, "Mean corner localization error is too high"
