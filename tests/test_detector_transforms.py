
import json
import cv2
import numpy as np

from src.grid.detector import ContourGridDetector
from src.video.preprocess import BasicPreprocessor


def transform_image(image, corners, destination_points):
    height, width = image.shape[:2]

    source_points = np.float32([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]
    ])

    matrix = cv2.getPerspectiveTransform(
        source_points,
        np.float32(destination_points)
    )

    transformed = cv2.warpPerspective(
        image,
        matrix,
        (width, height)
    )

    new_corners = cv2.perspectiveTransform(
        np.float32(corners).reshape(-1, 1, 2),
        matrix
    ).reshape(-1, 2)

    return transformed, new_corners


def test_detector_with_transformed_images():
    image_path = "data/examples/live_reference/reference_print.png"
    truth_path = "data/examples/live_reference/ground_truth.json"

    image = cv2.imread(image_path)
    assert image is not None, "Could not load reference image"

    with open(truth_path, "r", encoding="utf-8") as file:
        truth = json.load(file)

    expected_corners = np.float32(truth["corners"])

    height, width = image.shape[:2]

    transformations = {
        "slight_rotation": [
            [20, 10],
            [width - 20, 0],
            [width - 1, height - 10],
            [0, height - 1]
        ],
        "perspective": [
            [35, 20],
            [width - 30, 45],
            [width - 5, height - 25],
            [25, height - 5]
        ],
        "scale": [
            [30, 30],
            [width - 30, 30],
            [width - 30, height - 30],
            [30, height - 30]
        ]
    }

    detector = ContourGridDetector(BasicPreprocessor())

    for name, destination_points in transformations.items():
        transformed, transformed_truth = transform_image(
            image,
            expected_corners,
            destination_points
        )

        detection = detector.detect(transformed)

        assert detection is not None, (
            f"Grid detection failed for {name}"
        )

        detected_corners = np.float32(detection.corners)

        errors = np.linalg.norm(
            detected_corners - transformed_truth,
            axis=1
        )

        mean_error = np.mean(errors)

        print(f"\nTransformation: {name}")
        print(f"Mean corner error: {mean_error:.3f} px")
        print(f"Maximum corner error: {np.max(errors):.3f} px")

        assert mean_error < 15.0, (
            f"Corner error too high for {name}: {mean_error:.3f} px"
        )
