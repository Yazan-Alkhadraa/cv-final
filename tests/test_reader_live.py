"""Regression coverage for grayscale polarity and real-camera word reading."""
import cv2
import numpy as np

from src.grid.detector import ContourGridDetector
from src.reading.reader import TemplateLetterReader
from src.search.engine import StraightLineSearcher
from src.video.preprocess import BasicPreprocessor
from src.tracking.controller import TrackingController


def _camera_test_frame():
    cap = cv2.VideoCapture("outputs/preprocessing_real/camera_test.mp4")
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 150)
        ok, frame = cap.read()
    finally:
        cap.release()
    assert ok and frame is not None, "bundled camera regression video is missing or unreadable"
    return frame


def test_prepare_grid_preserves_dim_dark_ink_polarity():
    reader = TemplateLetterReader()
    gray = np.full((64, 64), 126, dtype=np.uint8)
    gray[20:44, 28:36] = 25
    prepared = reader._prepare_grid(gray, 1, 1)
    assert np.array_equal(prepared, gray)
    assert prepared[30, 30] < prepared[5, 5]


def test_real_camera_frame_recognizes_all_words_printed_on_the_sheet():
    frame = _camera_test_frame()
    detection = ContourGridDetector(BasicPreprocessor()).detect(frame)
    assert detection is not None
    assert (detection.rows, detection.cols) == (10, 10)

    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION"]
    reader = TemplateLetterReader()
    _title, _rotated, _matrix, matches = reader._read_rotations(
        detection.warped, detection.rows, detection.cols,
        StraightLineSearcher(), words,
    )
    found = [match.word for match in matches if match.status.name == "FOUND"]
    assert found == words


def test_live_controller_recognizes_real_sheet_after_90_and_180_degree_rotations():
    frame = _camera_test_frame()
    detector = ContourGridDetector(BasicPreprocessor())
    detection = detector.detect(frame)
    assert detection is not None

    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION"]
    reader = TemplateLetterReader()
    searcher = StraightLineSearcher()
    controller = TrackingController(detector, reader, searcher, words)

    try:
        for rotation_k in (0, 1, 2, 3):
            rotated = np.ascontiguousarray(np.rot90(detection.warped, rotation_k))
            rows = detection.rows if rotation_k % 2 == 0 else detection.cols
            cols = detection.cols if rotation_k % 2 == 0 else detection.rows

            matrix, _selected_rotation = controller._read_best_orientation(
                rotated, rows, cols
            )
            assert len(matrix) == detection.rows
            assert all(len(row) == detection.cols for row in matrix)

            matches = searcher.search(matrix, words)
            found = sorted({
                match.word for match in matches if match.status.name == "FOUND"
            })
            assert found == sorted(words), f"failed for {rotation_k * 90} degree input rotation"
    finally:
        controller.close()
