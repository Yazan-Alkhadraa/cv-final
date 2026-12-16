import numpy as np
import pytest
from ar_wordsearch.contracts import CELL
from ar_wordsearch.grid.detector import ContourGridDetector
from ar_wordsearch.grid.geometry import align_corners, cell_map, order_corners
from ar_wordsearch.video.preprocess import BasicPreprocessor
from tools.make_synthetic import sample

detector = ContourGridDetector(BasicPreprocessor())


def test_order_is_independent_of_input_order():
    square = np.float32([[0, 0], [10, 0], [10, 10], [0, 10]])
    assert np.allclose(order_corners(square[[2, 0, 3, 1]]), square)


@pytest.mark.parametrize("angle", [0, 45, 90, 137, 180, 270])
def test_detects_size_and_corners_at_any_rotation(angle):
    frame, truth = sample(3, rows=12, cols=12, angle=angle)
    found = detector.detect(frame)
    assert found is not None
    assert (found.rows, found.cols) == (12, 12)
    assert found.warped.shape == (12 * CELL, 12 * CELL)
    gt = np.float32(truth["corners"])
    assert np.linalg.norm(align_corners(found.corners, gt) - gt, axis=1).max() < 5


def test_hint_keeps_corner_identity_and_row_column_order():
    frame, truth = sample(5, rows=9, cols=14, angle=100)
    gt = np.float32(truth["corners"])
    found = detector.detect(frame, hint_corners=gt)
    assert (found.rows, found.cols) == (9, 14)
    assert np.linalg.norm(found.corners - gt, axis=1).max() < 5


def test_cell_map_neighbours():
    frame, _ = sample(3, rows=10, cols=10, angle=0)
    cells = cell_map(detector.detect(frame))
    assert len(cells) == 100
    assert len(cells[(0, 0)]["neighbours"]) == 3
    assert len(cells[(5, 4)]["neighbours"]) == 8


def test_blank_frame_has_no_grid():
    noise = np.random.default_rng(0).normal(150, 8, (720, 1280, 3))
    assert detector.detect(np.clip(noise, 0, 255).astype(np.uint8)) is None
