import cv2
import numpy as np

from src.contracts import CellReading, TrackState
from src.tracking.optical_tracker import OpticalTracker
from src.tracking.occlusion import OcclusionDetector
from src.tracking.paper_detector import PaperDetector
from src.tracking.state_machine import StateMachine
from src.tracking.temporal_voting import TemporalVoting


def test_optical_tracker_initializes_and_tracks_static_textured_quad():
    rng = np.random.default_rng(21)
    image = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    # Add strong internal line structure to resemble a printed grid.
    for x in range(40, 281, 40):
        cv2.line(image, (x, 20), (x, 220), 255, 2)
    for y in range(20, 221, 40):
        cv2.line(image, (40, y), (280, y), 255, 2)
    corners = np.float32([[40, 20], [280, 20], [280, 220], [40, 220]])

    tracker = OpticalTracker()
    assert tracker.initialize(image, corners)
    assert tracker.points is not None and len(tracker.points) >= tracker.min_points

    for _ in range(4):
        assert tracker.update(image)
    assert tracker.corners is not None
    assert tracker.is_stable()
    assert not tracker.is_blurry()


def _textured_grid():
    rng = np.random.default_rng(21)
    image = rng.integers(0, 255, (240, 320), dtype=np.uint8)
    for x in range(40, 281, 40):
        cv2.line(image, (x, 20), (x, 220), 255, 2)
    for y in range(20, 221, 40):
        cv2.line(image, (40, y), (280, y), 255, 2)
    corners = np.float32([[40, 20], [280, 20], [280, 220], [40, 220]])
    return image, corners


def test_optical_tracker_reanchor_removes_corner_drift():
    image, corners = _textured_grid()
    tracker = OpticalTracker()
    assert tracker.initialize(image, corners)

    drift = np.float32([[18, -10], [18, -10], [18, -10], [18, -10]])
    tracked_at_anchor = corners + drift
    tracker.corners = tracked_at_anchor.copy()
    assert tracker.reanchor(tracked_at_anchor, corners, alpha=0.5)

    remaining = np.linalg.norm(tracker.corners - corners, axis=1)
    assert remaining.max() < float(np.linalg.norm(drift[0])) * 0.55


def test_optical_tracker_reanchor_carries_anchor_correction_to_current_frame():
    image, corners = _textured_grid()
    tracker = OpticalTracker()
    assert tracker.initialize(image, corners)

    current_motion = np.float32([30, 0])
    anchor_drift = np.float32([12, 0])
    tracker.corners = corners + current_motion
    assert tracker.reanchor(
        corners,
        corners + anchor_drift,
        alpha=1.0,
    )
    np.testing.assert_allclose(
        tracker.corners,
        corners + current_motion + anchor_drift,
        atol=1e-3,
    )


def test_optical_tracker_reanchor_rejects_inconsistent_detection():
    image, corners = _textured_grid()
    tracker = OpticalTracker()
    assert tracker.initialize(image, corners)
    before = tracker.corners.copy()
    shifted = before + np.float32([200, 0])
    assert not tracker.reanchor(before, shifted, alpha=1.0, max_shift=80.0)
    assert np.array_equal(tracker.corners, before)


def test_state_machine_transitions_in_expected_order():
    sm = StateMachine(stable_frames=2)
    assert sm.state == TrackState.SEARCH
    sm.update(paper_found=True)
    assert sm.state == TrackState.LOCK
    sm.update(tracking_ok=True, stable=True, blurry=False)
    assert sm.state == TrackState.LOCK
    sm.update(tracking_ok=True, stable=True, blurry=False)
    assert sm.state == TrackState.READ
    sm.update(tracking_ok=True, stable=True, blurry=False, reading_done=True)
    assert sm.state == TrackState.TRACK
    sm.update(tracking_ok=True, stable=True, blurry=False, matrix_changed=True)
    assert sm.state == TrackState.LOCK
    sm.update(tracking_ok=False)
    assert sm.state == TrackState.LOST
    sm.update()
    assert sm.state == TrackState.SEARCH


def test_temporal_voting_requires_consistent_high_confidence_samples():
    voter = TemporalVoting(window_size=5, min_frames=5, min_confidence=0.6)
    for letter in ("A", "A", "A", "B", "A"):
        voter.add_frame([[CellReading(letter, 0.9, ((letter, 0.9),))]])
    assert voter.is_reliable()
    assert voter.get_result()[0][0].letter == "A"


def test_temporal_voting_resets_when_grid_shape_changes():
    voter = TemporalVoting(window_size=2, min_frames=2)
    voter.add_frame([[CellReading("A", 0.9, ())]])
    voter.add_frame([
        [CellReading("A", 0.9, ()), CellReading("B", 0.9, ())]
    ])
    assert voter.get_frame_count() == 1


def test_occlusion_detector_returns_cell_mask():
    rows = cols = 2
    reference = np.full((rows * 64, cols * 64), 180, dtype=np.uint8)
    detector = OcclusionDetector()
    detector.set_reference(reference, rows, cols)
    mask = detector.detect(reference.copy())
    assert mask.shape == (rows, cols)
    assert not mask.any()


def test_paper_detector_does_not_flag_unchanged_sheet():
    rows = cols = 2
    grid = np.full((rows * 64, cols * 64), 240, dtype=np.uint8)
    for y in range(0, rows * 64, 64):
        for x in range(0, cols * 64, 64):
            cv2.putText(grid, "A", (x + 18, y + 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
    detector = PaperDetector(confirmation_frames=2)
    detector.set_reference(grid, rows, cols)
    for _ in range(4):
        assert not detector.detect(grid.copy(), stable=True, blurry=False)


def test_temporal_voting_preserves_secondary_candidates_for_tolerant_search():
    voter = TemporalVoting(window_size=3, min_frames=3, min_confidence=0.6)
    for _ in range(3):
        voter.add_frame([[CellReading("M", 0.82, (("M", 0.82), ("H", 0.80), ("N", 0.68)))]])
    result = voter.get_result()[0][0]
    assert result.letter == "M"
    assert "H" in [letter for letter, _score in result.candidates]


def test_temporal_voting_prefers_consistent_candidate_confidence_over_few_top1_outliers():
    voter = TemporalVoting(window_size=5, min_frames=5, min_confidence=0.6)
    for _ in range(3):
        voter.add_frame([[
            CellReading("B", 0.61, (("B", 0.61), ("A", 0.59)))
        ]])
    for _ in range(2):
        voter.add_frame([[
            CellReading("A", 0.99, (("A", 0.99), ("B", 0.10)))
        ]])

    result = voter.get_result()[0][0]
    assert result.letter == "A"
    assert result.confidence >= 0.6
