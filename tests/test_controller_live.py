"""The tracking controller must be non-blocking and work through LiveLoop.step(frame)."""
import time
import numpy as np

from src.contracts import (
    CellReading,
    Frame,
    GridDetection,
    MatchStatus,
    TrackState,
    WordMatch,
)
from src.tracking.controller import TrackingController
from src.search.engine import StraightLineSearcher


class FixedDetector:
    def __init__(self, detection, delay=0.0):
        self.detection = detection
        self.delay = delay

    def detect(self, _image):
        if self.delay:
            time.sleep(self.delay)
        return self.detection


class SlowReader:
    def __init__(self, delay=0.12):
        self.delay = delay

    def read(self, _warped, rows, cols):
        time.sleep(self.delay)
        return [
            [CellReading("A", 0.95, (("A", 0.95), ("B", 0.03)) ) for _ in range(cols)]
            for _ in range(rows)
        ]


class DummySearcher:
    def search(self, _matrix, words):
        return [WordMatch(word, MatchStatus.FOUND, ((0, 0),)) for word in words]


def make_case(detector_delay=0.0, reader_delay=0.12, stable_frames=2, min_frames=2):
    image = np.random.default_rng(4).integers(0, 255, (160, 160, 3), dtype=np.uint8)
    warped = np.full((64, 64), 230, dtype=np.uint8)
    identity = np.eye(3, dtype=np.float64)
    detection = GridDetection(
        corners=np.float32([[10, 10], [140, 10], [140, 140], [10, 140]]),
        rows=1,
        cols=1,
        H=identity,
        H_inv=identity,
        warped=warped,
        score=1.0,
    )
    controller = TrackingController(
        FixedDetector(detection, delay=detector_delay),
        SlowReader(reader_delay),
        DummySearcher(),
        ["A"],
        stable_frames=stable_frames,
        voting_window=min_frames,
        min_voting_frames=min_frames,
        min_confidence=0.6,
    )
    return image, controller


def next_frame(image, index):
    return Frame(image, index, time.perf_counter())


def test_detection_and_ocr_do_not_block_live_step():
    image, controller = make_case(detector_delay=0.12, reader_delay=0.18)
    try:
        start = time.perf_counter()
        scene = controller.step(next_frame(image, 0))
        elapsed = time.perf_counter() - start
        assert scene.state == TrackState.SEARCH
        assert elapsed < 0.08
        assert controller.detection_pending

        # Wait for the asynchronous detector without blocking step().
        deadline = time.perf_counter() + 1.0
        index = 1
        while scene.state != TrackState.LOCK and time.perf_counter() < deadline:
            time.sleep(0.01)
            scene = controller.step(next_frame(image, index))
            index += 1
        assert scene.state == TrackState.LOCK

        # LOCK needs stable frames before entering READ.
        deadline = time.perf_counter() + 1.0
        while scene.state != TrackState.READ and time.perf_counter() < deadline:
            scene = controller.step(next_frame(image, index))
            index += 1
            time.sleep(0.005)
        assert scene.state == TrackState.READ

        # READ submits OCR to a worker. The UI-facing call must return quickly.
        start = time.perf_counter()
        controller.step(next_frame(image, index))
        elapsed = time.perf_counter() - start
        assert elapsed < 0.08
        assert controller.recognition_pending

        deadline = time.perf_counter() + 2.0
        while controller.sm.state != TrackState.TRACK and time.perf_counter() < deadline:
            time.sleep(0.02)
            scene = controller.step(next_frame(image, index))
            index += 1
        assert controller.sm.state == TrackState.TRACK
        assert controller.search_count == 1
        assert len(controller.matches) == 1

        # Continue tracking long enough to exercise periodic temporal reads
        # after the first result has been published.
        for _ in range(18):
            controller.step(next_frame(image, index))
            index += 1
            time.sleep(0.005)
        assert controller.sm.state == TrackState.TRACK
        assert controller.search_count == 1
    finally:
        controller.close()


def test_reset_invalidates_old_async_result():
    image, controller = make_case(detector_delay=0.08)
    try:
        controller.step(next_frame(image, 0))
        assert controller.detection_pending
        controller.reset()
        time.sleep(0.12)
        scene = controller.step(next_frame(image, 1))
        assert scene.state == TrackState.SEARCH
        # A new detection may be scheduled, but no stale LOCK result is accepted.
        assert controller.sm.state == TrackState.SEARCH
    finally:
        controller.close()


def test_debug_prints_accepted_matrix_and_word_results(capsys):
    image, controller = make_case(detector_delay=0.0, reader_delay=0.01, stable_frames=1, min_frames=2)
    controller.debug = True
    try:
        index = 0
        scene = controller.step(next_frame(image, index))
        deadline = time.perf_counter() + 2.0
        while scene.state == TrackState.SEARCH and time.perf_counter() < deadline:
            time.sleep(0.01)
            index += 1
            scene = controller.step(next_frame(image, index))

        while controller.sm.state != TrackState.TRACK and time.perf_counter() < deadline:
            index += 1
            scene = controller.step(next_frame(image, index))
            time.sleep(0.01)

        assert controller.sm.state == TrackState.TRACK
        output = capsys.readouterr().out
        assert "Accepted Grid #1" in output
        assert "Found Words: 1/1" in output
        assert "[FOUND] A" in output
    finally:
        controller.close()


def test_tracking_grace_keeps_last_pose_then_recovers_or_declares_lost():
    image, controller = make_case(detector_delay=0.0, stable_frames=2, min_frames=2)
    try:
        index = 0
        scene = controller.step(next_frame(image, index))
        deadline = time.perf_counter() + 1.0
        while scene.state == TrackState.SEARCH and time.perf_counter() < deadline:
            time.sleep(0.01)
            index += 1
            scene = controller.step(next_frame(image, index))
        assert scene.state == TrackState.LOCK

        retained_h_inv = controller.H_inv.copy()
        controller.matches = (WordMatch("A", MatchStatus.FOUND, ((0, 0),)),)
        controller.tracker.update = lambda _frame: False

        index += 1
        scene = controller.step(next_frame(image, index))
        assert scene.state == TrackState.LOCK
        assert scene.H_inv is not None
        assert np.allclose(scene.H_inv, retained_h_inv)
        assert controller.matches[0].status == MatchStatus.FOUND
        assert controller.tracking_failures == 1

        # A valid LK frame inside the grace window recovers without SEARCH.
        controller.tracker.update = lambda _frame: True
        controller.update_homography = lambda: True
        index += 1
        scene = controller.step(next_frame(image, index))
        assert scene.state == TrackState.LOCK
        assert controller.tracking_failures == 0

        # Four consecutive failures (three tolerated + one) declare LOST.
        controller.tracker.update = lambda _frame: False
        for _ in range(controller.TRACKING_FAILURE_GRACE_FRAMES + 1):
            index += 1
            scene = controller.step(next_frame(image, index))
        assert scene.state == TrackState.LOST
        assert scene.H_inv is None
    finally:
        controller.close()


def test_live_ocr_tries_90_and_180_degree_orientations_and_maps_cells_back():
    base_letters = [
        ["C", "Z", "Z"],
        ["Z", "A", "Z"],
        ["Z", "Z", "T"],
    ]
    base_matrix = [
        [CellReading(letter, 0.95, ((letter, 0.95),)) for letter in row]
        for row in base_letters
    ]
    base_array = np.asarray(base_matrix, dtype=object)
    marker_to_rotation = {0: 0, 2: 1, 8: 2, 6: 3}

    class OrientationReader:
        def __init__(self, desired_rotation):
            self.desired_rotation = desired_rotation

        def read(self, warped, rows, cols):
            observed_rotation = marker_to_rotation[int(warped[0, 0])]
            if observed_rotation == self.desired_rotation:
                return np.rot90(base_array, self.desired_rotation).tolist()
            return [
                [CellReading("Q", 0.95, (("Q", 0.95),)) for _ in range(cols)]
                for _ in range(rows)
            ]

    image, controller = make_case()
    try:
        controller.searcher = StraightLineSearcher()
        controller.words = ["CAT"]
        warped = np.arange(9, dtype=np.uint8).reshape(3, 3)

        for desired_rotation in (1, 2, 3):
            controller.reader = OrientationReader(desired_rotation)
            matrix, selected_rotation = controller._read_best_orientation(
                warped, 3, 3
            )
            assert selected_rotation == desired_rotation
            assert [
                [cell.letter for cell in row] for row in matrix
            ] == base_letters
            assert any(
                match.word == "CAT" and match.status == MatchStatus.FOUND
                for match in controller.searcher.search(matrix, ["CAT"])
            )
    finally:
        controller.close()


def test_tracking_schedules_periodic_reanchor_detection():
    image, controller = make_case(
        detector_delay=0.0, reader_delay=0.01, stable_frames=1, min_frames=2
    )
    try:
        index = 0
        controller.step(next_frame(image, index))
        deadline = time.perf_counter() + 3.0
        while controller.sm.state != TrackState.TRACK and time.perf_counter() < deadline:
            index += 1
            controller.step(next_frame(image, index))
            time.sleep(0.005)
        assert controller.sm.state == TrackState.TRACK

        detections_before = controller.detection_count
        controller._last_reanchor_time = -10**9
        for _ in range(20):
            if controller.detection_count > detections_before:
                break
            index += 1
            controller.step(next_frame(image, index))
            time.sleep(0.01)
        assert controller.detection_count > detections_before
        assert controller.sm.state == TrackState.TRACK
    finally:
        controller.close()


def test_transient_tracking_hiccup_keeps_votes_and_state():
    image, controller = make_case(
        detector_delay=0.0, reader_delay=0.01, stable_frames=1, min_frames=2
    )
    try:
        index = _drive_to_track(controller, image, 0)
        saved_state = controller.sm.state
        saved_matches = controller.matches
        controller.voter.reset()
        controller.voter.add_frame([[CellReading("A", 0.95, (("A", 0.95),))]])

        original_update = controller.tracker.update
        controller.tracker.update = lambda _frame: False
        try:
            index += 1
            scene = controller.step(next_frame(image, index))
        finally:
            controller.tracker.update = original_update

        assert scene.state == saved_state == TrackState.TRACK
        assert controller.tracking_failures == 1
        assert controller.voter.get_frame_count() == 1
        assert controller.matches == saved_matches
    finally:
        controller.close()


def test_occlusion_mask_does_not_stop_optical_tracking_or_reanchor():
    image, controller = make_case(
        detector_delay=0.0, reader_delay=0.01, stable_frames=1, min_frames=2
    )
    try:
        index = _drive_to_track(controller, image, 0)
        controller.occlusion.detect = lambda _warped: np.ones((1, 1), dtype=bool)
        original_update = controller.tracker.update
        update_calls = []

        def counting_update(frame):
            update_calls.append(1)
            return original_update(frame)

        controller.tracker.update = counting_update
        controller._last_reanchor_time = -10**9
        index += 1
        scene = controller.step(next_frame(image, index))

        assert scene.state == TrackState.TRACK
        assert len(update_calls) == 1
        assert controller.detection_pending
    finally:
        controller.close()


def test_periodic_reanchor_runs_during_hiccup_and_read_states():
    from types import SimpleNamespace

    image, controller = make_case(
        detector_delay=0.0, reader_delay=0.01, stable_frames=1, min_frames=2
    )
    try:
        index = _drive_to_track(controller, image, 0)
        true_corners = controller.tracker.corners.copy()
        controller.sm.state = TrackState.READ
        controller.occlusion.detect = lambda _warped: np.ones((1, 1), dtype=bool)
        controller._last_reanchor_time = -10**9

        original_update = controller.tracker.update
        controller.tracker.update = lambda _frame: False
        try:
            index += 1
            controller.step(next_frame(image, index))
        finally:
            controller.tracker.update = original_update

        # Detection was still scheduled during a tracking hiccup in READ.
        assert controller.detection_pending
        controller.sm.state = TrackState.TRACK

        drift = np.float32([8, 0, 8, 0, 8, 0, 8, 0]).reshape(4, 2)
        controller.tracker.corners = (true_corners + drift).copy()
        controller.update_homography()
        detection = SimpleNamespace(rows=1, cols=1, corners=true_corners)
        context = (image, index, controller._epoch, true_corners + drift)
        controller.sm.state = TrackState.READ
        assert controller._apply_reanchor(detection, context)
        moved = controller.tracker.corners - (true_corners + drift)
        assert np.allclose(np.linalg.norm(moved, axis=1), 4.0, atol=0.1)
        assert controller.sm.state == TrackState.READ
    finally:
        controller.close()


def test_reanchor_blends_corners_without_restarting_tracking_results():
    from types import SimpleNamespace

    image, controller = make_case(
        detector_delay=0.0, reader_delay=0.01, stable_frames=1, min_frames=2
    )
    try:
        index = _drive_to_track(controller, image, 0)
        saved_matches = controller.matches
        saved_searches = controller.search_count
        saved_state = controller.sm.state

        true_corners = np.float32([[10, 10], [140, 10], [140, 140], [10, 140]])
        drift = np.float32([10, 0, 10, 0, 10, 0, 10, 0]).reshape(4, 2)
        controller.tracker.corners = (true_corners + drift).copy()
        controller.update_homography()
        detection = SimpleNamespace(rows=1, cols=1, corners=true_corners)
        context = (image, index, controller._epoch, true_corners + drift)

        assert controller._apply_reanchor(detection, context)
        moved = controller.tracker.corners - (true_corners + drift)
        # Half of the 10 px drift is removed on this re-anchor pass.
        assert np.allclose(np.linalg.norm(moved, axis=1), 5.0, atol=0.1)
        assert controller.sm.state == saved_state
        assert controller.matches == saved_matches
        assert controller.search_count == saved_searches
    finally:
        controller.close()


def _drive_to_track(controller, image, index, timeout=2.0):
    deadline = time.perf_counter() + timeout
    while controller.sm.state != TrackState.TRACK and time.perf_counter() < deadline:
        index += 1
        controller.step(next_frame(image, index))
        time.sleep(0.005)
    assert controller.sm.state == TrackState.TRACK
    return index


def _lose_grid(controller, image, index):
    original_update = controller.tracker.update
    controller.tracker.update = lambda _frame: False
    try:
        for _ in range(controller.TRACKING_FAILURE_GRACE_FRAMES + 2):
            index += 1
            controller.step(next_frame(image, index))
    finally:
        controller.tracker.update = original_update
    assert controller.sm.state == TrackState.SEARCH
    assert controller.matches == ()
    return index


def test_reacquired_same_grid_reuses_remembered_results():
    image, controller = make_case(
        detector_delay=0.0, reader_delay=0.01, stable_frames=1, min_frames=2
    )
    try:
        index = _drive_to_track(controller, image, 0)
        saved_matches = controller.matches
        saved_searches = controller.search_count
        assert controller._remembered_grid is not None

        index = _lose_grid(controller, image, index)
        # Memory survives the tracking loss.
        assert controller._remembered_grid is not None
        assert controller.grid_reuse_count == 0

        index = _drive_to_track(controller, image, index)
        assert controller.matches == saved_matches
        assert controller.search_count == saved_searches
        assert controller.grid_reuse_count == 1
    finally:
        controller.close()


def test_reacquired_different_grid_does_not_reuse_results():
    class MutableReader:
        def __init__(self):
            self.letter = "A"

        def read(self, _warped, rows, cols):
            letter = self.letter
            return [
                [CellReading(letter, 0.95, ((letter, 0.95),)) for _ in range(cols)]
                for _ in range(rows)
            ]

    image, controller = make_case(
        detector_delay=0.0, reader_delay=0.0, stable_frames=1, min_frames=2
    )
    controller.reader = MutableReader()
    try:
        index = _drive_to_track(controller, image, 0)
        saved_searches = controller.search_count
        controller.reader.letter = "B"

        index = _lose_grid(controller, image, index)
        index = _drive_to_track(controller, image, index)
        assert controller.grid_reuse_count == 0
        assert controller.search_count == saved_searches + 1
        assert controller._remembered_grid["letters"] == (("B",),)
    finally:
        controller.close()


def test_lower_rank_ocr_result_does_not_replace_last_good_word_overlay():
    image, controller = make_case(reader_delay=0.01, min_frames=2)

    class ToggleSearcher:
        def __init__(self):
            self.found = True

        def search(self, _matrix, words):
            status = MatchStatus.FOUND if self.found else MatchStatus.NOT_FOUND
            return [WordMatch(word, status, ((0, 0),) if self.found else ()) for word in words]

    try:
        controller.searcher = ToggleSearcher()
        good = CellReading("A", 0.95, (("A", 0.95),))
        controller.voter.reset()
        for _ in range(2):
            controller.voter.add_frame([[good]])
        assert controller._publish_result(allow_partial=True)

        saved_matches = controller.matches
        saved_version = controller.version
        saved_search_count = controller.search_count

        # Even with the same word-match rank, a much weaker OCR matrix cannot
        # replace the stronger result already displayed by the renderer.
        low_quality = CellReading("B", 0.45, (("B", 0.45),))
        controller.voter.reset()
        for _ in range(2):
            controller.voter.add_frame([[low_quality]])
        assert not controller._publish_result(allow_partial=True)
        assert controller.matches == saved_matches
        assert controller.version == saved_version
        assert controller.search_count == saved_search_count

        controller.searcher.found = False
        changed = CellReading("B", 0.95, (("B", 0.95),))
        controller.voter.reset()
        for _ in range(2):
            controller.voter.add_frame([[changed]])

        assert not controller._publish_result(allow_partial=True)
        assert controller.matches == saved_matches
        assert controller.version == saved_version
        assert controller.search_count == saved_search_count
    finally:
        controller.close()
