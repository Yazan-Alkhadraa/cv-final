"""T4 tracking controller wired to LiveLoop through step(frame).

Detection and OCR run on worker threads so the preview loop never waits for
contour detection or character recognition. State transitions, voting and
word search are committed on the LiveLoop thread.
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import time

import cv2
import numpy as np

from ..contracts import CELL, MatchStatus, Scene, TrackState
from .state_machine import StateMachine
from .temporal_voting import TemporalVoting
from .optical_tracker import OpticalTracker
from .occlusion import OcclusionDetector
from .paper_detector import PaperDetector


class TrackingController:
    """Stateful paper tracker compatible with ``LiveLoop.controller.step``."""

    MAX_READ_ATTEMPTS = 1
    # Retry as soon as a detection worker finishes; the worker itself serializes attempts.
    DETECTION_RETRY_FRAMES = 1
    TRACK_READ_INTERVAL = 5
    PAPER_CHECK_INTERVAL = 5
    # Optical flow corners are chained frame-to-frame, so sub-pixel errors
    # random-walk into visible drift over long sessions. Re-anchor periodically
    # to an independent full-frame grid detection.
    TRACK_REANCHOR_INTERVAL_SECONDS = 0.5
    TRACK_REANCHOR_MIN_SHIFT = 0.75
    TRACK_REANCHOR_MAX_SHIFT = 250.0
    # Blend re-detected corners into the tracked pose instead of snapping:
    # repeated half-second re-anchors converge smoothly without moving the
    # state machine or restarting OCR/word results.
    TRACK_REANCHOR_ALPHA = 0.5
    # Reuse stored word results when a re-detected grid's letters match the
    # previously detected grid within this fraction.
    REMEMBERED_GRID_MAX_DIFF = 0.15
    # A single bad LK frame is common in a live camera stream. Keep the last
    # valid pose for a short grace period before declaring the sheet lost.
    TRACKING_FAILURE_GRACE_FRAMES = 3

    def __init__(
        self,
        detector,
        reader,
        searcher,
        words,
        *,
        stable_frames=10,
        voting_window=5,
        min_voting_frames=1,
        min_confidence=0.6,
    ):
        self.detector = detector
        self.reader = reader
        self.searcher = searcher
        self.words = list(words)

        self.sm = StateMachine(stable_frames=stable_frames)
        self.voter = TemporalVoting(
            window_size=voting_window,
            min_frames=min_voting_frames,
            min_confidence=min_confidence,
        )
        self.tracker = OpticalTracker()
        self.occlusion = OcclusionDetector()
        self.paper_detector = PaperDetector()

        self._detection_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="grid-detection"
        )
        self._reader_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="grid-ocr"
        )
        self._detection_future: Future | None = None
        self._detection_context = None
        self._detection_epoch = 0
        self._read_future: Future | None = None
        self._read_epoch = 0
        self._epoch = 0
        self._detection_started = None
        self._recognition_started = None
        self._last_detection_frame = -(10**9)
        self._last_paper_check = -(10**9)
        self._last_reanchor_time = -(10**9)
        self._current_warped = None
        self._current_gray = None
        self._closed = False
        self.tracking_failures = 0
        self.best_result_quality = None
        self.best_match_rank = None
        self.last_read_rotation = 0
        self._remembered_grid = None
        self.grid_reuse_count = 0

        self.debug = False
        self.reset()

    # ------------------------------------------------------------------
    # Public status expected by app.LiveLoop HUD
    # ------------------------------------------------------------------
    @property
    def recognition_pending(self) -> bool:
        return self._read_future is not None

    @property
    def detection_pending(self) -> bool:
        return self._detection_future is not None

    @property
    def state(self):
        return self.sm.state

    # ------------------------------------------------------------------
    # Lifecycle and reset
    # ------------------------------------------------------------------
    def reset(self):
        self._epoch += 1
        for future in (self._detection_future, self._read_future):
            if future is not None:
                future.cancel()
        self._detection_future = None
        self._detection_context = None
        self._read_future = None
        self._detection_started = None
        self._recognition_started = None

        self.sm.reset()
        self.voter.reset()
        self.tracker.reset()
        self.occlusion.reset()
        self.paper_detector.reset()

        self.matches = ()
        self.version = 0
        self.rows = 0
        self.cols = 0
        self.H = None
        self.H_inv = None
        self.occluded = None
        self.previous_matrix = None
        self.previous_signature = None
        self._current_warped = None
        self._current_gray = None
        self.tracking_failures = 0
        self.best_result_quality = None
        self.best_match_rank = None
        self.last_read_rotation = 0
        self._remembered_grid = None
        self.grid_reuse_count = 0

        self.detection_count = 0
        self.frame_count = 0
        self.search_count = 0
        self.read_count = 0
        self.stable_track_count = 0
        self.paper_replacement_count = 0
        self.read_attempts = 0
        self.recognition_ms = 0.0
        self.detection_ms = 0.0
        self.read_error = None
        self.detection_error = None
        self._last_detection_frame = -(10**9)
        self._last_paper_check = -(10**9)
        self._last_reanchor_time = -(10**9)

    def _cancel_read(self):
        """Invalidate a pending OCR sample so stale/blurred frames cannot vote."""
        if self._read_future is not None:
            self._read_future.cancel()
        self._read_future = None
        self._recognition_started = None
        self._read_epoch = self._epoch

    def clear_paper(self):
        """Invalidate the current sheet while leaving the state machine untouched."""
        self._epoch += 1
        if self._read_future is not None:
            self._read_future.cancel()
        self._read_future = None
        self._recognition_started = None
        if self._detection_future is not None:
            self._detection_future.cancel()
        self._detection_future = None
        self._detection_context = None
        self._detection_started = None
        self.voter.reset()
        self.tracker.reset()
        self.occlusion.reset()
        self.paper_detector.reset()
        self.occluded = None
        self.rows = self.cols = 0
        self.H = self.H_inv = None
        self._current_warped = None
        self.previous_matrix = None
        self.previous_signature = None
        self.stable_track_count = 0
        self.read_attempts = 0
        self.tracking_failures = 0
        self.best_result_quality = None
        self.best_match_rank = None
        self.last_read_rotation = 0
        if self.matches:
            self.matches = ()
            self.version += 1

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._epoch += 1
        for future in (self._detection_future, self._read_future):
            if future is not None:
                future.cancel()
        self._detection_executor.shutdown(wait=False, cancel_futures=True)
        self._reader_executor.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------
    # Asynchronous detector and OCR workers
    # ------------------------------------------------------------------
    def _start_detection(self, frame, anchor_corners=None):
        if self._detection_future is not None:
            return
        snapshot = frame.image.copy()
        anchor = (
            None
            if anchor_corners is None
            else np.asarray(anchor_corners, dtype=np.float32).reshape(4, 2).copy()
        )
        self._detection_context = (snapshot, int(frame.index), self._epoch, anchor)
        self._detection_epoch = self._epoch
        self._detection_started = time.perf_counter()
        self._last_detection_frame = int(frame.index)
        self._detection_future = self._detection_executor.submit(
            self.detector.detect, snapshot, anchor
        )

    def _poll_detection(self):
        future = self._detection_future
        if future is None or not future.done():
            return None

        context = self._detection_context
        self._detection_future = None
        self._detection_context = None
        if self._detection_started is not None:
            self.detection_ms = (time.perf_counter() - self._detection_started) * 1000.0
            self._detection_started = None

        if self._detection_epoch != self._epoch:
            return None
        try:
            detection = future.result()
            self.detection_error = None
            self.detection_count += 1
        except (
            Exception
        ) as exc:  # do not kill the live preview for a detector exception
            self.detection_error = f"{type(exc).__name__}: {exc}"
            if self.debug:
                print(f"Grid detection failed: {self.detection_error}")
            return None
        if detection is None or context is None:
            return None
        return detection, context

    def _read_best_orientation(self, warped, rows, cols):
        """Read all four right-angle orientations and keep the strongest one.

        The selected matrix is rotated back into detector coordinates before
        it enters temporal voting. That keeps the homography and rendered word
        coordinates consistent even when OCR needed a rotated image.
        """
        best = None
        errors = []

        known = self.best_match_rank is not None and self.best_match_rank[0] > 0
        for rotation_k in (self.last_read_rotation,) if known else range(4):
            rotated = np.ascontiguousarray(np.rot90(warped, rotation_k))
            rotated_rows, rotated_cols = (
                (rows, cols) if rotation_k % 2 == 0 else (cols, rows)
            )

            try:
                matrix = self.reader.read(rotated, rotated_rows, rotated_cols)
                if matrix is None or len(matrix) != rotated_rows:
                    raise ValueError("OCR returned an invalid number of rows")
                if any(len(row) != rotated_cols for row in matrix):
                    raise ValueError("OCR returned an invalid number of columns")

                matches = self.searcher.search(matrix, self.words)
                best_status = {}
                for match in matches:
                    word = getattr(match, "word", "")
                    status = getattr(match, "status", MatchStatus.NOT_FOUND)
                    priority = {
                        MatchStatus.NOT_FOUND: 0,
                        MatchStatus.DOUBT: 1,
                        MatchStatus.FOUND: 2,
                    }.get(status, 0)
                    previous = best_status.get(word, MatchStatus.NOT_FOUND)
                    previous_priority = {
                        MatchStatus.NOT_FOUND: 0,
                        MatchStatus.DOUBT: 1,
                        MatchStatus.FOUND: 2,
                    }[previous]
                    if priority > previous_priority:
                        best_status[word] = status

                found_count = sum(
                    status == MatchStatus.FOUND for status in best_status.values()
                )
                doubtful_count = sum(
                    status == MatchStatus.DOUBT for status in best_status.values()
                )

                cells = [cell for row in matrix for cell in row]
                valid_cells = [
                    cell
                    for cell in cells
                    if len(str(getattr(cell, "letter", "")).strip()) == 1
                    and "A" <= str(getattr(cell, "letter", "")).strip().upper() <= "Z"
                ]
                coverage = len(valid_cells) / max(1, len(cells))
                mean_confidence = (
                    float(
                        np.mean(
                            [
                                np.clip(
                                    float(getattr(cell, "confidence", 0.0)), 0.0, 1.0
                                )
                                for cell in valid_cells
                            ]
                        )
                    )
                    if valid_cells
                    else 0.0
                )

                # Confirmed words are strongest evidence of the correct
                # orientation; doubtful words and OCR quality break ties.
                score = (found_count, doubtful_count, coverage, mean_confidence)
                if best is None or score > best[0]:
                    best = (score, rotation_k, matrix)
            except Exception as exc:
                errors.append(exc)

        if best is None:
            if errors:
                raise errors[-1]
            raise RuntimeError("OCR failed for all four grid orientations")

        _score, selected_rotation, selected_matrix = best
        detector_matrix = np.rot90(
            np.asarray(selected_matrix, dtype=object), -selected_rotation
        ).tolist()
        return detector_matrix, selected_rotation

    def _schedule_read(self, warped, frame_index):
        if self._read_future is not None or warped is None:
            return False
        snapshot = np.ascontiguousarray(warped.copy())
        rows, cols = self.rows, self.cols
        self._read_epoch = self._epoch
        self._recognition_started = time.perf_counter()
        self._read_future = self._reader_executor.submit(
            self._read_best_orientation, snapshot, rows, cols
        )
        self.read_count += 1
        self.read_attempts = min(
            self._effective_read_attempts(), self.read_attempts + 1
        )
        return True

    def _effective_read_attempts(self):
        return max(self.MAX_READ_ATTEMPTS, self.voter.min_frames)

    @staticmethod
    def _matrix_letters(matrix):
        """Normalized letters of a cell matrix, for grid-identity comparison."""
        return tuple(
            tuple(
                str(getattr(cell, "letter", cell) or "").strip().upper() for cell in row
            )
            for row in matrix
        )

    def _remember_grid(self, matrix, matches, signature, quality, match_rank):
        self._remembered_grid = {
            "rows": self.rows,
            "cols": self.cols,
            "matrix": [[cell for cell in row] for row in matrix],
            "letters": self._matrix_letters(matrix),
            "matches": tuple(matches),
            "signature": signature,
            "quality": quality,
            "match_rank": match_rank,
        }

    def _remembered_grid_matches(self, matrix):
        saved = self._remembered_grid
        if not saved:
            return False
        if (self.rows, self.cols) != (saved["rows"], saved["cols"]):
            return False
        letters = self._matrix_letters(matrix)
        old = saved["letters"]
        if len(letters) != len(old) or any(
            len(a) != len(b) for a, b in zip(letters, old)
        ):
            return False
        total = self.rows * self.cols
        if total <= 0:
            return False
        differences = sum(
            new != previous
            for row_new, row_old in zip(letters, old)
            for new, previous in zip(row_new, row_old)
        )
        return differences / total <= self.REMEMBERED_GRID_MAX_DIFF

    def _restore_remembered_result(self, matrix):
        """Reuse stored word results when the re-detected grid is the same sheet."""
        saved = self._remembered_grid
        if not saved or not self._remembered_grid_matches(matrix):
            return False
        self.previous_matrix = [[cell for cell in row] for row in saved["matrix"]]
        self.previous_signature = saved["signature"]
        self.best_result_quality = saved["quality"]
        self.best_match_rank = saved["match_rank"]
        if saved["matches"] != self.matches:
            self.matches = saved["matches"]
            self.version += 1
            self.grid_reuse_count += 1
        return True

    def _poll_read(self):
        future = self._read_future
        if future is None or not future.done():
            return False

        self._read_future = None
        if self._recognition_started is not None:
            self.recognition_ms = (
                time.perf_counter() - self._recognition_started
            ) * 1000.0
            self._recognition_started = None
        if self._read_epoch != self._epoch:
            return False
        try:
            matrix, self.last_read_rotation = future.result()
            if matrix is None or len(matrix) != self.rows:
                raise ValueError("OCR returned an invalid number of rows")
            if any(len(row) != self.cols for row in matrix):
                raise ValueError("OCR returned an invalid number of columns")
            previous_matches = self.matches
            restored = self._restore_remembered_result(matrix)
            if restored and self.matches != previous_matches and self.debug:
                print(
                    "Re-acquired previously detected grid: reusing stored results",
                    flush=True,
                )
            accepted = self.voter.add_frame(matrix, stable=True, blurry=False)
            if not accepted:
                self.read_error = "OCR sample rejected by temporal voter"
            else:
                self.read_error = None
                if self.debug:
                    degrees = (self.last_read_rotation * 90) % 360
                    print(
                        f"OCR orientation selected: {degrees} degrees CCW", flush=True
                    )
            return accepted
        except Exception as exc:  # preserve preview even if OCR fails
            self.read_error = f"{type(exc).__name__}: {exc}"
            if self.debug:
                print(f"OCR failed: {self.read_error}")
            return False

    # ------------------------------------------------------------------
    # Geometry, paper state, and recognition
    # ------------------------------------------------------------------
    def update_homography(self):
        if self.rows <= 0 or self.cols <= 0 or self.tracker.corners is None:
            return False
        width, height = self.cols * CELL, self.rows * CELL
        target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        corners = np.asarray(self.tracker.corners, dtype=np.float32).reshape(4, 2)
        H = cv2.getPerspectiveTransform(corners, target)
        if not np.isfinite(H).all() or abs(float(np.linalg.det(H))) < 1e-10:
            return False
        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return False
        if not np.isfinite(H_inv).all():
            return False
        self.H, self.H_inv = H, H_inv
        return True

    def warp_grid(self, image):
        if self.H is None or self.rows <= 0 or self.cols <= 0:
            return None
        gray = self.tracker.gray(image)
        return cv2.warpPerspective(
            gray,
            self.H,
            (self.cols * CELL, self.rows * CELL),
            flags=cv2.INTER_LINEAR,
        )

    def detect_grid(self, image):
        """Synchronous detection helper for diagnostics; LiveLoop uses the worker path."""
        detection = self.detector.detect(image)
        self.detection_count += 1
        if detection is None or not self.tracker.initialize(image, detection.corners):
            return False
        self.rows, self.cols = int(detection.rows), int(detection.cols)
        if not self.update_homography():
            self.clear_paper()
            return False
        self.voter.reset()
        self.occlusion.reset()
        self.paper_detector.reset()
        self.occluded = np.zeros((self.rows, self.cols), dtype=bool)
        self.previous_matrix = None
        self.previous_signature = None
        self.sm.update(paper_found=True)
        return True

    def update_occlusion(self, image, stable, blurry):
        """Public wrapper matching the tracking-module API."""
        self._update_occlusion(self.warp_grid(image), stable, blurry)
        return self.occluded

    def check_paper_replacement(self, image, stable, blurry):
        """Public wrapper matching the tracking-module API."""
        return self._check_paper_replacement(
            self.warp_grid(image), stable, blurry, self.frame_count
        )

    def read_matrix(self, image):
        """Schedule a non-blocking OCR sample and return whether it was queued."""
        if self.occluded is not None and self.occluded.any():
            return False
        return self._schedule_read(self.warp_grid(image), self.frame_count)

    def _debug_print_result(self, matrix, matches):
        """Print one accepted OCR/search result, never once per video frame."""
        # A word may have more than one geometric match. Report one best status
        # per requested word so the count can never exceed len(self.words).
        priority = {
            MatchStatus.NOT_FOUND: 0,
            MatchStatus.DOUBT: 1,
            MatchStatus.FOUND: 2,
        }
        best_status = {word: MatchStatus.NOT_FOUND for word in self.words}
        for match in matches:
            status = getattr(match, "status", MatchStatus.NOT_FOUND)
            word = getattr(match, "word", "")
            if (
                word in best_status
                and priority.get(status, 0) > priority[best_status[word]]
            ):
                best_status[word] = status

        found_words = [w for w in self.words if best_status[w] == MatchStatus.FOUND]
        doubtful_words = [w for w in self.words if best_status[w] == MatchStatus.DOUBT]

        print(
            "\n" + "=" * 18 + f" Accepted Grid #{self.search_count} " + "=" * 18,
            flush=True,
        )
        for row in matrix:
            print(
                " ".join(
                    (getattr(cell, "letter", cell) or "?").strip().upper()
                    for cell in row
                ),
                flush=True,
            )

        print(
            f"\nFound Words: {len(found_words)}/{len(self.words)}"
            + (f" | Doubt: {len(doubtful_words)}" if doubtful_words else ""),
            flush=True,
        )
        for word in self.words:
            status = best_status[word]
            if status == MatchStatus.FOUND:
                label = "FOUND"
            elif status == MatchStatus.DOUBT:
                label = "DOUBT"
            else:
                label = "NOT FOUND"
            print(f"  [{label}] {word}", flush=True)
        print("=" * 58, flush=True)

    @staticmethod
    def _matrix_signature(matrix):
        """Stable signature of primary letters and their alternatives."""
        signature = []
        for row in matrix:
            row_signature = []
            for cell in row:
                letter = str(getattr(cell, "letter", "") or "").strip().upper()
                candidates = tuple(
                    str(candidate[0]).strip().upper()
                    for candidate in (getattr(cell, "candidates", ()) or ())[:3]
                    if candidate and len(candidate) >= 1
                )
                row_signature.append((letter, candidates))
            signature.append(tuple(row_signature))
        return tuple(signature)

    @staticmethod
    def _matrix_quality(matrix):
        """Comparable quality estimate used only to prevent result regression."""
        cells = [cell for row in matrix for cell in row]
        if not cells:
            return 0.0
        valid = [
            cell
            for cell in cells
            if len(str(getattr(cell, "letter", "")).strip()) == 1
            and "A" <= str(getattr(cell, "letter", "")).strip().upper() <= "Z"
        ]
        if not valid:
            return 0.0
        coverage = len(valid) / len(cells)
        confidence = float(
            np.mean(
                [
                    np.clip(float(getattr(cell, "confidence", 0.0)), 0.0, 1.0)
                    for cell in valid
                ]
            )
        )
        return 0.5 * coverage + 0.5 * confidence

    def _match_rank(self, matches):
        """Count unique requested words, prioritizing FOUND over DOUBT."""
        best_status = {word: MatchStatus.NOT_FOUND for word in self.words}
        priority = {
            MatchStatus.NOT_FOUND: 0,
            MatchStatus.DOUBT: 1,
            MatchStatus.FOUND: 2,
        }
        for match in matches:
            word = getattr(match, "word", "")
            status = getattr(match, "status", MatchStatus.NOT_FOUND)
            if (
                word in best_status
                and priority.get(status, 0) > priority[best_status[word]]
            ):
                best_status[word] = status
        return (
            sum(status == MatchStatus.FOUND for status in best_status.values()),
            sum(status == MatchStatus.DOUBT for status in best_status.values()),
        )

    def _publish_result(self, allow_partial=False):
        """Search a stable temporal vote, optionally using OCR alternatives.

        Partial votes are safe to search because the search engine distinguishes
        exact FOUND results from candidate-based DOUBT results.
        """
        matrix = self.voter.get_result()
        if matrix is None:
            return False
        if not allow_partial and not self.voter.is_reliable():
            return False

        signature = self._matrix_signature(matrix)
        if signature == self.previous_signature:
            return False

        new_matches = tuple(self.searcher.search(matrix, self.words))
        quality = self._matrix_quality(matrix)
        match_rank = self._match_rank(new_matches)

        # Never replace a stronger word result with a weaker or substantially
        # lower-quality OCR sample. A confirmed paper replacement clears these
        # baselines in clear_paper(), so a genuinely new sheet is still read.
        if self.best_match_rank is not None:
            if match_rank < self.best_match_rank:
                if self.debug:
                    print("OCR update ignored: word matches would regress", flush=True)
                return False
            if (
                match_rank == self.best_match_rank
                and self.best_result_quality is not None
                and quality < self.best_result_quality - 0.04
            ):
                if self.debug:
                    print("OCR update ignored: matrix quality is lower", flush=True)
                return False

        self.search_count += 1
        if new_matches != self.matches:
            self.matches = new_matches
            self.version += 1
        self.previous_matrix = [[cell for cell in row] for row in matrix]
        self.previous_signature = signature
        if self.best_match_rank is None or match_rank > self.best_match_rank:
            self.best_match_rank = match_rank
            self.best_result_quality = quality
        else:
            # Do not let a succession of tiny accepted quality regressions
            # gradually lower the baseline used to protect the last result.
            self.best_result_quality = max(self.best_result_quality or 0.0, quality)
        self._remember_grid(matrix, new_matches, signature, quality, match_rank)

        if self.debug:
            self._debug_print_result(matrix, new_matches)
        return True

    def publish_result(self):
        return self._publish_result()

    def _set_stable_references(self, warped):
        if warped is None:
            return
        if self.occlusion.reference is None:
            self.occlusion.set_reference(warped, self.rows, self.cols)
        self.paper_detector.set_reference(warped, self.rows, self.cols)

    def _update_occlusion(self, warped, stable, blurry):
        if warped is None:
            self.occluded = None
            return
        if self.occlusion.reference is None:
            if stable and not blurry:
                self.occlusion.set_reference(warped, self.rows, self.cols)
        if self.occlusion.reference is not None:
            self.occluded = self.occlusion.detect(warped)
        else:
            self.occluded = np.zeros((self.rows, self.cols), dtype=bool)

    def _check_paper_replacement(self, warped, stable, blurry, frame_index):
        if warped is None or self.paper_detector.reference is None:
            return False
        if frame_index - self._last_paper_check < self.PAPER_CHECK_INTERVAL:
            return False
        self._last_paper_check = frame_index
        return self.paper_detector.detect(
            warped,
            occluded=self.occluded,
            stable=stable,
            blurry=blurry,
        )

    def _accept_detection(self, detection, context, current_frame):
        image_at_detection, detection_frame_index, epoch, _anchor = context
        if epoch != self._epoch:
            return False
        if not self.tracker.initialize(image_at_detection, detection.corners):
            self.tracker.reset()
            return False

        # Detection ran asynchronously. Track the detected quad directly from
        # the detector's frame to the newest frame before publishing its pose.
        if int(current_frame.index) != int(detection_frame_index):
            if not self.tracker.update(current_frame.image):
                self.tracker.reset()
                return False

        self.rows, self.cols = int(detection.rows), int(detection.cols)
        if not self.update_homography():
            self.clear_paper()
            return False

        self.voter.reset()
        self.occlusion.reset()
        self.paper_detector.reset()
        self.occluded = np.zeros((self.rows, self.cols), dtype=bool)
        self.previous_matrix = None
        self.previous_signature = None
        self.stable_track_count = 0
        self.read_attempts = 0
        self.tracking_failures = 0
        self.unconfirmed = 0
        self._last_reanchor_time = time.perf_counter()
        self.sm.update(paper_found=True)
        return True

    def _apply_reanchor(self, detection, context):
        """Fuse an asynchronous full-frame detection into the tracked pose."""
        _image_at_detection, _detection_frame_index, epoch, anchor_corners = context
        if epoch != self._epoch or anchor_corners is None:
            return False
        if self.tracker.corners is None:
            return False
        if int(detection.rows) != self.rows or int(detection.cols) != self.cols:
            return False
        previous = np.asarray(self.tracker.corners, dtype=np.float32).copy()
        if not self.tracker.reanchor(
            anchor_corners,
            detection.corners,
            alpha=self.TRACK_REANCHOR_ALPHA,
            min_shift=self.TRACK_REANCHOR_MIN_SHIFT,
            max_shift=self.TRACK_REANCHOR_MAX_SHIFT,
        ):
            return False
        if not self.update_homography():
            self.tracker.corners = previous
            self.update_homography()
            return False
        return True

    def make_scene(self):
        state = self.sm.state
        if state in (TrackState.SEARCH, TrackState.LOST) or self.H_inv is None:
            return Scene(state=state, result_version=self.version, matches=self.matches)
        return Scene(
            state=state,
            H_inv=self.H_inv.copy(),
            rows=self.rows,
            cols=self.cols,
            matches=self.matches,
            occluded=self.occluded.copy() if self.occluded is not None else None,
            result_version=self.version,
        )

    # ------------------------------------------------------------------
    # Main per-frame entry point called by app.LiveLoop
    # ------------------------------------------------------------------
    def step(self, frame):
        self.frame_count += 1
        image = frame.image

        # Consume completed worker jobs without waiting for them.
        self._poll_read()

        if self.sm.state == TrackState.LOST:
            self.clear_paper()
            self.sm.update()
            return self.make_scene()

        if self.sm.state == TrackState.SEARCH:
            completed = self._poll_detection()
            if completed is not None:
                detection, context = completed
                self._accept_detection(detection, context, frame)
            if self.sm.state == TrackState.SEARCH:
                if (
                    self._detection_future is None
                    and int(frame.index) - self._last_detection_frame
                    >= self.DETECTION_RETRY_FRAMES
                ):
                    self._start_detection(frame)
            return self.make_scene()

        # Consume a completed periodic grid detection in every post-SEARCH
        # state, even on blurry frames, tracking hiccups or occlusion.  When a
        # pose already exists the detected corners are blended gently into it
        # without changing the state machine, OCR votes or word results.
        finished = self._detection_future is not None and self._detection_future.done()
        completed = self._poll_detection()
        if finished:
            found = completed[0] if completed is not None else None
            if found is not None and (found.rows, found.cols) == (self.rows, self.cols):
                self.unconfirmed = 0
                self._apply_reanchor(*completed)
            elif self.occluded is None or self.occluded.mean() < 0.5:
                self.unconfirmed += 1
            if self.unconfirmed >= 6:  # pose can't be verified: scan again
                self.clear_paper()
                self.sm.reset()
                return self.make_scene()

        # All states after SEARCH require a valid LK update and a current H.
        tracking_ok = self.tracker.update(image)
        if tracking_ok:
            tracking_ok = self.update_homography()
        if not tracking_ok:
            self.tracking_failures += 1
            if self.tracking_failures <= self.TRACKING_FAILURE_GRACE_FRAMES:
                if self.debug and self.tracking_failures == 1:
                    print(
                        "Tracking hiccup: retaining last valid paper pose "
                        f"({self.TRACKING_FAILURE_GRACE_FRAMES} frame grace)",
                        flush=True,
                    )
                # Keep the retained pose, state, OCR votes and pending read
                # intact: a single bad LK frame should not restart the work.
                return self.make_scene()

            self._cancel_read()
            self.voter.reset()
            self.stable_track_count = 0
            self.sm.stable_count = 0
            self.sm.update(tracking_ok=False)
            self.clear_paper()
            return self.make_scene()
        self.tracking_failures = 0

        now = time.perf_counter()
        if (
            self._detection_future is None
            and now - self._last_reanchor_time >= self.TRACK_REANCHOR_INTERVAL_SECONDS
        ):
            self._last_reanchor_time = now
            self._start_detection(frame, self.tracker.corners)

        stable = self.tracker.is_stable()
        blurry = self.tracker.is_blurry()
        warped = self.warp_grid(image)
        self._current_warped = warped
        self._current_gray = self.tracker.gray(image)

        self._update_occlusion(warped, stable, blurry)

        if self.sm.state == TrackState.TRACK:
            if self._check_paper_replacement(warped, stable, blurry, int(frame.index)):
                self.paper_replacement_count += 1
                self.sm.update(tracking_ok=True, paper_changed=True)
                self.clear_paper()
                return self.make_scene()

        if self.sm.state == TrackState.LOCK:
            previous = self.sm.state
            self.sm.update(tracking_ok=True, stable=stable, blurry=blurry)
            if previous != self.sm.state and self.sm.state == TrackState.READ:
                self.voter.reset()
                self.read_attempts = 0

        elif self.sm.state == TrackState.READ:
            if not stable or blurry:
                self._cancel_read()
                self.voter.reset()
                self.sm.update(tracking_ok=True, stable=stable, blurry=blurry)
            elif self.occluded is None or not self.occluded.any():
                if self.voter.is_reliable():
                    self._publish_result()
                    self.voter.reset()
                    self._set_stable_references(warped)
                    self.sm.update(
                        tracking_ok=True,
                        stable=True,
                        blurry=False,
                        reading_done=True,
                    )
                    self.read_attempts = 0
                elif (
                    self.read_attempts >= self._effective_read_attempts()
                    and self._read_future is None
                ):
                    # Do not remain in READ forever because one cell is uncertain.
                    # Search the best available candidates; matches based on alternatives
                    # are reported as DOUBT by StraightLineSearcher.
                    if self.voter.is_ready():
                        self._publish_result(allow_partial=True)
                    elif self.debug:
                        print(
                            "OCR: maximum attempts reached without enough valid samples; "
                            "continuing with tracking",
                            flush=True,
                        )
                    self.voter.reset()
                    self._set_stable_references(warped)
                    self.sm.update(
                        tracking_ok=True,
                        stable=True,
                        blurry=False,
                        reading_done=True,
                    )
                    self.read_attempts = 0
                elif self._read_future is None:
                    self._schedule_read(warped, int(frame.index))
            else:
                # Do not accept text from a frame with a covered cell.
                self._cancel_read()
                self.voter.reset()

        elif self.sm.state == TrackState.TRACK:
            if (
                stable
                and not blurry
                and (self.occluded is None or not self.occluded.any())
            ):
                self.stable_track_count += 1
                # Use the primary letters plus OCR alternatives. This lets the
                # tolerant search recover words without waiting for all 100 cells
                # to cross the confidence threshold simultaneously.
                if self.voter.is_ready():
                    changed = self._publish_result(allow_partial=True)
                    if changed:
                        self.sm.update(
                            tracking_ok=True,
                            stable=True,
                            blurry=False,
                            matrix_changed=True,
                        )
                        self.stable_track_count = 0
                    self.voter.reset()
                    self.read_attempts = 0
                elif (
                    self.stable_track_count % self.TRACK_READ_INTERVAL == 0
                    and self._read_future is None
                    and (self.occluded is None or not self.occluded.any())
                ):
                    self._schedule_read(warped, int(frame.index))
            else:
                if self.occluded is not None and self.occluded.any():
                    self._cancel_read()
                self.stable_track_count = 0
                self.voter.reset()

        return self.make_scene()

    def get_statistics(self):
        ratio = (self.detection_count / max(1, self.frame_count)) * 100.0
        return {
            "frames": self.frame_count,
            "detections": self.detection_count,
            "detection_ratio": ratio,
            "reads": self.read_count,
            "searches": self.search_count,
            "grid_reuses": self.grid_reuse_count,
            "paper_replacements": self.paper_replacement_count,
            "tracking_points": (
                len(self.tracker.points) if self.tracker.points is not None else 0
            ),
            "tracking_error": self.tracker.error,
            "state": self.sm.state.name,
        }
