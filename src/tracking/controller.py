
import cv2
import numpy as np

from ..contracts import CELL, Scene, TrackState
from .state_machine import StateMachine
from .temporal_voting import TemporalVoting
from .optical_tracker import OpticalTracker
from .occlusion import OcclusionDetector
from .paper_detector import PaperDetector


class TrackingController:

    def __init__(self, detector, reader, searcher, words):

        self.detector = detector
        self.reader = reader
        self.searcher = searcher
        self.words = words

        self.sm = StateMachine(stable_frames=10)

        self.voter = TemporalVoting(
            window_size=5,
            min_frames=5,
            min_confidence=0.6
        )

        self.tracker = OpticalTracker()
        self.occlusion = OcclusionDetector()
        self.paper_detector = PaperDetector()

        self.reset()

    def reset(self):

        self.sm.reset()
        self.voter.reset()
        self.tracker.reset()
        self.occlusion.reset()
        self.paper_detector.reset()

        self.occluded = None

        self.matches = ()
        self.version = 0

        self.rows = 0
        self.cols = 0

        self.H = None
        self.H_inv = None

        self.previous_matrix = None

        self.detection_count = 0
        self.frame_count = 0
        self.search_count = 0
        self.read_count = 0

        self.stable_track_count = 0
        self.paper_replacement_count = 0

    def clear_paper(self):

        self.tracker.reset()
        self.voter.reset()
        self.occlusion.reset()
        self.paper_detector.reset()

        self.occluded = None

        self.rows = 0
        self.cols = 0

        self.H = None
        self.H_inv = None

        self.previous_matrix = None
        self.stable_track_count = 0

        if self.matches:

            self.matches = ()
            self.version += 1

    def detect_grid(self, image):

        self.detection_count += 1

        det = self.detector.detect(image)

        if det is None:
            return False

        if not self.tracker.initialize(
            image, det.corners
        ):
            return False

        self.rows = det.rows
        self.cols = det.cols

        self.H = det.H.copy()
        self.H_inv = det.H_inv.copy()

        self.voter.reset()
        self.occlusion.reset()
        self.paper_detector.reset()

        self.occluded = None

        return True

    def update_homography(self):

        w = self.cols * CELL
        h = self.rows * CELL

        target = np.float32([
            [0, 0],
            [w, 0],
            [w, h],
            [0, h]
        ])

        corners = self.tracker.corners.astype(
            np.float32
        )

        H = cv2.getPerspectiveTransform(
            corners, target
        )

        if not np.isfinite(H).all():
            return False

        try:

            H_inv = np.linalg.inv(H)

        except np.linalg.LinAlgError:

            return False

        if not np.isfinite(H_inv).all():
            return False

        self.H = H
        self.H_inv = H_inv

        return True

    def warp_grid(self, image):

        gray = self.tracker.gray(image)

        return cv2.warpPerspective(
            gray,
            self.H,
            (
                self.cols * CELL,
                self.rows * CELL
            )
        )

    def update_occlusion(
        self, image, stable, blurry
    ):

        if self.H is None:
            return

        warped = self.warp_grid(image)

        if self.occlusion.reference is None:

            if stable and not blurry:

                self.occlusion.set_reference(
                    warped,
                    self.rows,
                    self.cols
                )

        if self.occlusion.reference is not None:

            self.occluded = self.occlusion.detect(
                warped
            )

    def check_paper_replacement(
        self, image, stable, blurry
    ):

        if self.H is None:
            return False

        if self.sm.state != TrackState.TRACK:
            return False

        if self.paper_detector.reference is None:

            if stable and not blurry:

                if (
                    self.occluded is None
                    or not self.occluded.any()
                ):

                    self.paper_detector.set_reference(
                        self.warp_grid(image),
                        self.rows,
                        self.cols
                    )

            return False

        warped = self.warp_grid(image)

        changed = self.paper_detector.detect(
            warped,
            occluded=self.occluded,
            stable=stable,
            blurry=blurry
        )

        return changed

    def read_matrix(self, image):

        if (
            self.occluded is not None
            and self.occluded.any()
        ):
            return False

        warped = self.warp_grid(image)

        self.read_count += 1

        matrix = self.reader.read(
            warped,
            self.rows,
            self.cols
        )

        if matrix is None:
            return False

        if len(matrix) != self.rows:
            return False

        if any(
            len(row) != self.cols
            for row in matrix
        ):
            return False

        return self.voter.add_frame(
            matrix,
            stable=True,
            blurry=False
        )

    def publish_result(self):

        matrix = self.voter.get_result()

        if matrix is None:
            return

        if self.voter.has_changed(
            self.previous_matrix
        ):

            new_matches = tuple(
                self.searcher.search(
                    matrix,
                    self.words
                )
            )

            self.search_count += 1

            if new_matches != self.matches:

                self.matches = new_matches
                self.version += 1

            self.previous_matrix = [
                list(row) for row in matrix
            ]

    def make_scene(self):

        state = self.sm.state

        if state in (
            TrackState.SEARCH,
            TrackState.LOST
        ):

            return Scene(
                state=state,
                result_version=self.version
            )

        return Scene(
            state=state,
            H_inv=self.H_inv,
            rows=self.rows,
            cols=self.cols,
            matches=self.matches,
            occluded=(
                self.occluded.copy()
                if self.occluded is not None
                else None
            ),
            result_version=self.version
        )

    def step(self, frame):

        self.frame_count += 1

        image = frame.image

        # LOST state

        if self.sm.state == TrackState.LOST:

            self.clear_paper()
            self.sm.update()

            return self.make_scene()

        # SEARCH state

        if self.sm.state == TrackState.SEARCH:

            found = self.detect_grid(image)

            self.sm.update(
                paper_found=found
            )

            return self.make_scene()

        # Optical tracking

        tracking_ok = self.tracker.update(image)

        if tracking_ok:

            tracking_ok = self.update_homography()

        if not tracking_ok:

            self.sm.update(
                tracking_ok=False
            )

            self.clear_paper()

            return self.make_scene()

        stable = self.tracker.is_stable()
        blurry = self.tracker.is_blurry()

        # Occlusion detection

        self.update_occlusion(
            image,
            stable,
            blurry
        )

        # Paper replacement detection

        paper_changed = self.check_paper_replacement(
            image,
            stable,
            blurry
        )

        if paper_changed:

            self.paper_replacement_count += 1

            self.sm.update(
                tracking_ok=True,
                paper_changed=True
            )

            self.clear_paper()

            return self.make_scene()

        # LOCK state

        if self.sm.state == TrackState.LOCK:

            self.sm.update(
                tracking_ok=True,
                stable=stable,
                blurry=blurry
            )

        # READ state

        elif self.sm.state == TrackState.READ:

            if not stable or blurry:

                self.voter.reset()

                self.sm.update(
                    tracking_ok=True,
                    stable=stable,
                    blurry=blurry
                )

            else:

                accepted = self.read_matrix(image)

                if not accepted:

                    self.voter.reset()

                if self.voter.is_reliable():

                    self.publish_result()
                    self.voter.reset()

                    self.paper_detector.set_reference(
                        self.warp_grid(image),
                        self.rows,
                        self.cols
                    )

                    self.sm.update(
                        tracking_ok=True,
                        stable=True,
                        blurry=False,
                        reading_done=True
                    )

        # TRACK state

        elif self.sm.state == TrackState.TRACK:

            if stable and not blurry:

                self.stable_track_count += 1

                if self.stable_track_count % 5 == 0:

                    accepted = self.read_matrix(
                        image
                    )

                    if not accepted:

                        self.voter.reset()

                    if self.voter.is_reliable():

                        changed = self.voter.has_changed(
                            self.previous_matrix
                        )

                        if changed:

                            self.publish_result()

                            self.paper_detector.set_reference(
                                self.warp_grid(image),
                                self.rows,
                                self.cols
                            )

                            self.occlusion.set_reference(
                                self.warp_grid(image),
                                self.rows,
                                self.cols
                            )

                        self.voter.reset()

            else:

                self.stable_track_count = 0
                self.voter.reset()

        return self.make_scene()

    def get_statistics(self):

        ratio = (
            self.detection_count /
            max(1, self.frame_count)
        ) * 100

        return {

            "frames": self.frame_count,

            "detections": self.detection_count,

            "detection_ratio": ratio,

            "reads": self.read_count,

            "searches": self.search_count,

            "paper_replacements":
                self.paper_replacement_count,

            "tracking_points": (
                len(self.tracker.points)
                if self.tracker.points is not None
                else 0
            ),

            "tracking_error": self.tracker.error
        }
