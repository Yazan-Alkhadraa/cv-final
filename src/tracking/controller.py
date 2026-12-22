"""T4 (Student D). Baseline: full detection on every frame, no tracking. Replace the body, keep the API."""
from ..contracts import Scene, TrackState


class TrackingController:
    def __init__(self, detector, reader, searcher, words):
        self.detector, self.reader, self.searcher, self.words = detector, reader, searcher, words
        self.reset()

    def reset(self):
        self.matches, self.version = (), 0

    def step(self, frame):
        det = self.detector.detect(frame.image)
        if det is None:
            return Scene(TrackState.SEARCH)
        if not self.matches:
            best_rotation = self.reader._read_rotations(
                det.warped,
                det.rows,
                det.cols,
                self.searcher,
                self.words
            )

            _, _, matrix, matches = best_rotation
            self.matches = tuple(matches)
            self.version += 1
            
            print("\n=== Words ===", flush=True)
            for match in self.matches:
                print(f"{match.word} | {match.status.value} | {match.cells}", flush=True)
        return Scene(TrackState.TRACK, det.H_inv, det.rows, det.cols, self.matches,
                     result_version=self.version)
