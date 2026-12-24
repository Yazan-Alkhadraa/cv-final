"""Explicit SEARCH -> LOCK -> READ -> TRACK state machine."""
from ..contracts import TrackState


class StateMachine:
    def __init__(self, stable_frames=10):
        self.stable_frames = int(stable_frames)
        self.reset()

    def reset(self):
        self.state = TrackState.SEARCH
        self.stable_count = 0

    def update(
        self,
        paper_found=False,
        tracking_ok=False,
        stable=False,
        blurry=False,
        reading_done=False,
        matrix_changed=False,
        paper_changed=False,
    ):
        if self.state == TrackState.SEARCH:
            if paper_found:
                self.stable_count = 0
                self.state = TrackState.LOCK

        elif self.state == TrackState.LOCK:
            if not tracking_ok:
                self.state = TrackState.LOST
                self.stable_count = 0
            elif paper_changed:
                self.reset()
            elif stable and not blurry:
                self.stable_count += 1
                if self.stable_count >= self.stable_frames:
                    self.state = TrackState.READ
                    self.stable_count = 0
            else:
                self.stable_count = 0

        elif self.state == TrackState.READ:
            if not tracking_ok:
                self.state = TrackState.LOST
            elif paper_changed:
                self.reset()
            elif blurry or not stable:
                self.state = TrackState.LOCK
                self.stable_count = 0
            elif reading_done:
                self.state = TrackState.TRACK
                self.stable_count = 0

        elif self.state == TrackState.TRACK:
            if not tracking_ok:
                self.state = TrackState.LOST
            elif paper_changed:
                self.reset()
            elif matrix_changed:
                self.state = TrackState.LOCK
                self.stable_count = 0

        elif self.state == TrackState.LOST:
            self.reset()

        return self.state

    def can_read(self):
        return self.state == TrackState.READ
