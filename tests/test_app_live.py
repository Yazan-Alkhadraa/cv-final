"""The live loop must keep a single-image source visible while async state advances."""
import numpy as np

from src.app import LiveLoop
from src.contracts import Frame, Scene, TrackState


class SingleFrameSource:
    def __init__(self):
        self._frame = Frame(np.zeros((48, 64, 3), dtype=np.uint8), 0, 1.0)
        self._reads = 0
        self.released = False

    def read(self):
        self._reads += 1
        return self._frame if self._reads == 1 else None

    def release(self):
        self.released = True

    def describe(self):
        return "one test image"

    def info(self):
        return {"kind": "image"}


class AdvancingController:
    def __init__(self):
        self.calls = 0
        self.closed = False

    def step(self, _frame):
        self.calls += 1
        return Scene(TrackState.TRACK, result_version=self.calls)

    def reset(self):
        pass

    def close(self):
        self.closed = True

    def get_statistics(self):
        return {"state": "TRACK", "frames": self.calls}


class IdentityRenderer:
    def render(self, image, _scene, _fps):
        return image.copy()


def test_single_image_is_revisited_until_user_quits(monkeypatch, tmp_path):
    import cv2

    source = SingleFrameSource()
    controller = AdvancingController()
    loop = LiveLoop(source, controller, IdentityRenderer(), show=True, hud=False,
                    timing_path=str(tmp_path / "timing.json"))
    keys = iter([-1, -1, -1, ord("q")])
    loop._wait = lambda _delay: next(keys)
    monkeypatch.setattr(cv2, "destroyAllWindows", lambda: None)

    summary = loop.run()

    assert summary["tracking"] == {"state": "TRACK", "frames": 4}
    assert controller.calls == 4  # initial image plus three reuses after EOF
    assert source.released
    assert controller.closed
    assert (tmp_path / "timing.json").is_file()
