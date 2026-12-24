import json
import numpy as np
import cv2
from src.app import LiveLoop, draw_hud
from src.contracts import Scene, TrackState
from src.render.renderer import AROverlayRenderer
from src.video.source import VideoSource
from tests.test_source import make_images


class DummyController:
    def __init__(self):
        self.resets, self.seen = 0, []

    def step(self, frame):
        self.seen.append(frame.index)
        return Scene(TrackState.TRACK)

    def reset(self):
        self.resets += 1


def make_loop(tmp_path, count=6, **kw):
    src = VideoSource(str(make_images(tmp_path / "f", count, (320, 240))))
    ctrl = DummyController()
    loop = LiveLoop(src, ctrl, AROverlayRenderer(), show=False, snapshot_dir=tmp_path / "snaps",
                    timing_path=str(tmp_path / "timing.json"), **kw)
    return loop, ctrl


def test_runs_to_the_end_and_writes_timing(tmp_path):
    loop, ctrl = make_loop(tmp_path)
    summary = loop.run()
    assert ctrl.seen == [0, 1, 2, 3, 4, 5]
    assert summary["frames"] == 6 and summary["median_fps"] > 0
    saved = json.loads((tmp_path / "timing.json").read_text())
    assert set(saved["stage_median_ms"]) == {"capture", "process", "render", "hud", "display"}
    assert saved["source"]["kind"] == "folder"


def test_max_frames_stops_early(tmp_path):
    loop, ctrl = make_loop(tmp_path, count=6, max_frames=3)
    assert loop.run()["frames"] == 3 and ctrl.seen == [0, 1, 2]


def test_timing_is_written_even_when_processing_fails(tmp_path):
    loop, ctrl = make_loop(tmp_path)
    ctrl.step = lambda frame: (_ for _ in ()).throw(RuntimeError("boom"))
    try:
        loop.run()
    except RuntimeError:
        pass
    assert (tmp_path / "timing.json").exists()


def test_keys(tmp_path):
    loop, ctrl = make_loop(tmp_path)
    assert loop.handle_key(ord("p")) and loop.paused
    assert loop.handle_key(ord(" ")) and not loop.paused
    assert loop.hud and loop.handle_key(ord("h")) and not loop.hud
    assert loop.handle_key(ord("r")) and ctrl.resets == 1
    assert loop.handle_key(-1) and loop.handle_key(255)         # no key pressed
    assert not loop.handle_key(ord("q")) and not loop.handle_key(27)


def test_snapshot_saves_the_raw_frame_and_a_json_record(tmp_path):
    loop, _ = make_loop(tmp_path, label="rot45 dim")
    loop._step()
    path = loop.save_snapshot()
    assert path.exists()
    saved = cv2.imread(str(path))
    assert np.array_equal(saved, loop.frame.image)               # no HUD or overlay burned in
    record = json.loads(path.with_suffix(".json").read_text())
    assert record["label"] == "rot45 dim" and record["frame_index"] == 0
    assert record["state"] == "TRACK" and record["source"]["kind"] == "folder"


def test_snapshot_with_no_frame_yet_does_nothing(tmp_path):
    loop, _ = make_loop(tmp_path)
    assert loop.save_snapshot() is None


def test_label_key_uses_the_prompt(tmp_path):
    loop, _ = make_loop(tmp_path, prompt=lambda text: "  far, shadow  ")
    loop.handle_key(ord("l"))
    assert loop.label == "far, shadow"


def test_pause_holds_the_frame(tmp_path):
    loop, ctrl = make_loop(tmp_path)
    loop._step()
    loop.handle_key(ord("p"))
    for _ in range(3):
        loop._wait(1)
    assert ctrl.seen == [0]


def test_hud_gets_its_own_strip_below_the_view():
    view = np.full((720, 1280, 3), 7, np.uint8)
    lines = ["FPS 24.0", "ms: capture 5.0 process 10.0", "camera 0: 1280x720"]
    out = draw_hud(view, lines)
    assert out.shape[1] == 1280 and out.shape[0] > 720
    assert np.array_equal(out[:720], view)
    assert out[720:].min() == 25 and out[720:].max() > 25
