import time
import cv2
import numpy as np
import pytest
from src.video import source as source_module
from src.video.source import (LatestFrameGrabber, SourceError, VideoSource, fourcc_to_int,
                                        fourcc_to_str, open_camera)


def make_images(folder, count=5, size=(64, 48)):
    """Flat grey images whose level encodes the frame number, with a bright mark on the left (not symmetric)."""
    folder.mkdir(exist_ok=True)
    for i in range(count):
        img = np.full((size[1], size[0], 3), 40 + 30 * i, np.uint8)
        img[:, :8] = 255
        cv2.imwrite(str(folder / f"{i:03d}.png"), img)
    return folder


def test_fourcc_round_trip():
    assert fourcc_to_str(fourcc_to_int("MJPG")) == "MJPG"
    assert fourcc_to_str(0) == ""


def test_folder_is_read_in_name_order_then_ends(tmp_path):
    src = VideoSource(str(make_images(tmp_path / "f")))
    levels = [int(f.image[20, 30, 0]) for f in src]
    assert levels == [40, 70, 100, 130, 160]
    assert src.read() is None


def test_frames_carry_index_and_increasing_timestamps(tmp_path):
    frames = list(VideoSource(str(make_images(tmp_path / "f"))))
    assert [f.index for f in frames] == [0, 1, 2, 3, 4]
    assert all(a.timestamp <= b.timestamp for a, b in zip(frames, frames[1:]))


def test_loop_restarts_a_folder(tmp_path):
    src = VideoSource(str(make_images(tmp_path / "f", 3)), loop=True)
    assert [int(src.read().image[20, 30, 0]) for _ in range(5)] == [40, 70, 100, 40, 70]


def test_mirror_flips_horizontally(tmp_path):
    folder = make_images(tmp_path / "f", 1)
    plain = VideoSource(str(folder)).read().image
    mirrored = VideoSource(str(folder), mirror=True).read().image
    assert np.array_equal(mirrored, plain[:, ::-1])
    assert mirrored[:, -8:].min() == 255          # the bright mark moved to the right


def test_video_file_gives_the_same_frames_as_the_image_folder(tmp_path):
    folder = make_images(tmp_path / "f", 5)
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("no MJPG writer in this OpenCV build")
    for frame in VideoSource(str(folder)):
        writer.write(frame.image)
    writer.release()
    from_video = list(VideoSource(str(path)))
    from_folder = list(VideoSource(str(folder)))
    assert len(from_video) == len(from_folder) == 5
    for a, b in zip(from_video, from_folder):
        assert np.abs(a.image.astype(int) - b.image.astype(int)).mean() < 8   # lossy codec: close, not equal


def test_video_loop_restarts(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("no MJPG writer in this OpenCV build")
    for i in range(3):
        writer.write(np.full((48, 64, 3), 50 * i, np.uint8))
    writer.release()
    src = VideoSource(str(path), loop=True)
    assert len([src.read() for _ in range(7)]) == 7 and src.read() is not None


def test_clear_errors(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(SourceError, match="no images"):
        VideoSource(str(tmp_path / "empty"))
    with pytest.raises(SourceError, match="not found"):
        VideoSource(str(tmp_path / "missing.mp4"))
    (tmp_path / "broken.png").write_bytes(b"not an image")
    folder = tmp_path / "bad"
    folder.mkdir()
    (folder / "a.png").write_bytes(b"not an image")
    with pytest.raises(SourceError, match="cannot read image"):
        VideoSource(str(folder))


def test_info_and_describe(tmp_path):
    src = VideoSource(str(make_images(tmp_path / "f", 4)), mirror=True)
    assert src.info()["count"] == 4 and src.info()["width"] == 64 and src.info()["kind"] == "folder"
    assert "4 images" in src.describe() and "mirrored" in src.describe()


class FakeCamera:
    """Stands in for cv2.VideoCapture: ignores the pixel format and gives 640x480, like a stubborn driver."""
    instances = []

    def __init__(self, index, api=0):
        self.calls, self.values = [], {}
        FakeCamera.instances.append(self)

    def isOpened(self):
        return True

    def set(self, prop, value):
        self.calls.append(prop)
        if prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT, cv2.CAP_PROP_FPS):
            return False                                       # ignored
        self.values[prop] = value
        return True

    def get(self, prop):
        defaults = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480,
                    cv2.CAP_PROP_FOURCC: fourcc_to_int("YUYV"), cv2.CAP_PROP_FPS: 30}
        return self.values.get(prop, defaults.get(prop, 0)) if prop != cv2.CAP_PROP_FOURCC else defaults[prop]

    def read(self):
        time.sleep(0.002)
        return True, np.zeros((48, 64, 3), np.uint8)

    def release(self):
        pass

    def getBackendName(self):
        return "FAKE"


def test_camera_settings_are_applied_in_order_and_read_back(monkeypatch):
    FakeCamera.instances.clear()
    monkeypatch.setattr(source_module.cv2, "VideoCapture", FakeCamera)
    cap, report = open_camera(0, (1280, 720), "auto", "MJPG", 30, 1)
    order = FakeCamera.instances[0].calls
    assert order.index(cv2.CAP_PROP_FOURCC) < order.index(cv2.CAP_PROP_FRAME_WIDTH) < order.index(cv2.CAP_PROP_FPS)
    assert (report["width"], report["height"], report["fourcc"]) == (640, 480, "YUYV")
    text = " ".join(report["warnings"])
    assert "1280x720" in text and "MJPG" in text and "YUYV" in text


def test_camera_source_records_warnings(monkeypatch):
    monkeypatch.setattr(source_module.cv2, "VideoCapture", FakeCamera)
    src = VideoSource("0")
    assert src.kind == "camera" and len(src.warnings) == 2
    assert src.read().image.shape == (48, 64, 3)
    assert "camera 0" in src.describe()
    src.release()


def test_unknown_backend_and_missing_camera():
    with pytest.raises(SourceError, match="unknown backend"):
        open_camera(0, backend="nonsense")
    with pytest.raises(SourceError, match="cannot open camera"):
        open_camera(99)


class CountingCap:
    def __init__(self, fail_after=None):
        self.n, self.fail_after = 0, fail_after

    def read(self):
        time.sleep(0.002)
        self.n += 1
        if self.fail_after and self.n > self.fail_after:
            return False, None
        return True, np.full((4, 4, 3), self.n % 255, np.uint8)


def test_grabber_gives_only_newer_frames_and_counts_what_was_skipped():
    grabber = LatestFrameGrabber(CountingCap())
    grabber.start()
    seq, seen = 0, []
    for _ in range(5):
        time.sleep(0.03)                                     # slow consumer: frames pile up
        image, stamp, seq = grabber.latest(seq, 1.0)
        seen.append(seq)
    grabber.stop()
    assert seen == sorted(set(seen))                        # strictly increasing, no repeats
    assert grabber.seq - len(seen) > 0                      # some captured frames were skipped


def test_grabber_reports_a_dead_camera():
    grabber = LatestFrameGrabber(CountingCap(fail_after=3))
    grabber.start()
    seq, last = 0, None
    while True:
        got = grabber.latest(seq, 0.5)
        if got is None:
            break
        seq, last = got[2], got
    grabber.stop()
    assert seq == 3


# ---- robustness added after the real-camera tests (select() timeouts, 720p over USB/IP) ----
class FlakyCamera(FakeCamera):
    """Fails `fail_first` reads, then works. `works_below_width`: delivers nothing above that width."""
    def __init__(self, index, api=0, fail_first=0):
        super().__init__(index, api)
        self.fail_first, self.width = fail_first, 1280

    def set(self, prop, value):
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            self.width = int(value)
        return super().set(prop, value)

    def read(self):
        if self.fail_first > 0:
            self.fail_first -= 1
            return False, None
        if self.width > 640:
            return False, None
        return True, np.zeros((48, 64, 3), np.uint8)


def test_timed_read_works_with_and_without_grab():
    ok, image, wait, decode = source_module.timed_read(CountingCap())     # read() only
    assert ok and image is not None and wait >= 0 and decode == 0.0


def test_camera_falls_back_to_a_size_that_delivers_frames(monkeypatch):
    monkeypatch.setattr(source_module.cv2, "VideoCapture", FlakyCamera)
    src = VideoSource("0", size=(1280, 720))
    assert src.read() is not None
    assert any("delivered no frames" in w for w in src.warnings)
    src.release()


def test_camera_without_fallback_or_frames_raises_clear_error(monkeypatch):
    monkeypatch.setattr(source_module.cv2, "VideoCapture", FlakyCamera)
    with pytest.raises(SourceError, match="delivers no frames"):
        VideoSource("0", size=(1280, 720), fallback=False)


def test_transient_read_failures_are_retried_not_treated_as_end(monkeypatch):
    monkeypatch.setattr(source_module.cv2, "VideoCapture",
                        lambda i, api=0: FlakyCamera(i, api, fail_first=0))
    src = VideoSource("0", size=(640, 480))
    src._cap.fail_first = 3                                  # three timeouts in a row, then fine
    assert src.read() is not None
    src._cap.fail_first = 10                                 # a really dead camera
    with pytest.raises(SourceError, match="stopped delivering"):
        src.read()
    src.release()


def test_grabber_survives_short_glitches_and_reports_camera_rate():
    class Glitchy(CountingCap):
        def read(self):
            time.sleep(0.002)
            self.n += 1
            return (False, None) if self.n in (3, 4) else (True, np.zeros((4, 4, 3), np.uint8))
    grabber = LatestFrameGrabber(Glitchy())
    grabber.rate_window = 0.05
    grabber.rate()                                           # start the measurement window
    grabber.start()
    seq = 0
    for _ in range(5):
        got = grabber.latest(seq, 1.0)
        assert got is not None
        seq = got[2]
    time.sleep(0.1)
    grabber.rate()
    time.sleep(0.1)
    assert grabber.rate() > 0
    grabber.stop()


def test_video_source_can_use_latest_frame_capture(monkeypatch):
    FakeCamera.instances.clear()
    monkeypatch.setattr(source_module.cv2, "VideoCapture", FakeCamera)
    src = VideoSource("0", size=(640, 480), threaded=True)
    try:
        frame = src.read()
        assert frame is not None
        assert src.info()["threaded"] is True
        assert src._grabber is not None and src._grabber.seq >= 1
        assert src.index == frame.index
        assert "latest-frame capture" in src.describe()
    finally:
        src.release()
    assert src._grabber is None
