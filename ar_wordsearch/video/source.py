"""T1 point 1 (Student A). One interface for a camera, a video file and a folder of images.

    with VideoSource("0", mirror=True) as src:      # or "clip.mp4" or "data/snapshots"
        for frame in src:                            # Frame(image BGR, index, timestamp)
            ...

Camera notes (see docs): webcams often default to uncompressed YUYV, which is slow at 720p, so MJPG is
requested first.  Drivers ignore settings silently, so every setting is read back and a mismatch is
recorded in `warnings`.  Never trust CAP_PROP_FPS: measure (tools/probe_camera.py).
"""
from __future__ import annotations
import logging
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
import cv2
from ..contracts import Frame

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}
BACKENDS = {"auto": "CAP_ANY", "dshow": "CAP_DSHOW", "msmf": "CAP_MSMF", "v4l2": "CAP_V4L2",
            "avfoundation": "CAP_AVFOUNDATION", "gstreamer": "CAP_GSTREAMER", "ffmpeg": "CAP_FFMPEG"}


class SourceError(RuntimeError):
    """The source cannot be opened or read. The message says what to check."""


def fourcc_to_int(code: str) -> int:
    code = (code + "    ")[:4]
    return ord(code[0]) | ord(code[1]) << 8 | ord(code[2]) << 16 | ord(code[3]) << 24


def fourcc_to_str(value) -> str:
    value = int(value or 0)
    return "".join(chr((value >> (8 * i)) & 0xFF) for i in range(4)) if value > 0 else ""


def backend_flag(name: str) -> int:
    attr = BACKENDS.get(name.lower())
    if attr is None:
        raise SourceError(f"unknown backend {name!r}; choose one of {', '.join(BACKENDS)}")
    flag = getattr(cv2, attr, None)
    if flag is None:
        raise SourceError(f"backend {name!r} is not available in this OpenCV build")
    return flag


def timed_read(cap):
    """Like cap.read(), but split into (ok, image, wait_s, decode_s).

    wait   = grab(): blocked until the driver delivers a frame (camera / USB / USB-IP side).
    decode = retrieve(): MJPG -> BGR conversion done by OpenCV.
    Objects without grab/retrieve (test fakes) fall back to read() and report decode = 0.
    """
    t0 = time.perf_counter()
    if hasattr(cap, "grab") and hasattr(cap, "retrieve"):
        if not cap.grab():
            return False, None, time.perf_counter() - t0, 0.0
        t1 = time.perf_counter()
        ok, image = cap.retrieve()
        return ok, image, t1 - t0, time.perf_counter() - t1
    ok, image = cap.read()
    return ok, image, time.perf_counter() - t0, 0.0


def set_dynamic_framerate(index: int, enabled: bool):
    """Linux only: switch the V4L2 control `exposure_dynamic_framerate` with v4l2-ctl.

    When it is ON, many webcams halve the frame rate (30 -> 15) in dim light.
    Returns True (done), False (v4l2-ctl refused: control missing?) or None (not Linux / no v4l2-ctl).
    The setting lives in the device and may reset when the camera is re-attached (usbipd).
    """
    exe = shutil.which("v4l2-ctl")
    if not sys.platform.startswith("linux") or exe is None:
        return None
    try:
        done = subprocess.run([exe, "-d", f"/dev/video{int(index)}",
                               f"--set-ctrl=exposure_dynamic_framerate={int(enabled)}"],
                              capture_output=True, timeout=3)
        return done.returncode == 0
    except Exception:
        return None


def open_camera(index: int, size=(1280, 720), backend="auto", fourcc="MJPG", fps=30, buffer_size=4):
    """Open a camera and apply settings in the order that works best: format, size, rate, buffer.

    Returns (capture, report). report["warnings"] lists every setting the camera did not honour.
    """
    cap = cv2.VideoCapture(int(index), backend_flag(backend))
    if not cap.isOpened():
        cap.release()
        raise SourceError(f"cannot open camera {index} (backend {backend}). Is it in use by another program? "
                          f"Try --backend dshow (Windows), v4l2 (Linux) or another index.")
    want_fourcc = "" if not fourcc or fourcc.lower() == "none" else fourcc.upper()
    if want_fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_to_int(want_fourcc))   # before the size: many drivers care
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    if fps:
        cap.set(cv2.CAP_PROP_FPS, fps)
    if buffer_size:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)     # only helps some backends; harmless elsewhere

    actual = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    actual_fourcc = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))
    warnings = []
    if actual != tuple(size):
        warnings.append(f"asked for {size[0]}x{size[1]} but the camera gives {actual[0]}x{actual[1]}")
    if want_fourcc and actual_fourcc.upper() != want_fourcc:
        warnings.append(f"asked for {want_fourcc} but the camera gives {actual_fourcc or 'unknown'}: "
                        f"low FPS is likely at 720p (try another --backend)")
    try:
        backend_name = cap.getBackendName()
    except Exception:           # older builds
        backend_name = backend
    report = dict(backend=backend_name, width=actual[0], height=actual[1], fourcc=actual_fourcc,
                  fps_reported=float(cap.get(cv2.CAP_PROP_FPS) or 0.0), warnings=warnings)
    return cap, report


class LatestFrameGrabber(threading.Thread):
    """Reads a capture in the background and keeps only the newest frame, so a slow consumer never
    sees old frames. Works with any object that has read() -> (ok, image).

    A failed read (e.g. "select() timeout") is retried; the grabber gives up only after
    `max_failures` failures in a row."""

    def __init__(self, cap, max_failures: int = 5):
        super().__init__(daemon=True, name="frame-grabber")
        self.cap, self.max_failures = cap, max_failures
        self.seq = 0                                   # frames captured so far
        self.last_timing = {}                          # cam_wait / decode of the newest frame (seconds)
        self.rate_window = 1.0                         # seconds per camera-FPS measurement
        self._rate_t, self._rate_seq, self._rate_value = None, 0, 0.0
        self._cond = threading.Condition()
        self._frame, self._stamp, self._failed = None, 0.0, False
        self._halt = threading.Event()

    def run(self):
        failures = 0
        while not self._halt.is_set():
            ok, image, wait, decode = timed_read(self.cap)
            stamp = time.perf_counter()
            with self._cond:
                if ok:
                    failures = 0
                    self._frame, self._stamp, self.seq = image, stamp, self.seq + 1
                    self.last_timing = dict(cam_wait=wait, decode=decode)
                    self._cond.notify_all()
                    continue
                failures += 1
                if failures >= self.max_failures:
                    self._failed = True
                    self._cond.notify_all()
                    return
            time.sleep(0.02)                           # transient failure: pause, then try again

    def rate(self) -> float:
        """Frames per second the CAMERA really delivers (independent of how slow the consumer is).

        Counter based: frames captured during the last >= 1 s window / window length. (Per-frame
        timestamps taken inside this thread are skewed when the main thread keeps the GIL busy.)
        """
        now = time.perf_counter()
        with self._cond:
            if self._rate_t is None:
                self._rate_t, self._rate_seq = now, self.seq
            elif now - self._rate_t >= self.rate_window:
                self._rate_value = (self.seq - self._rate_seq) / (now - self._rate_t)
                self._rate_t, self._rate_seq = now, self.seq
            return self._rate_value

    def latest(self, after: int, timeout: float):
        """Wait for a frame newer than `after`. Returns (image, stamp, seq) or None on failure/timeout."""
        with self._cond:
            self._cond.wait_for(lambda: self.seq > after or self._failed or self._halt.is_set(), timeout)
            if self.seq > after:
                return self._frame, self._stamp, self.seq
            return None

    def stop(self):
        self._halt.set()
        with self._cond:
            self._cond.notify_all()
        self.join(timeout=1.0)


class VideoSource:
    """Camera index ("0"), video file / stream URL, or a folder of images, behind one interface."""

    def __init__(self, source, mirror=False, size=(1280, 720), loop=False, *, backend="auto",
                 fourcc="MJPG", fps=30, buffer_size=4, threaded=False, read_timeout=2.0,
                 fallback=True, fix_dynamic_fps=False, max_failures=5):
        self.source, self.mirror, self.loop = str(source), mirror, loop
        self.read_timeout, self.index, self.warnings = read_timeout, 0, []
        self._files, self._cap, self._grabber, self._seq = None, None, None, 0
        self._info = {}
        self.max_failures, self.last_timing, self._threaded = max_failures, {}, False
        path = Path(self.source)
        if path.is_dir():
            self.kind = "folder"
            self._open_folder(path)
        elif self.source.isdigit():
            self.kind = "camera"
            if fix_dynamic_fps and set_dynamic_framerate(int(self.source), False) is False:
                self.warnings.append("could not switch off exposure_dynamic_framerate (v4l2-ctl refused)")
            self._cap, report = self._open_camera_checked(size, backend, fourcc, fps, buffer_size, fallback)
            self.warnings += report.pop("warnings")
            self._info = report
            for message in self.warnings:
                log.warning("camera %s: %s", self.source, message)
            if threaded:
                self._threaded = True
                self._grabber = LatestFrameGrabber(self._cap)
                self._grabber.start()
        else:
            self.kind = "video"
            self._open_video(path)

            # Enable background reading for live network streams only.
            is_live_stream = "://" in self.source
            if threaded and is_live_stream:
                self._threaded = True
                self._grabber = LatestFrameGrabber(self._cap)
                self._grabber.start()

    def _open_camera_checked(self, size, backend, fourcc, fps, buffer_size, fallback):
        """Open the camera and PROVE it delivers frames; otherwise step down 1280x720 -> 960x540 -> 640x480."""
        sizes = [tuple(size)]
        if fallback:
            sizes += [s for s in ((1280, 720), (960, 540), (640, 480)) if s[0] < size[0]]
        notes = []
        for candidate in sizes:
            cap, report = open_camera(int(self.source), candidate, backend, fourcc, fps, buffer_size)
            if any(cap.read()[0] for _ in range(2)):
                report["warnings"] = notes + report["warnings"]
                return cap, report
            cap.release()
            notes.append(f"{candidate[0]}x{candidate[1]} opened but delivered no frames")
        raise SourceError(f"camera {self.source} opens but delivers no frames ({'; '.join(notes)}). "
                          f"Try --size 640x480, another --backend, or re-attach it with usbipd.")

    # ---- opening ----
    def _open_folder(self, path: Path):
        self._files = sorted(p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        if not self._files:
            raise SourceError(f"no images found in folder {str(path)!r} (looking for "
                              f"{', '.join(sorted(IMAGE_SUFFIXES))})")
        first = cv2.imread(str(self._files[0]))
        if first is None:
            raise SourceError(f"cannot read image {str(self._files[0])!r}")
        self._info = dict(width=first.shape[1], height=first.shape[0], count=len(self._files))

    def _open_video(self, path: Path):
        if not path.exists() and "://" not in self.source:
            raise SourceError(f"video file not found: {self.source!r}")
        self._cap = cv2.VideoCapture(self.source)
        if not self._cap.isOpened():
            self._cap.release()
            raise SourceError(f"cannot open video {self.source!r} (unsupported codec or damaged file)")
        self._info = dict(width=int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          height=int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                          fps_reported=float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0),
                          count=int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

    # ---- reading ----
    def read(self):
        """Next Frame, or None at the end of the source. Applies --mirror before anyone sees the image."""
        got = self._grab()
        if got is None:
            return None
        image, stamp = got
        if self.mirror:
            image = cv2.flip(image, 1)      # un-mirror first, or the letters are unreadable
        frame = Frame(image, self.index, stamp)
        self.index += 1
        return frame

    def _grab(self):
        if self.kind == "folder":
            i = self.index
            if i >= len(self._files):
                if not self.loop:
                    return None
                i %= len(self._files)
            image = cv2.imread(str(self._files[i]))
            if image is None:
                raise SourceError(f"cannot read image {str(self._files[i])!r}")
            return image, time.perf_counter()
        if self._grabber is not None:
            got = self._grabber.latest(self._seq, self.read_timeout)
            if got is None:
                raise SourceError("camera stopped delivering frames (no new frame within "
                                  f"{self.read_timeout:g} s). Check the USB/IP link and the lighting.")
            image, stamp, self._seq = got
            self.last_timing = dict(self._grabber.last_timing)
            return image, stamp
        if self.kind == "camera":
            for _ in range(self.max_failures):
                ok, image, wait, decode = timed_read(self._cap)
                if ok:
                    self.last_timing = dict(cam_wait=wait, decode=decode)
                    return image, time.perf_counter()
            raise SourceError(f"camera stopped delivering frames ({self.max_failures} failed reads in a row, "
                              f"e.g. 'select() timeout'). Check the USB/IP link; try a smaller --size.")
        ok, image = self._cap.read()
        if not ok and self.kind == "video" and self.loop and self.index > 0:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, image = self._cap.read()
        return (image, time.perf_counter()) if ok else None

    @property
    def dropped(self) -> int:
        """Frames the background grabber captured but the consumer never received (threaded camera only)."""
        return max(0, self._grabber.seq - self.index) if self._grabber is not None else 0

    @property
    def camera_fps(self) -> float:
        """Real delivery rate of the camera (threaded mode only; 0.0 otherwise)."""
        return self._grabber.rate() if self._grabber is not None else 0.0

    # ---- information ----
    def info(self) -> dict:
        data = dict(source=self.source, kind=self.kind, mirror=self.mirror, threaded=self._threaded,
                    warnings=list(self.warnings), **self._info)
        return data

    def describe(self) -> str:
        i = self._info
        text = f"{self.kind} {self.source}: {i.get('width')}x{i.get('height')}"
        if self.kind == "camera":
            text += f" {i.get('fourcc') or '?'} via {i.get('backend')}"
            text += " threaded" if self._grabber is not None else ""
        elif self.kind == "folder":
            text += f", {i.get('count')} images"
        elif i.get("count"):
            text += f", {i['count']} frames"
        return text + (", mirrored" if self.mirror else "")

    # ---- lifecycle ----
    def release(self):
        if self._grabber is not None:
            self._grabber.stop()
            self._grabber = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __iter__(self):
        return self

    def __next__(self):
        frame = self.read()
        if frame is None:
            raise StopIteration
        return frame

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
