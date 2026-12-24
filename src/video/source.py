
"""T1: Unified source for image folders, images, video files and cameras."""

import time
import threading
from pathlib import Path

import cv2

from ..contracts import Frame


# ---------------------------------------------------------------------
# Errors and FOURCC helpers
# ---------------------------------------------------------------------

class SourceError(RuntimeError):
    """Raised when a video source cannot be opened or read."""


def fourcc_to_int(value):
    """Convert a four-character codec name into an OpenCV FOURCC integer."""
    if not isinstance(value, str) or len(value) != 4:
        raise ValueError("FOURCC must contain exactly four characters")
    return cv2.VideoWriter_fourcc(*value)


def fourcc_to_str(value):
    """Convert an OpenCV FOURCC integer into a readable codec name."""
    value = int(value)

    if value == 0:
        return ""

    return "".join(
        chr((value >> (8 * i)) & 0xFF)
        for i in range(4)
    )


# ---------------------------------------------------------------------
# Timed camera reads
# ---------------------------------------------------------------------

def timed_read(cap):
    """
    Read one frame and measure waiting and decoding time.

    Returns:
        (success, image, wait_seconds, decode_seconds)

    If the capture object does not support grab/retrieve, read() is used.
    """
    if not hasattr(cap, "grab") or not hasattr(cap, "retrieve"):
        start = time.perf_counter()
        ok, image = cap.read()
        wait = time.perf_counter() - start
        return ok, image, wait, 0.0

    start = time.perf_counter()
    grabbed = cap.grab()
    wait = time.perf_counter() - start

    if not grabbed:
        return False, None, wait, 0.0

    start = time.perf_counter()
    ok, image = cap.retrieve()
    decode = time.perf_counter() - start

    return ok, image, wait, decode


# ---------------------------------------------------------------------
# Camera opening and configuration
# ---------------------------------------------------------------------

def _backend_value(backend):
    backends = {
        "auto": cv2.CAP_ANY,
        "any": cv2.CAP_ANY,
        "dshow": cv2.CAP_DSHOW,
        "msmf": cv2.CAP_MSMF,
        "v4l2": cv2.CAP_V4L2,
    }

    name = str(backend).lower()

    if name not in backends:
        raise SourceError(f"unknown backend: {backend}")

    return backends[name]


def open_camera(
    index,
    size=(1280, 720),
    backend="auto",
    fourcc="MJPG",
    fps=30,
    buffer_size=1,
):
    """
    Open and configure a camera.

    Returns:
        (VideoCapture, report_dictionary)
    """
    api = _backend_value(backend)

    try:
        cap = cv2.VideoCapture(int(index), api)
    except Exception as exc:
        raise SourceError(f"cannot open camera {index}: {exc}") from exc

    if not cap.isOpened():
        cap.release()
        raise SourceError(f"cannot open camera {index}")

    warnings = []

    # Apply codec before resolution and FPS.
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, fourcc_to_int(fourcc))

    if size is not None:
        requested_width, requested_height = size
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, requested_height)

    if fps is not None:
        cap.set(cv2.CAP_PROP_FPS, fps)

    if buffer_size is not None:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)

    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fourcc = fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC))

    if size is not None and (
        actual_width != size[0] or actual_height != size[1]
    ):
        warnings.append(
            f"Requested {size[0]}x{size[1]}, "
            f"camera provides {actual_width}x{actual_height}"
        )

    if fourcc and actual_fourcc != fourcc:
        warnings.append(
            f"Requested FOURCC {fourcc}, camera provides {actual_fourcc}"
        )

    report = {
        "width": actual_width,
        "height": actual_height,
        "fourcc": actual_fourcc,
        "fps": cap.get(cv2.CAP_PROP_FPS),
        "backend": backend,
        "warnings": warnings,
    }

    return cap, report


# ---------------------------------------------------------------------
# Main video source
# ---------------------------------------------------------------------

class VideoSource:
    IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}

    def __init__(
        self,
        source: str,
        mirror: bool = False,
        size=(1280, 720),
        loop=False,
        fallback=True,
    ):
        self.source = str(source)
        self.mirror = mirror
        self.loop = loop
        self.index = 0

        self.files = None
        self.cap = None
        self._cap = None

        self.kind = None
        self.warnings = []
        self._consecutive_failures = 0
        self._max_read_failures = 5

        path = Path(self.source)

        # A folder of images.
        if path.is_dir():
            self.kind = "folder"
            self.files = sorted(
                p for p in path.iterdir()
                if p.suffix.lower() in self.IMAGE_EXTENSIONS
            )

            if not self.files:
                raise SourceError(f"no images found in {path}")

            for image_path in self.files:
                image = cv2.imread(str(image_path))
                if image is None:
                    raise SourceError(
                        f"cannot read image: {image_path}"
                    )

            self._set_image_info()
            return

        # A single image.
        if path.is_file() and path.suffix.lower() in self.IMAGE_EXTENSIONS:
            image = cv2.imread(str(path))

            if image is None:
                raise SourceError(f"cannot read image: {path}")

            self.kind = "image"
            self.files = [path]
            self._set_image_info()
            return

        # A camera source.
        if self.source.isdigit():
            self.kind = "camera"
            self._open_camera_source(
                int(self.source),
                size,
                fallback,
            )
            return

        # A video file.
        if not path.is_file():
            raise SourceError(f"source not found: {self.source}")

        self.kind = "video"
        self.cap = cv2.VideoCapture(self.source)

        if not self.cap.isOpened():
            self.cap.release()
            self.cap = None
            raise SourceError(f"cannot open source {self.source!r}")

        self._cap = self.cap

    def _set_image_info(self):
        image = cv2.imread(str(self.files[0]))

        if image is None:
            raise SourceError(
                f"cannot read image: {self.files[0]}"
            )

        self._width = image.shape[1]
        self._height = image.shape[0]

    def _open_camera_source(self, index, size, fallback):
        cap, report = open_camera(index, size=size)
        self.warnings.extend(report["warnings"])

        ok, image, _, _ = timed_read(cap)

        if ok and image is not None:
            self.cap = cap
            self._cap = cap
            return

        cap.release()

        if not fallback:
            raise SourceError(
                f"camera {index} delivers no frames"
            )

        self.warnings.append(
            "Camera delivered no frames at the requested size; "
            "trying a fallback resolution"
        )

        fallback_sizes = [
            (640, 480),
            (320, 240),
        ]

        if size in fallback_sizes:
            fallback_sizes.remove(size)

        for fallback_size in fallback_sizes:
            cap, report = open_camera(
                index,
                size=fallback_size,
            )

            ok, image, _, _ = timed_read(cap)

            if ok and image is not None:
                self.warnings.extend(report["warnings"])
                self.cap = cap
                self._cap = cap
                return

            cap.release()

        raise SourceError(
            f"camera {index} delivers no frames after fallback attempts"
        )

    def read(self):
        """Read the next frame, returning a Frame or None at end of source."""
        if self.files is not None:
            if self.index >= len(self.files):
                if not self.loop:
                    return None
                self.index = 0

            image = cv2.imread(str(self.files[self.index]))

            if image is None:
                raise SourceError(
                    f"cannot read image: {self.files[self.index]}"
                )

        else:
            ok, image, _, _ = timed_read(self._cap)

            if not ok or image is None:
                if self.kind == "camera":
                    self._consecutive_failures += 1

                    # Retry a small number of transient camera failures.
                    for _ in range(self._max_read_failures):
                        time.sleep(0.01)
                        ok, image, _, _ = timed_read(self._cap)

                        if ok and image is not None:
                            self._consecutive_failures = 0
                            break

                    if not ok or image is None:
                        raise SourceError(
                            f"camera {self.source} stopped delivering frames"
                        )

                elif self.loop:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, image, _, _ = timed_read(self._cap)

                    if not ok or image is None:
                        return None
                else:
                    return None

        if self.mirror:
            image = cv2.flip(image, 1)

        frame = Frame(
            image=image,
            index=self.index,
            timestamp=time.perf_counter(),
        )

        self.index += 1
        return frame

    def __iter__(self):
        return self

    def __next__(self):
        frame = self.read()

        if frame is None:
            raise StopIteration

        return frame

    def info(self):
        if self.files is not None:
            return {
                "kind": self.kind,
                "count": len(self.files),
                "width": self._width,
                "height": self._height,
                "mirrored": self.mirror,
            }

        return {
            "kind": self.kind,
            "count": None,
            "width": int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "mirrored": self.mirror,
        }

    def describe(self):
        if self.kind == "folder":
            description = f"{len(self.files)} images in folder"

        elif self.kind == "image":
            description = "1 image"

        elif self.kind == "camera":
            description = f"camera {self.source}"

        else:
            description = f"video file {self.source}"

        if self.mirror:
            description += " (mirrored)"

        if self.warnings:
            description += "; " + "; ".join(self.warnings)

        return description

    def release(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            self.cap = None


# ---------------------------------------------------------------------
# Background latest-frame grabber
# ---------------------------------------------------------------------

class LatestFrameGrabber:
    """
    Capture frames in a background thread.

    Only the newest available frame is retained. Older frames are
    intentionally skipped when the consumer is slower than the camera.
    """

    def __init__(self, cap):
        self.cap = cap

        self.seq = 0
        self.image = None
        self.timestamp = None

        self.running = False
        self.thread = None

        self.rate_window = 1.0
        self._rate_start = time.perf_counter()
        self._rate_count = 0
        self._rate_value = 0.0

        self._condition = threading.Condition()
        self._failures = 0
        self._max_failures = 5

    def start(self):
        if self.running:
            return self

        self.running = True
        self._failures = 0

        self.thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
        )
        self.thread.start()

        return self

    def _capture_loop(self):
        while self.running:
            ok, image, _, _ = timed_read(self.cap)

            if not ok or image is None:
                self._failures += 1

                if self._failures >= self._max_failures:
                    with self._condition:
                        self.running = False
                        self._condition.notify_all()
                    break

                time.sleep(0.005)
                continue

            self._failures = 0

            with self._condition:
                self.seq += 1
                self.image = image
                self.timestamp = time.perf_counter()
                self._rate_count += 1
                self._condition.notify_all()

    def latest(self, last_seq=0, timeout=1.0):
        """Wait for and return a frame newer than last_seq."""
        deadline = time.perf_counter() + timeout

        with self._condition:
            while self.seq <= last_seq and self.running:
                remaining = deadline - time.perf_counter()

                if remaining <= 0:
                    return None

                self._condition.wait(remaining)

            if self.seq <= last_seq or self.image is None:
                return None

            return self.image.copy(), self.timestamp, self.seq

    def rate(self):
        """Return the measured capture rate over the measurement window."""
        now = time.perf_counter()
        elapsed = now - self._rate_start

        if elapsed >= self.rate_window:
            self._rate_value = self._rate_count / elapsed
            self._rate_count = 0
            self._rate_start = now

        return self._rate_value

    def stop(self):
        self.running = False

        with self._condition:
            self._condition.notify_all()

        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=1.0)

        self.thread = None
