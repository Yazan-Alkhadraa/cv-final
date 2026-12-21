"""T1 (Student A). One interface for camera, video file and image folder."""

import time
from pathlib import Path
import cv2
from ..contracts import Frame


class VideoSource:
    def __init__(self, source: str, mirror: bool = False, size=(1280, 720), loop=False):
        self.mirror, self.index, self.loop = mirror, 0, loop
        self.files, self.cap = None, None
        if Path(source).is_dir():
            self.files = sorted(
                p
                for p in Path(source).iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
        else:
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if source.isdigit():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open source {source!r}")

    def read(self):
        if self.files is not None:
            if not self.files or (self.index >= len(self.files) and not self.loop):
                return None
            image = cv2.imread(str(self.files[self.index % len(self.files)]))
        else:
            ok, image = self.cap.read()
            image = image if ok else None
        if image is None:
            return None
        if self.mirror:  # un-mirror BEFORE any processing, or letters are unreadable
            image = cv2.flip(image, 1)
        self.index += 1
        return Frame(image, self.index - 1, time.perf_counter())

    def release(self):
        if self.cap is not None:
            self.cap.release()


"""T1 (Student A). One interface for camera, video file and image folder."""
import time
from pathlib import Path
import cv2
from ..contracts import Frame


class VideoSource:
    def __init__(self, source: str, mirror: bool = False, size=(1280, 720), loop=False):
        self.mirror, self.index, self.loop = mirror, 0, loop
        self.files, self.cap = None, None
        if Path(source).is_dir():
            self.files = sorted(
                p
                for p in Path(source).iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg"}
            )
        else:
            self.cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
            if source.isdigit():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
            if not self.cap.isOpened():
                raise RuntimeError(f"cannot open source {source!r}")

    def read(self):
        if self.files is not None:
            if not self.files or (self.index >= len(self.files) and not self.loop):
                return None
            image = cv2.imread(str(self.files[self.index % len(self.files)]))
        else:
            ok, image = self.cap.read()
            image = image if ok else None
        if image is None:
            return None
        if self.mirror:  # un-mirror BEFORE any processing, or letters are unreadable
            image = cv2.flip(image, 1)
        self.index += 1
        return Frame(image, self.index - 1, time.perf_counter())

    def release(self):
        if self.cap is not None:
            self.cap.release()
