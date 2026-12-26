"""T1 point 1 (Student A). The live loop: read -> process -> render -> show, with honest timing.

Keys: q / Esc quit | p or space pause | s snapshot | l set snapshot label | h show/hide HUD | r reset
"""
from __future__ import annotations
import json
from datetime import datetime
from pathlib import Path
import cv2
import numpy as np
from .video.timing import StageTimer

WINDOW = "AR Word Search"


def draw_hud(view: np.ndarray, lines: list) -> np.ndarray:
    """Append a dedicated HUD strip below the view instead of covering camera pixels."""
    if not lines:
        return view
    width = view.shape[1]
    scale = max(0.45, width / 1900)
    thick = 1 if scale < 0.8 else 2
    sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0] for t in lines]
    line_h = int(max(s[1] for s in sizes) * 1.6)
    pad = 8
    panel_h = line_h * len(lines) + 2 * pad
    panel = np.full((panel_h, width, 3), 25, dtype=np.uint8)
    for i, text in enumerate(lines):
        cv2.putText(panel, text, (14, pad + line_h * (i + 1) - line_h // 4),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick, cv2.LINE_AA)
    return np.vstack((view, panel))


class LiveLoop:
    def __init__(self, source, controller, renderer, *, show=True, hud=True, debug=False,
                 snapshot_dir="snapshots", label="", max_frames=None, timing_path="timing.json",
                 prompt=input):
        self.source, self.controller, self.renderer = source, controller, renderer
        self.show, self.hud, self.debug = show, hud, debug
        self.snapshot_dir, self.label, self.max_frames = Path(snapshot_dir), label, max_frames
        self.timing_path, self.prompt = timing_path, prompt
        self.timer = StageTimer()
        self.paused, self.frame, self.scene, self.view = False, None, None, None
        self.snapshots = 0

    # ---- the loop ----
    def run(self) -> dict:
        source_ended = False
        try:
            while True:
                if self.max_frames is not None and self.timer.frames >= self.max_frames:
                    break
                if self.paused:
                    key = self._wait(30)
                elif source_ended:
                    # Still images and completed videos keep their last frame
                    # on screen. Revisit that frame so asynchronous OCR can
                    # finish and the LOCK -> READ -> TRACK states can advance.
                    key = self._step(repeat=True)
                else:
                    key = self._step()
                    if key is None:
                        # Keep a single image or the last video frame visible
                        # until the user closes the window.
                        if self.show and self.view is not None:
                            source_ended = True
                            key = -1
                        else:
                            break
                if not self.handle_key(key):
                    break
        finally:
            self.source.release()
            if hasattr(self.controller, "close"):
                self.controller.close()
            if self.show:
                cv2.destroyAllWindows()
            summary = self.write_timing()
        return summary

    def _step(self, repeat=False):
        """One loop iteration; repeat=True reuses the last frame after EOF."""
        t = self.timer
        t.begin()
        with t.stage("capture"):
            frame = self.frame if repeat else self.source.read()
        if frame is None:
            return None
        for name, seconds in (getattr(self.source, "last_timing", None) or {}).items():
            t.add(name, seconds)                   # cam_wait + decode are PARTS of capture
        with t.stage("process"):
            scene = self.controller.step(frame)
        with t.stage("render"):
            view = self.renderer.render(frame.image, scene, t.recent_fps())
        self.frame, self.scene, self.view = frame, scene, view
        with t.stage("hud"):
            if self.hud:
                self.view = draw_hud(view, self.hud_lines())
        with t.stage("display"):
            key = self._wait(1)
        t.end()
        if self.debug and self.timer.frames % 30 == 0:
            print(" | ".join(self.hud_lines()))
        return key

    def _wait(self, delay_ms: int) -> int:
        if not self.show or self.view is None:
            return -1
        cv2.imshow(WINDOW, self.view)
        return cv2.waitKey(delay_ms)

    # ---- on-screen text ----
    def hud_lines(self) -> list:
        t = self.timer
        run = t.summary()
        stages = " ".join(f"{n} {ms:.1f}" for n, ms in t.recent_stage_ms().items() if n != "hud")
        median = run.get("median_fps")
        lines = [f"FPS {t.recent_fps():.1f}   run median {median if median is not None else '-'}   frame {self.frame.index if self.frame else 0}",
                 f"ms: {stages}" if stages else "ms: -",
                 self.source.describe()]
        if hasattr(self.controller, "recognition_ms"):
            status = "OCR pending" if self.controller.recognition_pending else f"OCR last {self.controller.recognition_ms:.0f} ms"
            if getattr(self.controller, "read_attempts", 0):
                status += f" ({self.controller.read_attempts}/{self.controller.MAX_READ_ATTEMPTS})"
            lines.append(status)
        if getattr(self.controller, "detection_pending", False):
            lines.append("Grid detection pending")
        elif getattr(self.controller, "detection_ms", 0.0):
            lines.append(f"Grid detect last {self.controller.detection_ms:.0f} ms")
        if getattr(self.controller, "read_error", None):
            lines.append("OCR error: " + self.controller.read_error[:70])
        elif getattr(self.controller, "detection_error", None):
            lines.append("Detection error: " + self.controller.detection_error[:70])
        dropped = getattr(self.source, "dropped", 0)
        if dropped:
            lines[2] += f"   dropped {dropped}"
        cam_fps = getattr(self.source, "camera_fps", 0.0)
        if cam_fps:
            lines[2] += f"   camera {cam_fps:.1f} FPS"
        return lines

    # ---- keys ----
    def handle_key(self, key) -> bool:
        """Returns False when the user asks to quit."""
        key = (key if key is not None else -1) & 0xFF
        if key in (ord("q"), 27):
            return False
        if key in (ord("p"), 32):
            self.paused = not self.paused
        elif key == ord("s"):
            self.save_snapshot()
        elif key == ord("l"):
            self.label = self.prompt("label for the next snapshots (conditions, e.g. 'rot45 dim'): ").strip()
        elif key == ord("h"):
            self.hud = not self.hud
        elif key in (ord("n"), ord("N")):
            if (
                self.frame is not None
                and self.scene is not None
                and hasattr(self.renderer, "next_path")
            ):
                changed = self.renderer.next_path()
                if changed:
                    self.view = self.renderer.render(
                        self.frame.image,
                        self.scene,
                        self.timer.recent_fps(),
                    )
                    if self.hud:
                        self.view = draw_hud(
                            self.view,
                            self.hud_lines(),
                        )
        elif key == ord("r"):
            self.controller.reset()
            if hasattr(self.renderer, "reset"):
                self.renderer.reset()
        return True

    def save_snapshot(self):
        """Raw frame as the pipeline saw it (after --mirror, without overlay) plus a JSON record."""
        if self.frame is None:
            return None
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.snapshots += 1
        now = datetime.now()
        stem = f"snap_{now:%Y%m%d_%H%M%S}_{self.snapshots:02d}"
        image_path = self.snapshot_dir / f"{stem}.png"
        cv2.imwrite(str(image_path), self.frame.image)
        record = dict(saved_at=now.isoformat(timespec="seconds"), image=image_path.name, label=self.label,
                      frame_index=self.frame.index, width=self.frame.image.shape[1],
                      height=self.frame.image.shape[0], fps_recent=round(self.timer.recent_fps(), 1),
                      state=self.scene.state.name if self.scene is not None else None,
                      source=self.source.info())
        (self.snapshot_dir / f"{stem}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        return image_path

    # ---- results ----
    def write_timing(self) -> dict:
        summary = self.timer.summary()
        summary["source"] = self.source.info() if hasattr(self.source, "info") else {}
        if hasattr(self.controller, "get_statistics"):
            summary["tracking"] = self.controller.get_statistics()
        if self.timing_path:
            timing_file = Path(self.timing_path)
            timing_file.parent.mkdir(parents=True, exist_ok=True)
            timing_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
