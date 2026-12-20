"""T1 point 1 (Student A). Per-frame and per-stage timing for the live loop.

FPS definition used everywhere (HUD, timing.json, report): per-frame FPS = 1 / (time of the whole loop
iteration: capture + processing + drawing + display). The course asks for the MEDIAN of that value.
"""
from __future__ import annotations
import time
from collections import defaultdict
from contextlib import contextmanager
import numpy as np

STAGES = ("capture", "process", "render", "hud", "display")
STALL_S = 0.100                                    # a frame slower than this is logged as a stall


class StageTimer:
    def __init__(self, window: int = 30, warmup: int = 5):
        self.window, self.warmup = window, warmup
        self.totals: list = []                       # seconds per frame
        self.stages = defaultdict(list)              # name -> seconds per frame
        self._start, self._current = None, {}
        self.stalls: list = []                       # (frame, total_s, stages) of frames slower than STALL_S

    # ---- recording ----
    def begin(self):
        self._start, self._current = time.perf_counter(), {}

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self._current[name] = self._current.get(name, 0.0) + time.perf_counter() - t0

    def add(self, name: str, seconds: float):
        """Record a sub-stage measured elsewhere (e.g. camera wait / decode inside `capture`)."""
        self._current[name] = self._current.get(name, 0.0) + seconds

    def end(self):
        self.record(time.perf_counter() - self._start, self._current)

    def record(self, total: float, stages: dict):
        """Store one finished frame (also used directly by tests)."""
        for name in set(self.stages) | set(stages):
            history = self.stages[name]
            history.extend([0.0] * (len(self.totals) - len(history)))     # stage that appeared late
            history.append(stages.get(name, 0.0))
        self.totals.append(total)
        if total > STALL_S and len(self.stalls) < 2000:
            self.stalls.append((len(self.totals) - 1, total, dict(stages)))

    @property
    def frames(self) -> int:
        return len(self.totals)

    # ---- reading ----
    def recent_fps(self) -> float:
        recent = self.totals[-self.window:]
        return 1.0 / float(np.median(recent)) if recent else 0.0

    def recent_stage_ms(self) -> dict:
        return {name: 1000.0 * float(np.median(v[-self.window:])) for name, v in self.stages.items() if v}

    def summary(self) -> dict:
        """Run statistics. The first `warmup` frames (camera auto-exposure, caches) are left out."""
        t = np.asarray(self.totals[self.warmup:] if self.frames > self.warmup else self.totals, dtype=float)
        if t.size == 0:
            return dict(frames=0, median_fps=None)
        skip = self.frames - t.size
        median_fps = 1.0 / float(np.median(t))
        return dict(
            frames=self.frames,
            warmup_frames_skipped=skip,
            median_fps=round(median_fps, 2),
            mean_fps=round(t.size / float(t.sum()), 2),
            slowest_5_percent_fps=round(1.0 / float(np.percentile(t, 95)), 2),
            median_frame_ms=round(1000 * float(np.median(t)), 2),
            stage_median_ms={n: round(1000 * float(np.median(v[skip:])), 2) for n, v in self.stages.items()},
            meets_15_fps=bool(median_fps >= 15.0),
            **self._stall_summary(),
        )

    def _stall_summary(self) -> dict:
        """The median hides rare long frames. Count them and show where the time went in the worst ones."""
        late = [x for x in self.stalls if x[0] >= self.warmup]
        worst = sorted(late, key=lambda x: -x[1])[:5]
        return dict(
            stalls_over_100ms=len(late),
            stall_time_s=round(sum(x[1] for x in late), 2),
            worst_frames=[dict(frame=i, ms=round(1000 * total, 1),
                               stage_ms={k: round(1000 * v, 1) for k, v in stages.items()})
                          for i, total, stages in worst],
        )
