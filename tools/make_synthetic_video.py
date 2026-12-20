"""Synthetic replay clips (720p) with per-frame ground-truth corners, for tests before real clips exist.

    python tools/make_synthetic_video.py --out data/clips
Writes still.mp4, rotating.mp4, zooming.mp4 and a matching *.json with the true corners of every frame.
"""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.make_synthetic import WORDS, make_letters, place_in_scene, render_sheet  # noqa: E402


def clip(name, out, frames, angle_fn, fill_fn, seed=3, fps=30):
    rng0 = np.random.default_rng(seed)
    letters, placed = make_letters(12, 12, [w for w in WORDS if len(w) <= 12], rng0)
    sheet, corners = render_sheet(letters)
    writer = cv2.VideoWriter(str(out / f"{name}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    if not writer.isOpened():
        raise SystemExit("cannot create mp4 (mp4v codec missing)")
    truth = []
    for i in range(frames):
        t = i / max(1, frames - 1)
        frame, c = place_in_scene(sheet, corners, np.random.default_rng(seed + 100),  # same tilt every frame
                                  angle=angle_fn(t), fill=fill_fn(t), noise=3.0)
        writer.write(frame)
        truth.append(c.round(2).tolist())
    writer.release()
    (out / f"{name}.json").write_text(json.dumps(dict(rows=12, cols=12, letters=letters, placed=placed,
                                                    corners_per_frame=truth)))
    print(f"{name}: {frames} frames")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/clips")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    clip("still", out, 60, lambda t: 20.0, lambda t: 0.9)
    clip("rotating", out, 90, lambda t: 90.0 * t, lambda t: 0.9)
    clip("zooming", out, 90, lambda t: 20.0 + 30.0 * t, lambda t: 0.55 + 0.40 * t)


if __name__ == "__main__":
    main()
