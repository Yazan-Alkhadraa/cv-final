"""T5: synthetic rotation/tilt/hand test. Reprojection error (px) at the four grid corners.

Run:  python -m experiments.T5.measure_projection
"""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from src.contracts import CELL, Frame
from src.factory import build

GRID = ["CAMERAQZ", "XPWJKLMN", "QIZVBGHJ", "WXKEDGEY", "RETYUFGH", "ALKJHGBV", "ZBLURMQW", "PTYSDFGH"]
WORDS = ["CAMERA", "EDGE", "BLUR"]
SKIN = (100, 140, 195)


def sheet():
    img = np.full((720, 720, 3), 250, np.uint8)
    cv2.rectangle(img, (104, 104), (616, 616), (0, 0, 0), 5)
    for r, row in enumerate(GRID):
        for c, ch in enumerate(row):
            (w, h), _ = cv2.getTextSize(ch, 0, 1.3, 3)
            cv2.putText(img, ch, (104 + c * 64 + 32 - w // 2, 104 + r * 64 + 32 + h // 2), 0, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    return img


def view(img, angle, tilt, hand):
    M = np.vstack([cv2.getRotationMatrix2D((360, 360), angle, 0.85), [0, 0, 1]])
    src = np.float32([[0, 0], [720, 0], [720, 720], [0, 720]])
    dst = np.float32([[280 + tilt, 0], [1000 - tilt, 0], [1000, 720], [280, 720]])
    T = cv2.getPerspectiveTransform(src, dst) @ M
    frame = cv2.warpPerspective(img, T, (1280, 720), borderValue=(120, 120, 120))
    if hand:  # enters from the right, covering part of the grid and its frame
        cv2.ellipse(frame, (hand, 470), (170, 65), 15, 0, 360, SKIN, -1)
    truth = cv2.perspectiveTransform(np.float32([[104, 104], [616, 104], [616, 616], [104, 616]])[None], T)[0]
    return frame, truth


def main():
    img = sheet()
    controller, renderer = build(WORDS)
    poses = [(a, 0, 0) for a in range(0, 361, 6)] + [(0, t, 0) for t in range(0, 101, 10)]
    poses += [(0, 100 - t, 0) for t in range(0, 101, 10)] + [(0, 0, x) for x in range(1000, 740, -20)]
    errors, times, lost, painted = [], [], 0, 0
    for i, (angle, tilt, hand) in enumerate(poses):
        frame, truth = view(img, angle, tilt, hand)
        start = time.perf_counter()
        scene = controller.step(Frame(frame, i, i / 30))
        out = renderer.render(frame, scene, 30.0)
        times.append(time.perf_counter() - start)
        if scene.H_inv is None:
            lost += 1
            continue
        if i == 0:
            w, h = scene.cols * CELL, scene.rows * CELL
            box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])[None]
        projected = cv2.perspectiveTransform(box, scene.H_inv)[0]
        errors.append(np.linalg.norm(projected - truth, axis=1))
        if hand:
            covered = np.all(frame == SKIN, axis=2)
            covered[648:] = False
            covered = cv2.erode(covered.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            changed = np.abs(out.astype(int) - frame.astype(int)).sum(axis=2) > 60
            green = np.all(out == (0, 200, 0), axis=2)
            painted += int((changed & covered & ~green).sum())
    e = np.array(errors)
    result = dict(frames=len(poses), lost=lost, corner_error_px_median=round(float(np.median(e)), 2),
                  corner_error_px_p95=round(float(np.percentile(e, 95)), 2),
                  corner_error_px_max=round(float(e.max()), 2), line_pixels_on_hand=painted,
                  found=[m.word for m in scene.matches if m.cells],
                  median_ms=round(1000 * float(np.median(times)), 1))
    cv2.imwrite(str(Path(__file__).with_name("hand_example.png")), out)
    Path(__file__).with_name("projection_results.json").write_text(json.dumps(result, indent=2))
    print("RESULT", json.dumps(result))


if __name__ == "__main__":
    main()
