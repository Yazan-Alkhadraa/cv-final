"""Shared tool: render a word-search sheet into a 1280x720 camera-like frame, with exact ground truth.
    python tools/make_synthetic.py --out data/synth --count 20
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

WORDS = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "EDGE", "BLUR", "MATCH"]
DIRS = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def make_letters(rows, cols, words, rng):
    grid = [[""] * cols for _ in range(rows)]
    placed = {}
    for word in sorted(words, key=len, reverse=True):
        for _ in range(300):
            dr, dc = DIRS[rng.integers(8)]
            r, c = int(rng.integers(rows)), int(rng.integers(cols))
            cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
            if all(0 <= a < rows and 0 <= b < cols and grid[a][b] in ("", ch)
                   for (a, b), ch in zip(cells, word)):
                for (a, b), ch in zip(cells, word):
                    grid[a][b] = ch
                placed[word] = cells
                break
    for r in range(rows):
        for c in range(cols):
            grid[r][c] = grid[r][c] or ALPHA[rng.integers(26)]
    return ["".join(line) for line in grid], placed


def render_sheet(letters, cell_lines=False, words=WORDS):
    rows, cols, cell, margin = len(letters), len(letters[0]), 60, 70
    gw, gh = cols * cell, rows * cell
    sheet = np.full((gh + 110 + 200, gw + 2 * margin), 250, np.uint8)
    x0, y0 = margin, 110
    cv2.putText(sheet, "WORD SEARCH", (x0, 70), cv2.FONT_HERSHEY_DUPLEX, 1.4, 20, 2, cv2.LINE_AA)
    cv2.rectangle(sheet, (x0 - 3, y0 - 3), (x0 + gw + 2, y0 + gh + 2), 10, 5)
    if cell_lines:
        for i in range(1, cols):
            cv2.line(sheet, (x0 + i * cell, y0), (x0 + i * cell, y0 + gh), 90, 2)
        for i in range(1, rows):
            cv2.line(sheet, (x0, y0 + i * cell), (x0 + gw, y0 + i * cell), 90, 2)
    for r, line in enumerate(letters):
        for c, ch in enumerate(line):
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, 1.2, 2)
            org = (x0 + c * cell + (cell - tw) // 2, y0 + r * cell + (cell + th) // 2)
            cv2.putText(sheet, ch, org, cv2.FONT_HERSHEY_DUPLEX, 1.2, 15, 2, cv2.LINE_AA)
    for i, word in enumerate(words):
        cv2.putText(sheet, word, (x0 + (i % 2) * gw // 2, y0 + gh + 50 + (i // 2) * 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, 30, 2, cv2.LINE_AA)
    corners = np.float32([[x0, y0], [x0 + gw, y0], [x0 + gw, y0 + gh], [x0, y0 + gh]])
    return sheet, corners


def place_in_scene(sheet, corners, rng, angle=None, tilt=0.08, fill=0.95, noise=3.0, shade=0.2):
    """Rotate, tilt and light the sheet on a wooden background."""
    W, H = 1280, 720
    h, w = sheet.shape
    angle = float(rng.uniform(0, 360)) if angle is None else angle
    quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    pts = quad - [w / 2, h / 2] + rng.uniform(-tilt, tilt, (4, 2)) * [w, h]
    a = np.radians(angle)
    pts = pts @ np.float32([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    pts *= fill * min(W / np.ptp(pts[:, 0]), H / np.ptp(pts[:, 1]))
    pts += [W / 2, H / 2] - (pts.max(0) + pts.min(0)) / 2
    M = cv2.getPerspectiveTransform(quad, np.float32(pts))
    warped = cv2.warpPerspective(cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR), M, (W, H))
    mask = cv2.warpPerspective(np.full(sheet.shape, 255, np.uint8), M, (W, H))
    frame = np.full((H, W, 3), (90, 130, 170), np.uint8)
    frame[mask > 127] = warped[mask > 127]
    light = np.linspace(1 - shade, 1.0, W, dtype=np.float32)[None, :, None]
    frame = frame.astype(np.float32) * light + rng.normal(0, noise, frame.shape)
    out_corners = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), M).reshape(4, 2)
    return np.clip(frame, 0, 255).astype(np.uint8), out_corners


def sample(seed, rows=None, cols=None, cell_lines=False, **scene):
    rng = np.random.default_rng(seed)
    rows = rows or int(rng.integers(8, 17))
    cols = cols or rows
    words = [w for w in WORDS if len(w) <= min(rows, cols)]
    letters, placed = make_letters(rows, cols, words, rng)
    sheet, corners = render_sheet(letters, cell_lines, words)
    frame, corners = place_in_scene(sheet, corners, rng, **scene)
    truth = dict(rows=rows, cols=cols, letters=letters, placed=placed,
                 corners=corners.round(2).tolist())
    return frame, truth


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--count", type=int, default=20)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        frame, truth = sample(i)
        cv2.imwrite(str(out / f"{i:03d}.png"), frame)
        (out / f"{i:03d}.json").write_text(json.dumps(truth))
    (out.parent / "words.txt").write_text("\n".join(WORDS) + "\n")
    print(f"wrote {args.count} frames to {out}")
