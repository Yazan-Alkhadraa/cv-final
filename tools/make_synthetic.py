"""Shared tool: render word-search sheets into 1280x720 camera-like frames, with exact ground truth.

Everything is controlled from the command line:

    python tools/make_synthetic.py --out data/examples/synth --count 5
    python tools/make_synthetic.py --out data/examples/synth --words CAT DOG TREE HOUSE
    python tools/make_synthetic.py --out data/examples/synth --words-from my_words.txt --rows 12 --cols 12
    python tools/make_synthetic.py --out data/examples/synth --angle 0 --cell-lines --noise 6 --seed 100

Writes into --out: NNN.png (frame), NNN.json (ground truth) and words.txt (the word list actually used).
Then:  python -m ar_wordsearch --source <out> --words <out>/words.txt --loop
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


def sample(seed, rows=None, cols=None, cell_lines=False, words=None, **scene):
    rng = np.random.default_rng(seed)
    words = WORDS if words is None else words
    rows = rows or int(rng.integers(8, 17))
    cols = cols or rows
    words = [w for w in words if len(w) <= min(rows, cols)]     # a word longer than the grid cannot fit
    letters, placed = make_letters(rows, cols, words, rng)
    sheet, corners = render_sheet(letters, cell_lines, words)
    frame, corners = place_in_scene(sheet, corners, rng, **scene)
    truth = dict(rows=rows, cols=cols, letters=letters, placed=placed,
                 corners=corners.round(2).tolist())
    return frame, truth


def clean_words(raw):
    """Upper-case, keep A-Z only words, drop duplicates (the generator draws A-Z letters)."""
    out, bad = [], []
    for w in raw:
        w = w.strip().upper()
        if not w:
            continue
        if not (w.isascii() and w.isalpha()):
            bad.append(w)
        elif w not in out:
            out.append(w)
    return out, bad


def make_parser():
    ap = argparse.ArgumentParser(description="Generate synthetic word-search frames + ground truth + words.txt")
    ap.add_argument("--out", default="data/synth", help="output folder (default data/synth)")
    ap.add_argument("--count", type=int, default=20, help="number of frames")
    ap.add_argument("--seed", type=int, default=0, help="first seed; frame i uses seed+i")
    words = ap.add_argument_group("words")
    words.add_argument("--words", nargs="+", metavar="WORD", help="words to hide, e.g. --words CAT DOG TREE")
    words.add_argument("--words-from", metavar="FILE", help="read the words from a text file (one per line)")
    words.add_argument("--words-out", metavar="FILE", help="where to write the word list (default <out>/words.txt)")
    grid = ap.add_argument_group("grid and scene")
    grid.add_argument("--rows", type=int, help="grid rows (default: random 8-16)")
    grid.add_argument("--cols", type=int, help="grid columns (default: same as rows)")
    grid.add_argument("--cell-lines", action="store_true", help="draw lines between the cells")
    grid.add_argument("--angle", type=float, help="sheet rotation in degrees (default: random)")
    grid.add_argument("--tilt", type=float, help="perspective tilt, default 0.08")
    grid.add_argument("--fill", type=float, help="how much of the frame the sheet fills, default 0.95")
    grid.add_argument("--noise", type=float, help="camera noise sigma, default 3.0")
    grid.add_argument("--shade", type=float, help="left-to-right lighting falloff 0-1, default 0.2")
    return ap


if __name__ == "__main__":
    ap = make_parser()
    args = ap.parse_args()

    raw = list(WORDS)
    if args.words_from:
        raw = Path(args.words_from).read_text(encoding="utf-8-sig").splitlines()
    if args.words:
        raw = args.words
    words, bad = clean_words(raw)
    if bad:
        ap.error(f"words must be A-Z letters only (the generator draws English letters): {', '.join(bad)}")
    if not words:
        ap.error("no words given")
    longest = max(len(w) for w in words)
    if (args.rows or args.cols) and longest > min(args.rows or args.cols, args.cols or args.rows):
        print(f"warning: longest word ({longest}) is bigger than the grid; it will be left out")

    scene = {k: v for k, v in dict(angle=args.angle, tilt=args.tilt, fill=args.fill,
                                   noise=args.noise, shade=args.shade).items() if v is not None}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.count):
        frame, truth = sample(args.seed + i, rows=args.rows, cols=args.cols, cell_lines=args.cell_lines,
                              words=words, **scene)
        cv2.imwrite(str(out / f"{i:03d}.png"), frame)
        (out / f"{i:03d}.json").write_text(json.dumps(truth))
    words_path = Path(args.words_out) if args.words_out else out / "words.txt"
    words_path.parent.mkdir(parents=True, exist_ok=True)
    words_path.write_text("\n".join(words) + "\n", encoding="utf-8")
    print(f"wrote {args.count} frames to {out}")
    print(f"wrote {len(words)} words to {words_path}: {' '.join(words)}")
