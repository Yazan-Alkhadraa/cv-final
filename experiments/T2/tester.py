"""t2_visual.py - run: python t2_visual.py snapshot.jpg"""

import sys
import cv2
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

CELL = 64
DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
PROBE = 640
N_RANGE = range(8, 17)


@dataclass(frozen=True)
class GridDetection:
    corners: np.ndarray
    rows: int
    cols: int
    H: np.ndarray
    H_inv: np.ndarray
    warped: np.ndarray
    score: float


# ---------------- stand-in for T1 preprocessor ----------------
class Pre:
    def gray(self, bgr):
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(g, (3, 3), 0)

    def binary(self, gray):
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        return cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 3
        )


# ---------------- geometry ----------------
def order_corners(pts):
    pts = np.float32(pts).reshape(4, 2)
    c = pts.mean(axis=0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(axis=1))), axis=0)


def homography(corners, width, height):
    dst = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    H = cv2.getPerspectiveTransform(np.float32(corners), dst)
    return H, np.linalg.inv(H)


def side_lengths(corners):
    d = np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=1)
    return (d[0] + d[2]) / 2, (d[1] + d[3]) / 2


def cell_map(det):
    rows, cols = det.rows, det.cols
    cells = [(r, c) for r in range(rows) for c in range(cols)]
    ctr = np.float32([[(c + 0.5) * CELL, (r + 0.5) * CELL] for r, c in cells]).reshape(
        -1, 1, 2
    )
    ctr = cv2.perspectiveTransform(ctr, det.H_inv).reshape(-1, 2)
    return {
        (r, c): {
            "centre": (float(x), float(y)),
            "neighbours": [
                (r + dr, c + dc)
                for dr, dc in DIRECTIONS
                if 0 <= r + dr < rows and 0 <= c + dc < cols
            ],
        }
        for (r, c), (x, y) in zip(cells, ctr)
    }


# ---------------- structure ----------------
def clean_ink(binary):
    h, w = binary.shape
    horiz = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (w // 5, 1))
    )
    vert = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 5))
    )
    lines = cv2.dilate(cv2.bitwise_or(horiz, vert), np.ones((5, 5), np.uint8))
    ink = cv2.bitwise_and(binary, cv2.bitwise_not(lines))
    m = max(3, min(h, w) // 100)
    ink[:m], ink[-m:], ink[:, :m], ink[:, -m:] = 0, 0, 0, 0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(6, h * w // 40000)
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def period_from_profile(profile):
    length = len(profile)
    best_n, best_score = 0, -1.0
    for n in N_RANGE:
        step = length / n
        half = max(1, int(step * 0.08))
        wide = max(1, int(step * 0.25))

        def mean_at(positions, radius):
            return np.mean(
                [
                    profile[max(0, int(p) - radius) : int(p) + radius + 1].mean()
                    for p in positions
                ]
            )

        for shift in np.linspace(-0.2, 0.2, 9) * step:
            cuts = mean_at([i * step + shift for i in range(1, n)], half)
            centres = mean_at([(i + 0.5) * step + shift for i in range(n)], wide)
            score = (centres - cuts) / (centres + cuts + 1e-9)
            if score > best_score:
                best_n, best_score = n, float(score)
    return best_n, best_score


def fill_ratio(ink, rows, cols):
    h, w = ink.shape
    filled = 0
    for r in range(rows):
        for c in range(cols):
            cell = ink[
                int((r + 0.15) * h / rows) : int((r + 0.85) * h / rows),
                int((c + 0.15) * w / cols) : int((c + 0.85) * w / cols),
            ]
            filled += cell.size > 0 and np.count_nonzero(cell) > 0.03 * cell.size
    return filled / (rows * cols)


def analyse(binary, min_contrast=0.55, min_fill=0.80, verbose=False):
    """Returns (rows, cols, score) or None. verbose=True returns (result, info_dict)."""
    info = {}
    ink = clean_ink(binary)
    info["ink"] = ink
    res = None
    if np.count_nonzero(ink) < 0.01 * ink.size:
        info["why"] = "too little ink"
    else:
        cols, cx = period_from_profile((ink > 0).mean(axis=0))
        rows, cy = period_from_profile((ink > 0).mean(axis=1))
        contrast = min(cx, cy)
        info.update(rows=rows, cols=cols, contrast=contrast)
        h, w = binary.shape
        if contrast < min_contrast:
            info["why"] = f"low contrast {contrast:.2f}"
        elif not 0.6 < (w / cols) / (h / rows) < 1.6:
            info["why"] = "cells not square"
        else:
            fill = fill_ratio(ink, rows, cols)
            info["fill"] = fill
            if fill < min_fill:
                info["why"] = f"low fill {fill:.2f}"
            else:
                res = (rows, cols, contrast * fill)
    return (res, info) if verbose else res


# ---------------- detector (same logic as yours) ----------------
class ContourGridDetector:
    def __init__(self, pre, max_side=960, min_area=0.02, max_candidates=12):
        self.pre, self.max_side, self.min_area, self.max_candidates = (
            pre,
            max_side,
            min_area,
            max_candidates,
        )

    def candidates(self, gray):
        scale = min(1.0, self.max_side / max(gray.shape))
        small = (
            cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1
            else gray
        )
        contours, _ = cv2.findContours(
            self.pre.binary(small), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        quads = []
        for cnt in contours:
            if cv2.contourArea(cnt) < self.min_area * small.size:
                continue
            approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quads.append(
                    (
                        cv2.contourArea(approx),
                        approx.reshape(4, 2).astype(np.float32) / scale,
                    )
                )
        quads.sort(key=lambda q: q[0])
        unique = []
        for area, quad in quads:
            dup = any(
                area / a < 1.2
                and np.linalg.norm(quad.mean(0) - q.mean(0)) < 0.03 * np.sqrt(a)
                for a, q in unique
            )
            if not dup:
                unique.append((area, quad))
        return [q for _, q in unique[::-1][: self.max_candidates]]

    @staticmethod
    def refine(gray, corners, window=5, max_shift=4.0):
        ref = corners.reshape(-1, 1, 2).copy()
        cv2.cornerSubPix(
            gray,
            ref,
            (window, window),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01),
        )
        ref = ref.reshape(4, 2)
        moved = np.linalg.norm(ref - corners, axis=1) > max_shift
        ref[moved] = corners[moved]
        return ref


# ---------------- visualisation ----------------
def show(img, ax, title, gray=False):
    ax.imshow(
        img if gray else cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
        cmap="gray" if gray else None,
    )
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def draw_quad(img, quad, color, label=None, t=3):
    out = img.copy()
    cv2.polylines(out, [quad.astype(np.int32).reshape(-1, 1, 2)], True, color, t)
    if label is not None:
        x, y = quad.mean(0).astype(int)
        cv2.putText(out, str(label), (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
    return out


def main(path):
    bgr = cv2.imread(path)
    assert bgr is not None, "cannot read image"
    pre = Pre()
    det = ContourGridDetector(pre)

    # Stage 1: gray + binary (T1 input)
    gray = pre.gray(bgr)
    binary = pre.binary(gray)
    f, ax = plt.subplots(1, 3, figsize=(15, 5))
    show(bgr, ax[0], "1. input")
    show(gray, ax[1], "gray", True)
    show(binary, ax[2], "binary (ink=white)", True)
    plt.tight_layout()
    plt.show()

    # Stage 2: candidates
    cands = det.candidates(gray)
    vis = bgr.copy()
    for i, q in enumerate(cands):
        vis = draw_quad(vis, q, (0, 255, 0), i, 2)
    f, ax = plt.subplots(figsize=(8, 6))
    show(vis, ax, f"2. {len(cands)} convex quad candidates (largest first)")
    plt.show()

    # Stage 3: probe + analyse for each candidate
    best = None
    shown = cands[:8]
    f, axes = plt.subplots(len(shown), 3, figsize=(10, 3 * len(shown)), squeeze=False)
    for i, quad in enumerate(shown):
        corners = order_corners(quad)
        wd, ht = side_lengths(corners)
        k = PROBE / max(wd, ht)
        w, h = max(64, int(wd * k)), max(64, int(ht * k))
        H, _ = homography(corners, w, h)
        probe = cv2.warpPerspective(gray, H, (w, h))
        res, info = analyse(pre.binary(probe), verbose=True)
        if res and (best is None or res[2] > best[3]):
            best = (corners, *res)
        verdict = (
            f"OK {res[0]}x{res[1]} score={res[2]:.2f}"
            if res
            else f"REJECT: {info.get('why')}"
        )
        show(draw_quad(bgr, quad, (0, 255, 0), i, 2), axes[i, 0], f"cand {i}")
        show(probe, axes[i, 1], f"probe {w}x{h}", True)
        show(info["ink"], axes[i, 2], f"clean ink -> {verdict}", True)
    f.suptitle("3. probe warp + structure analysis per candidate")
    plt.tight_layout()
    plt.show()

    if best is None:
        print(
            "No grid found by default preprocessor; trying full detect() is not wired here."
        )
        return
    corners, rows, cols, score = best

    # Stage 4: profiles of the winner
    wd, ht = side_lengths(corners)
    k = PROBE / max(wd, ht)
    w, h = max(64, int(wd * k)), max(64, int(ht * k))
    H, _ = homography(corners, w, h)
    ink = clean_ink(pre.binary(cv2.warpPerspective(gray, H, (w, h))))
    f, ax = plt.subplots(2, 1, figsize=(12, 6))
    for a, prof, n, name in (
        (ax[0], (ink > 0).mean(0), cols, "columns"),
        (ax[1], (ink > 0).mean(1), rows, "rows"),
    ):
        a.plot(prof)
        for i in range(1, n):
            a.axvline(i * len(prof) / n, color="orange", lw=1)  # cuts (shift ignored)
        a.set_title(f"4. ink per {name}: n={n} (cuts drawn without the best shift)")
    plt.tight_layout()
    plt.show()

    # Stage 5: refined corners
    refined = det.refine(gray, corners)
    vis = draw_quad(bgr, corners, (0, 0, 255), None, 2)
    for i, (a, b) in enumerate(zip(corners, refined)):
        cv2.circle(vis, tuple(int(v) for v in a), 6, (0, 0, 255), -1)
        cv2.circle(vis, tuple(int(v) for v in b), 4, (0, 255, 0), -1)
        cv2.putText(
            vis,
            str(i),
            tuple(int(v) + 10 for v in b),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (255, 0, 0),
            3,
        )
    f, ax = plt.subplots(figsize=(8, 6))
    show(
        vis,
        ax,
        "5. corners: red=before, green=sub-pixel refined, numbers=order (0=TL, clockwise)",
    )
    plt.show()
    print("max corner shift (px):", np.linalg.norm(refined - corners, axis=1).max())

    # Stage 6: final warp -> GridDetection
    H, H_inv = homography(refined, cols * CELL, rows * CELL)
    warped = cv2.warpPerspective(gray, H, (cols * CELL, rows * CELL))
    gd = GridDetection(refined, rows, cols, H, H_inv, warped, score)
    wv = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)
    for i in range(rows + 1):
        cv2.line(wv, (0, i * CELL), (cols * CELL, i * CELL), (0, 200, 0), 1)
    for j in range(cols + 1):
        cv2.line(wv, (j * CELL, 0), (j * CELL, rows * CELL), (0, 200, 0), 1)
    f, ax = plt.subplots(figsize=(7, 7))
    show(wv, ax, f"6. warped {rows}x{cols}, score={score:.2f}")
    plt.show()

    # Stage 7: cell_map on the original image
    cm = cell_map(gd)
    vis = bgr.copy()
    for (r, c), d in cm.items():
        cv2.circle(vis, tuple(int(v) for v in d["centre"]), 3, (0, 255, 255), -1)
    r0, c0 = rows // 2, cols // 2
    cx, cy = (int(v) for v in cm[(r0, c0)]["centre"])
    cv2.circle(vis, (cx, cy), 7, (0, 0, 255), -1)
    for nb in cm[(r0, c0)]["neighbours"]:
        cv2.circle(vis, tuple(int(v) for v in cm[nb]["centre"]), 7, (255, 0, 0), -1)
    f, ax = plt.subplots(figsize=(8, 6))
    show(
        vis,
        ax,
        f"7. cell_map: yellow=centres, red=cell ({r0},{c0}), blue=its 8 neighbours",
    )
    plt.show()


if __name__ == "__main__":
    main(sys.argv[1])
