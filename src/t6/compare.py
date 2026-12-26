"""python -m src.t6.compare photo1.jpg photo2.jpg [--plot]"""

import json
import sys

import cv2
import numpy as np

from ..contracts import CELL
from ..grid.detector import ContourGridDetector
from ..reading.reader import TemplateLetterReader
from ..video.preprocess import BasicPreprocessor
from .homography import dlt, project, ransac_homography
from .morphology import closing, connected_components, dilate, erode, opening
from .template_matching import match_template
from .warping import warp_perspective

RESULTS = []
CURRENT = ""


def report(name, ok, detail):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    RESULTS.append(
        {"image": CURRENT, "check": name, "passed": bool(ok), "detail": detail}
    )


def check_homography(det):
    w, h = det.cols * CELL, det.rows * CELL
    box = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    ref = cv2.getPerspectiveTransform(np.float32(det.corners), box)
    err = np.abs(
        project(dlt(det.corners, box), det.corners) - project(ref, det.corners)
    ).max()
    report("DLT", err < 0.01, f"max diff {err:.6f} px")

    rng = np.random.default_rng(1)
    src = rng.uniform([0, 0], [w, h], (100, 2))
    clean = project(det.H_inv, src)
    noisy = clean + rng.normal(0, 0.5, clean.shape)
    noisy[:30] += rng.uniform(30, 100, (30, 2))  # 30% outliers
    ours, mask = ransac_homography(src, noisy)
    ref, _ = cv2.findHomography(src, noisy, cv2.RANSAC, 3.0)
    e_ours = np.linalg.norm(project(ours, src) - clean, axis=1).mean()
    e_ref = np.linalg.norm(project(ref, src) - clean, axis=1).mean()
    report(
        "RANSAC",
        e_ours < e_ref + 0.5,
        f"ours {e_ours:.3f} px, OpenCV {e_ref:.3f} px, inliers {mask.sum()}/100",
    )


def check_warp(gray, det):
    size = (det.cols * CELL, det.rows * CELL)
    ref = cv2.warpPerspective(gray, det.H, size, flags=cv2.INTER_LINEAR)
    diff = np.abs(warp_perspective(gray, det.H, size).astype(int) - ref.astype(int))
    report("warp", diff.mean() < 1.0, f"mean {diff.mean():.3f}, max {diff.max()}")


def check_ncc(det):
    reader = TemplateLetterReader()
    templates = reader._get_templates()
    worst, same, total = 0.0, 0, 0
    for c in range(det.cols):
        cell = det.warped[:CELL, c * CELL : (c + 1) * CELL]
        char = reader._cell_to_character(cell)
        if char is None:
            continue
        ours, ref = {}, {}
        for letter, fonts in templates.items():
            t = fonts[0][1]
            ours[letter] = match_template(char, t)[0, 0]
            ref[letter] = cv2.matchTemplate(char, t, cv2.TM_CCOEFF_NORMED)[0, 0]
            worst = max(worst, abs(ours[letter] - ref[letter]))
        same += max(ours, key=ours.get) == max(ref, key=ref.get)
        total += 1

    # sliding case: a 48x48 patch searched inside its cell
    cell = det.warped[:CELL, :CELL]
    patch = cell[8:56, 8:56]
    ref = cv2.matchTemplate(cell, patch, cv2.TM_CCOEFF_NORMED)
    worst = max(worst, np.abs(match_template(cell, patch) - ref).max())
    report(
        "NCC",
        worst < 1e-3 and same == total,
        f"max diff {worst:.6f}, same best letter {same}/{total}",
    )


def check_morphology(binary):
    ops = {
        "erode": (erode, cv2.erode),
        "dilate": (dilate, cv2.dilate),
        "open": (opening, lambda i, k: cv2.morphologyEx(i, cv2.MORPH_OPEN, k)),
        "close": (closing, lambda i, k: cv2.morphologyEx(i, cv2.MORPH_CLOSE, k)),
    }
    for shape in ((3, 3), (5, 5), (1, 45)):
        kernel = np.ones(shape, np.uint8)
        for name, (ours, ref) in ops.items():
            bad = np.count_nonzero(ours(binary, kernel) != ref(binary, kernel))
            report(f"{name} {shape}", bad == 0, f"{bad} pixels differ")

    n, _, stats, _ = connected_components(binary)
    n_ref, _, stats_ref, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    # label numbering may differ, so compare the sorted boxes and areas
    same = n == n_ref and sorted(map(tuple, stats[1:])) == sorted(
        map(tuple, stats_ref[1:])
    )
    report("components", same, f"ours {n - 1}, OpenCV {n_ref - 1}")


def main(args):
    global CURRENT
    plot = "--plot" in args
    paths = [a for a in args if a != "--plot"]
    pre = BasicPreprocessor()
    detector = ContourGridDetector(pre)
    for path in paths:
        CURRENT = path
        print(path)
        bgr = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            print("  cannot read image")
            continue
        gray = pre.gray(bgr)
        binary = pre.binary(gray)
        check_morphology(binary)
        det = detector.detect(bgr)
        if det is None:
            print("  no grid found: homography, warp and NCC skipped")
        else:
            check_homography(det)
            check_warp(gray, det)
            check_ncc(det)
        if plot:
            from .plots import show

            show(path, gray, binary, det)
    with open("t6_results.json", "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=2)


if __name__ == "__main__":
    main(sys.argv[1:])
