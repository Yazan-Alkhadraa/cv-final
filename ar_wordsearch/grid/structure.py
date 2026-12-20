"""T2 (Student B). Is this warped quadrilateral a letter grid, and how many rows / columns?"""
import cv2
import numpy as np
from time import perf_counter
N_RANGE = range(8, 17)


def clean_ink(binary: np.ndarray, profile=False):
    """Remove the frame and cell lines while optionally profiling each operation."""
    timings = {}
    total_start = perf_counter() if profile else 0.0

    h, w = binary.shape

    t0 = perf_counter() if profile else 0.0
    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (w // 5, 1)
    )
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
    if profile:
        timings["horizontal_open_ms"] = (perf_counter() - t0) * 1000

    t0 = perf_counter() if profile else 0.0
    vertical_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (1, h // 5)
    )
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)
    if profile:
        timings["vertical_open_ms"] = (perf_counter() - t0) * 1000

    t0 = perf_counter() if profile else 0.0
    lines = cv2.dilate(
        cv2.bitwise_or(horiz, vert),
        np.ones((5, 5), np.uint8)
    )
    ink = cv2.bitwise_and(binary, cv2.bitwise_not(lines))

    m = max(3, min(h, w) // 100)
    ink[:m], ink[-m:], ink[:, :m], ink[:, -m:] = 0, 0, 0, 0
    if profile:
        timings["line_removal_ms"] = (perf_counter() - t0) * 1000

    t0 = perf_counter() if profile else 0.0
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        ink, connectivity=8
    )
    keep = stats[:, cv2.CC_STAT_AREA] >= max(6, h * w // 40000)
    keep[0] = False
    if profile:
        timings["connected_components_ms"] = (perf_counter() - t0) * 1000

    t0 = perf_counter() if profile else 0.0
    result = np.where(keep[labels], 255, 0).astype(np.uint8)
    if profile:
        timings["reconstruction_ms"] = (perf_counter() - t0) * 1000
        timings["total_ms"] = (perf_counter() - total_start) * 1000
        return result, timings

    return result


def period_from_profile(profile: np.ndarray):
    """Pick n so that the n-1 cut lines fall on blank paper and the n cell centres on ink."""
    length = len(profile)
    best_n, best_score = 0, -1.0
    for n in N_RANGE:
        step = length / n
        half = max(1, int(step * 0.08))

        def mean_at(positions):
            return np.mean([profile[max(0, int(p) - half): int(p) + half + 1].mean() for p in positions])

        cuts = mean_at([i * step for i in range(1, n)])
        # a wider window at the centres: letters such as H or O are hollow in the middle
        wide = max(1, int(step * 0.25))
        centres = np.mean([profile[int((i + 0.5) * step) - wide: int((i + 0.5) * step) + wide + 1].mean()
                           for i in range(n)])
        score = (centres - cuts) / (centres + cuts + 1e-9)
        if score > best_score:
            best_n, best_score = n, float(score)
    return best_n, best_score


def fill_ratio(ink: np.ndarray, rows: int, cols: int) -> float:
    """Fraction of cells whose central area contains ink."""
    h, w = ink.shape
    filled = 0
    for r in range(rows):
        for c in range(cols):
            cell = ink[int((r + .15) * h / rows): int((r + .85) * h / rows),
                       int((c + .15) * w / cols): int((c + .85) * w / cols)]
            filled += cell.size > 0 and np.count_nonzero(cell) > 0.03 * cell.size
    return filled / (rows * cols)

def analyse(binary: np.ndarray, min_contrast=0.55, min_fill=0.80,
            profile=False):
    """Return (rows, cols, score) or None. Optionally return timing diagnostics."""
    total_start = perf_counter() if profile else 0.0
    timings = {}

    # 1. Clean ink
    t0 = perf_counter() if profile else 0.0
    if profile:
        ink, clean_profile = clean_ink(binary, profile=True)
        for name, value in clean_profile.items():
            timings[f"clean_{name}"] = value
    else:
        ink = clean_ink(binary)
    if profile:
        timings["clean_ink_ms"] = (perf_counter() - t0) * 1000

    def finish(result):
        if profile:
            timings["analyse_total_ms"] = (perf_counter() - total_start) * 1000
            return result, timings
        return result

    if np.count_nonzero(ink) < 0.01 * ink.size:
        return finish(None)

    # 2. Horizontal profile
    t0 = perf_counter() if profile else 0.0
    cols, contrast_x = period_from_profile((ink > 0).mean(axis=0))
    if profile:
        timings["profile_x_ms"] = (perf_counter() - t0) * 1000

    # 3. Vertical profile
    t0 = perf_counter() if profile else 0.0
    rows, contrast_y = period_from_profile((ink > 0).mean(axis=1))
    if profile:
        timings["profile_y_ms"] = (perf_counter() - t0) * 1000

    contrast = min(contrast_x, contrast_y)
    if contrast < min_contrast:
        return finish(None)

    h, w = binary.shape
    if not 0.6 < (w / cols) / (h / rows) < 1.6:
        return finish(None)

    # 4. Fill ratio
    t0 = perf_counter() if profile else 0.0
    fill = fill_ratio(ink, rows, cols)
    if profile:
        timings["fill_ratio_ms"] = (perf_counter() - t0) * 1000

    if fill < min_fill:
        return finish(None)

    return finish((rows, cols, contrast * fill))