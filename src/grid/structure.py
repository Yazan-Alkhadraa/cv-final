"""T2 (Student B). Is this warped quadrilateral a letter grid, and how many rows / columns?"""

import cv2
import numpy as np

N_RANGE = range(8, 17)


def clean_ink(binary: np.ndarray) -> np.ndarray:
    """Keep letter-sized components; drop the frame, cell lines and specks."""
    h, w = binary.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    bw = stats[:, cv2.CC_STAT_WIDTH]
    bh = stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    keep = (
        (bw <= w // 12)
        & (bh <= h // 12)
        & (bh >= h // 50)
        & (area >= h * w // 8000)
        & (np.maximum(bw, bh) <= 4 * np.minimum(bw, bh))
    )
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def period_from_profile(profile: np.ndarray):
    """Pick n, fitting an outer margin and a small shift."""
    length = len(profile)
    best_n, best_score = 0, -1.0
    for n in N_RANGE:
        for margin in np.linspace(0, 0.05, 11) * length:
            step = (length - 2 * margin) / n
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
                start = margin + shift
                cuts = mean_at([start + i * step for i in range(1, n)], half)
                centres = mean_at([start + (i + 0.5) * step for i in range(n)], wide)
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
            cell = ink[
                int((r + 0.15) * h / rows) : int((r + 0.85) * h / rows),
                int((c + 0.15) * w / cols) : int((c + 0.85) * w / cols),
            ]
            filled += cell.size > 0 and np.count_nonzero(cell) > 0.03 * cell.size
    return filled / (rows * cols)


def analyse(binary: np.ndarray, min_contrast=0.55, min_fill=0.80):
    """Return (rows, cols, score) or None."""
    ink = clean_ink(binary)
    if np.count_nonzero(ink) < 0.01 * ink.size:
        return None
    cols, contrast_x = period_from_profile((ink > 0).mean(axis=0))
    rows, contrast_y = period_from_profile((ink > 0).mean(axis=1))
    contrast = min(contrast_x, contrast_y)
    if contrast < min_contrast:
        return None
    h, w = binary.shape
    if not 0.6 < (w / cols) / (h / rows) < 1.6:  # cells are roughly square
        return None
    fill = fill_ratio(ink, rows, cols)
    if fill < min_fill:
        return None
    return rows, cols, contrast * fill
