"""نفس structure.py مع تعديل clean_ink فقط ليناسب الحروف العربية.

الأصلي يحذف الألف (نحيلة: الطول أكبر من 4 أضعاف العرض) ويحذف الأجسام
المسطحة مثل ب ت ث (ارتفاعها صغير). هنا نحكم على أطول ضلع، فتبقى الأجسام
وتُحذف النقاط (مفيد لحساب تباعد الشبكة). النقاط لا تضيع من صورة القراءة.
"""
import cv2
import numpy as np

from .structure import fill_ratio, period_from_profile


def clean_ink(binary):
    h, w = binary.shape
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    bw = stats[:, cv2.CC_STAT_WIDTH]
    bh = stats[:, cv2.CC_STAT_HEIGHT]
    area = stats[:, cv2.CC_STAT_AREA]
    longest, shortest = np.maximum(bw, bh), np.minimum(bw, bh)
    keep = (
        (bw <= w // 12)
        & (bh <= h // 12)
        & (longest >= max(h, w) // 36)
        & (area >= h * w // 8000)
        & (longest <= 12 * shortest)
    )
    keep[0] = False
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def analyse(binary, min_contrast=0.55, min_fill=0.80):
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
    if not 0.6 < (w / cols) / (h / rows) < 1.6:
        return None
    fill = fill_ratio(ink, rows, cols)
    if fill < min_fill:
        return None
    return rows, cols, contrast * fill
