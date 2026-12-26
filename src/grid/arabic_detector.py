"""نفس ContourGridDetector لكن يستعمل analyse و clean_ink العربيين."""
import cv2
import numpy as np

from ..contracts import CELL, GridDetection
from .arabic_structure import analyse, clean_ink
from .detector import PROBE, ContourGridDetector, _fit_axis
from .geometry import align_corners, homography, order_corners, side_lengths


class ArabicGridDetector(ContourGridDetector):

    def _tighten(self, gray, corners, rows, cols):
        w, h = cols * CELL, rows * CELL
        H, H_inv = homography(corners, w, h)
        ink = clean_ink(self.pre.binary(cv2.warpPerspective(gray, H, (w, h))))
        centres = cv2.connectedComponentsWithStats(ink)[3][1:]
        x0, x1 = _fit_axis(centres[:, 0], cols, w)
        y0, y1 = _fit_axis(centres[:, 1], rows, h)
        box = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(box, H_inv).reshape(4, 2)

    def _detect(self, bgr, hint_corners=None):
        gray = self.pre.gray(bgr)
        best = None
        for quad in self.candidates(gray):
            corners = (order_corners(quad) if hint_corners is None
                       else align_corners(quad, hint_corners))
            width, height = side_lengths(corners)
            k = PROBE / max(width, height)
            w, h = max(64, int(width * k)), max(64, int(height * k))
            H, _ = homography(corners, w, h)
            result = analyse(self.pre.binary(cv2.warpPerspective(gray, H, (w, h))))
            if result and (best is None or result[2] > best[3]):
                best = (corners, *result)
        if best is None:
            return None
        corners, rows, cols, score = best
        corners = self._refine(gray, corners)
        corners = self._tighten(gray, corners, rows, cols)
        H, H_inv = homography(corners, cols * CELL, rows * CELL)
        warped = cv2.warpPerspective(gray, H, (cols * CELL, rows * CELL))
        return GridDetection(corners, rows, cols, H, H_inv, warped, score)

    # ------------------------------------------------------------------
    # شبكة بدون إطار: نحدد حدودها من أماكن الحروف نفسها
    # ------------------------------------------------------------------
    def detect(self, bgr, hint_corners=None):
        found = super().detect(bgr, hint_corners)      # أولاً: الطريقة العادية (بإطار)
        return found or self._detect_borderless(bgr, hint_corners)

    @staticmethod
    def _ink(gray):
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY_INV, 31, 12)

    def _letter_centres(self, ink):
        """(centres, pitch) لأكبر مجموعة حروف منفصلة متباعدة بانتظام (الشبكة)."""
        nothing = np.empty((0, 2), np.float32), 0.0
        # دمج النقاط والهمزة مع حرفها
        size = max(3, int(min(ink.shape) * 0.011)) | 1
        merged = cv2.dilate(ink, np.ones((size, size), np.uint8))
        _, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        stats = stats[1:]
        if len(stats) == 0:
            return nothing
        wh = stats[:, 2:4]
        small = wh.max(axis=1) <= min(ink.shape) // 10
        centres = (stats[:, :2] + wh / 2)[small].astype(np.float32)
        longest = wh[small].max(axis=1)
        if len(centres) < 40:
            return nothing
        distances = np.linalg.norm(centres[:, None] - centres[None], axis=2)
        np.fill_diagonal(distances, np.inf)
        nearest = distances.min(axis=1)
        pitch = float(np.median(nearest))
        # حروف العنوان والكلمات متلاصقة أو كبيرة، فليست من الشبكة
        keep = (nearest >= 0.65 * pitch) & (longest <= 0.85 * pitch)
        links = (distances <= 1.35 * pitch) & keep[:, None] & keep[None]
        left, groups = set(np.flatnonzero(keep)), []
        while left:
            group = [left.pop()]
            for i in group:                      # القائمة تكبر أثناء المرور
                near = left.intersection(np.flatnonzero(links[i]))
                left -= near
                group.extend(near)
            groups.append(group)
        if not groups:
            return nothing
        best = max(groups, key=len)
        # أقرب جار يقلل المسافة الحقيقية قليلاً، فنأخذ median كل الجيران المباشرين
        neighbours = distances[np.ix_(best, best)]
        pitch = float(np.median(neighbours[neighbours <= 1.3 * pitch]))
        return centres[best], pitch

    def _detect_borderless(self, bgr, hint_corners=None):
        gray = self.pre.gray(bgr)
        centres, pitch = self._letter_centres(self._ink(gray))
        if len(centres) < 40:
            return None
        box = order_corners(cv2.boxPoints(cv2.minAreaRect(centres)))
        width, height = side_lengths(box)
        cols = int(round(width / pitch)) + 1
        rows = int(round(height / pitch)) + 1
        if not (8 <= rows <= 16 and 8 <= cols <= 16):
            return None

        # نوسّع المستطيل نصف خلية من كل جهة (من مراكز الحروف إلى حدود الشبكة)
        ex = (box[1] - box[0]) / (cols - 1) / 2
        ey = (box[3] - box[0]) / (rows - 1) / 2
        corners = np.float32([box[0] - ex - ey, box[1] + ex - ey,
                              box[2] + ex + ey, box[3] - ex + ey])
        if hint_corners is not None:
            corners = align_corners(corners, hint_corners)

        size = (cols * CELL, rows * CELL)
        H, H_inv = homography(corners, *size)
        warped = cv2.warpPerspective(gray, H, size, borderValue=255)
        # تأكيد: أغلب الخلايا فيها حبر
        ink, m = self._ink(warped), CELL // 8
        filled = np.mean([
            np.count_nonzero(ink[r * CELL + m:(r + 1) * CELL - m,
                                 c * CELL + m:(c + 1) * CELL - m]) > 15
            for r in range(rows) for c in range(cols)])
        if filled < 0.85:
            return None
        return GridDetection(corners, rows, cols, H, H_inv, warped, float(filled))
