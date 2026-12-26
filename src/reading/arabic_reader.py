"""T3a (Arabic): whole-glyph templates with body/dot diagnostics."""
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..contracts import CELL, CellReading
from .arabic_alphabet import LETTERS, ABOVE, BELOW, NONE, find_fonts


# أشكال إضافية تظهر في الأوراق: (جسم، عدد النقاط، موضعها، الحرف الناتج)
# الناتج موحّد بنفس طريقة normalize_word في البحث
VARIANTS = {
    "أ": ("أ", 0, NONE, "ا"), "إ": ("إ", 0, NONE, "ا"),
    "ة": ("ه", 2, ABOVE, "ه"), "ى": ("ي", 0, NONE, "ي"),
}
FORMS = {**{k: (*v, k) for k, v in LETTERS.items()}, **VARIANTS}


def render_letter(letter, font_path, size=CELL, font_ratio=0.62):
    """حرف أسود منفصل في منتصف خلية بيضاء (للقوالب وللورقة وللتقييم)."""
    font = ImageFont.truetype(font_path, int(size * font_ratio))
    image = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = draw.textbbox((0, 0), letter, font=font)
    draw.text(((size - x1 - x0) / 2, (size - y1 - y0) / 2), letter, font=font, fill=0)
    return np.array(image)


class ArabicTemplateLetterReader:
    """Same interface as TemplateLetterReader: read(warped, rows, cols)."""

    MIN_CONTRAST = 40          # خلية فارغة إذا التباين أقل
    MIN_DOT_FILL = 0.55        # النقطة كتلة مصمتة، وهمزة الكاف خطوط
    LOW_CONFIDENCE = 0.3       # مضروب الثقة عندما لا تطابق النقاط الحرف

    def __init__(self, debug=False, fonts=None):
        self.debug = bool(debug)
        self.fonts = list(fonts or find_fonts())
        self._build_templates()

    # ------------------------------------------------------------------
    # Grid preparation (same as the English reader)
    # ------------------------------------------------------------------
    def _prepare_grid(self, gray, rows, cols):
        if gray.ndim == 3:
            gray = cv.cvtColor(gray, cv.COLOR_BGR2GRAY)
        if gray.dtype != np.uint8:
            gray = cv.normalize(gray, None, 0, 255, cv.NORM_MINMAX).astype(np.uint8)
        width, height = cols * CELL, rows * CELL
        if gray.shape[:2] == (height, width):
            return np.ascontiguousarray(gray)
        interpolation = cv.INTER_AREA if gray.shape[1] > width else cv.INTER_CUBIC
        return cv.resize(gray, (width, height), interpolation=interpolation)

    def _extract_cells(self, grid, rows, cols):
        return [[grid[i * CELL:(i + 1) * CELL, j * CELL:(j + 1) * CELL]
                 for j in range(cols)] for i in range(rows)]

    # ------------------------------------------------------------------
    # Step 0: binarize one cell and split body / dots
    # ------------------------------------------------------------------
    def _binarize(self, cell):
        m = int(CELL * 0.06)
        inner = cell[m:CELL - m, m:CELL - m]
        low, high = np.percentile(inner, (1, 99))
        if high - low < self.MIN_CONTRAST:
            return None
        # Otsu بدون blur حتى لا تذوب النقاط الصغيرة
        _, binary = cv.threshold(inner, 0, 255, cv.THRESH_BINARY_INV + cv.THRESH_OTSU)
        return binary

    def _split_body_dots(self, binary):
        """Return (body_mask, dots_mask) using connected components."""
        n, labels, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=8)
        h, w = binary.shape
        keep = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 4:
                continue
            touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
            if touches and (area < 0.04 * h * w or bw > 0.9 * w or bh > 0.9 * h):
                continue                      # خط شبكة أو جزء من جار
            keep.append(i)
        if not keep:
            return None

        body_id = max(keep, key=lambda i: stats[i][4])
        # الجسم الطويل النحيل ألف: لا نقاط له، وأي قطعة معه همزة
        alef = stats[body_id][3] > 3 * stats[body_id][2]
        body_ids, dot_ids = [body_id], []
        for i in keep:
            if i == body_id:
                continue
            x, y, bw, bh, area = stats[i]
            solid = area / float(bw * bh) >= self.MIN_DOT_FILL
            small = max(bw, bh) <= 0.45 * CELL and area <= 0.7 * stats[body_id][4]
            (dot_ids if solid and small and not alef else body_ids).append(i)

        body = np.isin(labels, body_ids).astype(np.uint8) * 255
        dots = np.isin(labels, dot_ids).astype(np.uint8) * 255
        return body, dots

    # ------------------------------------------------------------------
    # Step 2 features: dot count (size relative to stroke) and position
    # ------------------------------------------------------------------
    def _stroke_width(self, body):
        distance = cv.distanceTransform(body, cv.DIST_L2, 3)
        return max(1.0, 2.0 * float(np.percentile(distance[body > 0], 90)))

    def _dot_features(self, body, dots):
        """قياسات مجموعة النقاط كلها، فلا يهم إن التصقت نقطتان أو ثلاث."""
        x, y, w, h = cv.boundingRect(cv.findNonZero(dots))
        sw = self._stroke_width(body)
        area = np.count_nonzero(dots)
        return np.log([w / sw, h / sw, area / (sw * sw)])

    def _dot_position(self, body, dots):
        x, y, w, h = cv.boundingRect(cv.findNonZero(dots))
        covered = (body[:y, x:x + w] > 0).any(axis=0).mean() if y > 0 else 0.0
        return BELOW if covered >= 0.35 else ABOVE

    def _dot_probabilities(self, body, dots):
        """(P(count) for 0..3, position). بدون نقاط: 0 مؤكدة تقريباً."""
        if not dots.any():
            return np.array([1.0, 0.0, 0.0, 0.0]), NONE
        feature = self._dot_features(body, dots)
        distances = np.array([
            np.min(np.linalg.norm(self._dot_bank[c] - feature, axis=1)) for c in (1, 2, 3)
        ])
        weights = np.exp(-(distances - distances.min()) / 0.12)
        return np.concatenate([[0.0], weights / weights.sum()]), self._dot_position(body, dots)

    # ------------------------------------------------------------------
    # Step 1: body templates
    # ------------------------------------------------------------------
    def _normalize_character(self, character, padding=8):
        points = cv.findNonZero(character)
        if points is None:
            return None
        x, y, w, h = cv.boundingRect(points)
        scale = (CELL - 2 * padding) / max(w, h)
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        resized = cv.resize(character[y:y + h, x:x + w], (new_w, new_h),
                            interpolation=cv.INTER_LINEAR)
        canvas = np.zeros((CELL, CELL), np.uint8)
        x, y = (CELL - new_w) // 2, (CELL - new_h) // 2
        canvas[y:y + new_h, x:x + new_w] = resized
        return canvas

    @staticmethod
    def _to_vector(image):
        vector = image.astype(np.float32).reshape(-1)
        vector -= vector.mean()
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1e-8 else vector * 0

    def _build_templates(self):
        labels, vectors = [], []
        glyph_labels, glyph_vectors = [], []
        dot_bank = {1: [], 2: [], 3: []}
        for font in self.fonts:
            for letter, (group, count, _position, output) in FORMS.items():
                # عدة أحجام ودرجات blur حتى تغطي القوالب ظروف الكاميرا
                for ratio in (0.55, 0.62, 0.72):
                    for sigma in (0.0, 1.0):
                        image = render_letter(letter, font, font_ratio=ratio)
                        if sigma:
                            image = cv.GaussianBlur(image, (0, 0), sigma)
                        binary = self._binarize(image)
                        split = None if binary is None else self._split_body_dots(binary)
                        if split is None:
                            continue
                        body, dots = split
                        labels.append(group)
                        vectors.append(self._to_vector(self._normalize_character(body)))
                        glyph_labels.append(output)
                        glyph_vectors.append(self._to_vector(
                            self._normalize_character(binary)
                        ))
                        if count and dots.any():
                            dot_bank[count].append(self._dot_features(body, dots))
        self._bank = np.stack(vectors)
        self._groups = tuple(sorted(set(labels)))
        self._group_indices = {g: np.flatnonzero(np.array(labels) == g) for g in self._groups}
        self._dot_bank = {c: np.stack(v) for c, v in dot_bank.items()}
        self._glyph_bank = np.stack(glyph_vectors)
        glyph_labels = np.array(glyph_labels)
        self._glyph_indices = {
            letter: np.flatnonzero(glyph_labels == letter)
            for letter in sorted(set(glyph_labels))
        }

    # ------------------------------------------------------------------
    # Whole-glyph classification
    # ------------------------------------------------------------------
    def classify_cell(self, cell):
        binary = self._binarize(cell)
        if binary is None or self._split_body_dots(binary) is None:
            return CellReading("", 0.0, ())

        scores = self._glyph_bank @ self._to_vector(self._normalize_character(binary))
        best = {
            letter: float(np.clip((scores[idx].max() + 1) / 2, 0, 1))
            for letter, idx in self._glyph_indices.items()
        }

        candidates = tuple(sorted(best.items(), key=lambda x: x[1], reverse=True)[:3])
        return CellReading(candidates[0][0], candidates[0][1], candidates)

    def read(self, warped, rows, cols):
        grid = self._prepare_grid(warped, rows, cols)
        if self.debug:
            cv.imwrite(f"debug_grid_{rows}x{cols}.png", grid)
        return [[self.classify_cell(cell) for cell in row]
                for row in self._extract_cells(grid, rows, cols)]
