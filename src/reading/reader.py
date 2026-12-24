"""T3a: classical A-Z template reader for perspective-corrected word-search grids."""
import os

import cv2 as cv
import numpy as np

from ..contracts import CELL, CellReading, MatchStatus



class TemplateLetterReader:
    """Template-based A-Z reader for perspective-corrected grids.

    The detector already warps the detected grid to ``rows*CELL`` by
    ``cols*CELL``. Keep that geometry and preserve grayscale polarity; each
    cell is binarized locally in ``_cell_to_character``.
    """

    def __init__(self, debug=False):
        self.debug = bool(debug)

    def _crop_to_grid(self, gray, rows, cols):
        """يقص الصورة على منطقة الحروف الفعلية بدون ما يفترض حجم معين."""
        H, W = gray.shape
        cell_h, cell_w = H / rows, W / cols

        blur = cv.GaussianBlur(gray, (5, 5), 0)
        block = self._normalize_odd_size(int(min(cell_h, cell_w)))
        binary = cv.adaptiveThreshold(
            blur, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY_INV, block, 10
        )

        n, _, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=8)

        # مكوّنات بحجم حرف: ما هي ضجيج وما هي خط شبكة طويل
        boxes = [
            tuple(stats[i][:4]) for i in range(1, n)
            if stats[i][4] >= 0.002 * cell_h * cell_w
            and max(stats[i][2], stats[i][3]) <= max(cell_h, cell_w)
        ]
        if len(boxes) < max(4, rows * cols // 4):
            return gray  # احتياط: ما قدرنا نحدد الشبكة

        med_h = np.median([b[3] for b in boxes])
        boxes = [b for b in boxes if 0.5 * med_h <= b[3] <= 1.6 * med_h]
        med_w = np.median([b[2] for b in boxes])
        med_h = np.median([b[3] for b in boxes])

        x0 = min(b[0] for b in boxes);          y0 = min(b[1] for b in boxes)
        x1 = max(b[0] + b[2] for b in boxes);   y1 = max(b[1] + b[3] for b in boxes)

        # المسافة بين مراكز الأعمدة/الصفوف، ومنها نحسب نص الفراغ حول الحروف
        pitch_x = (x1 - x0 - med_w) / max(cols - 1, 1)
        pitch_y = (y1 - y0 - med_h) / max(rows - 1, 1)
        pad_x = max(0, (pitch_x - med_w) / 2)
        pad_y = max(0, (pitch_y - med_h) / 2)

        left, right = int(max(0, x0 - pad_x)), int(min(W, x1 + pad_x))
        top, bottom = int(max(0, y0 - pad_y)), int(min(H, y1 + pad_y))
        return gray[top:bottom, left:right]


    def _prepare_grid(self, gray, rows, cols):
        """Preserve detector geometry and original ink polarity.

        A dim page is not evidence that the ink is white: the old global
        median inversion flipped dark printed letters on underexposed paper.
        Closing/division then distorted their strokes. The detector already
        returns a rectified grid, so only resize when strictly necessary.
        Local Otsu thresholding is applied independently to every cell.
        """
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
        return [
            [grid[i * CELL:(i + 1) * CELL, j * CELL:(j + 1) * CELL]
            for j in range(cols)]
            for i in range(rows)
        ]


    def _cell_to_character(self, cell):
        # هامش داخلي يشيل خطوط الشبكة وبقايا الجيران
        m = int(CELL * 0.08)
        inner = cell[m:CELL - m, m:CELL - m]

        blur = cv.GaussianBlur(inner, (3, 3), 0)
        binary = cv.adaptiveThreshold(
            blur,
            255,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY_INV,
            11,
            3
        )

        n, labels, stats, _ = cv.connectedComponentsWithStats(binary, connectivity=8)
        h, w = binary.shape
        cell_area = h * w

        keep = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area < 0.01 * cell_area:
                continue
            touches = x == 0 or y == 0 or x + bw >= w or y + bh >= h
            if touches and area < 0.08 * cell_area:   # خط شبكة أو جزء من جار
                continue
            keep.append(i)

        if not keep:
            return None

        biggest = max(stats[i][4] for i in keep)
        keep = [i for i in keep if stats[i][4] >= 0.1 * biggest]

        # ندمج كل أجزاء الحرف بقناع واحد
        mask = np.isin(labels, keep).astype(np.uint8) * 255
        return self._normalize_character(mask)


    def _get_templates(self):
        if not hasattr(self, "_templates_cache"):
            raw = self._load_templates()
            normalized = {}

            for letter, font_templates in raw.items():
                for font_name, image in font_templates:
                    # حرف أبيض على خلفية سودا
                    _, binary = cv.threshold(image, 127, 255, cv.THRESH_BINARY)

                    # نفس تطبيع الحروف المستخرجة بالضبط
                    template = self._normalize_character(binary)

                    if template is not None:
                        normalized.setdefault(letter, []).append(
                            (font_name, template)
                        )

            self._templates_cache = normalized

        return self._templates_cache


    
    def _fix_i_t(self, character):
        x, y, w, h = cv.boundingRect(cv.findNonZero(character))
        band = max(2, h // 10)
        bottom = np.count_nonzero(character[y + h - band:y + h, x:x + w]) / (band * w)
        return "I" if bottom > 0.85 else "T"
                
    def _hmn_features(self, character):
        x, y, w, h = cv.boundingRect(cv.findNonZero(character))
        crop = character[y:y + h, x:x + w]

        rows = (crop > 0).sum(axis=1) / w
        mid = rows[int(0.35 * h):int(0.65 * h) + 1].max()

        flipped = crop[:, ::-1]
        covered = crop & cv.dilate(flipped, np.ones((3, 3), np.uint8))
        sym = np.count_nonzero(covered) / max(1, np.count_nonzero(crop))
        return mid, sym

    def _fix_hmn(self, character):
        mid, sym = self._hmn_features(character)
        if mid > 0.71:
            return "H"
        return "M" if sym > 0.89 else "N"
    
    def _it_features(self, character):
        x, y, w, h = cv.boundingRect(cv.findNonZero(character))
        band = max(2, h // 10)
        top = np.count_nonzero(character[y:y + band, x:x + w]) / (band * w)
        bottom = np.count_nonzero(character[y + h - band:y + h, x:x + w]) / (band * w)
        return round(w / h, 2), round(top, 2), round(bottom, 2)
    
    def _efk_features(self, character):
        x, y, w, h = cv.boundingRect(cv.findNonZero(character))
        band = max(2, h // 10)
        top = np.count_nonzero(character[y:y + band, x:x + w]) / (band * w)
        bottom = np.count_nonzero(character[y + h - band:y + h, x:x + w]) / (band * w)
        _, sym = self._hmn_features(character)
        return bottom, sym, top

    def _fix_efk(self, character):
        bottom, sym, top = self._efk_features(character)
        if sym > 0.775:
            return "K"
        return "E" if bottom > 0.69 else "F"
    
    def _shape_features(self, character):
        x, y, w, h = cv.boundingRect(cv.findNonZero(character))
        crop = character[y:y + h, x:x + w] > 0
        band = max(2, h // 10)
        mid, sym = self._hmn_features(character)
        return {
            "wh": round(w / h, 2),
            "top": round(float(crop[:band].mean()), 2),
            "bottom": round(float(crop[h - band:].mean()), 2),
            "tl": round(float(crop[:max(1, int(0.25 * h)), :max(1, int(0.25 * w))].mean()), 2),
            "lr": round(float(crop[int(0.55 * h):, int(0.5 * w):].mean()), 2),
            "mid": round(float(mid), 2),
            "sym": round(float(sym), 2),
        }
        
    def _fix_pr(self, character):
        x, y, w, h = cv.boundingRect(cv.findNonZero(character))
        crop = character[y:y + h, x:x + w] > 0
        z22 = crop[int(2 * h / 3):, int(2 * w / 3):].mean()
        return "R" if z22 > 0.09 else "P"
    


    def _read_grid(self, grid, rows, cols):
        cells = self._extract_cells(grid, rows, cols)
        characters = []
        positions = []
        readings = [[CellReading("", 0.0, ()) for _ in range(cols)] for _ in range(rows)]

        for row_index, row in enumerate(cells):
            for col_index, cell in enumerate(row):
                character = self._cell_to_character(cell)
                if character is not None:
                    characters.append(character)
                    positions.append((row_index, col_index))

        templates = self._get_templates()
        classified = self._match_templates_batch(characters, templates)
        for (row_index, col_index), (letter, confidence, candidates) in zip(positions, classified):
            readings[row_index][col_index] = CellReading(
                letter, confidence, tuple(candidates)
            )

        return readings

    def read(self, warped, rows, cols):
        # نفس التوقيع الأصلي، والتحضير صار داخلياً
        gray = warped
        if gray.ndim == 3:                       # احتياط إذا وصلت ملونة
            gray = cv.cvtColor(gray, cv.COLOR_BGR2GRAY)

        grid = self._prepare_grid(gray, rows, cols)
        
        
        
        if self.debug:
            dbg = cv.cvtColor(grid, cv.COLOR_GRAY2BGR)
            for k in range(rows + 1):
                cv.line(dbg, (0, k * CELL), (cols * CELL, k * CELL), (0, 0, 255), 1)
            for k in range(cols + 1):
                cv.line(dbg, (k * CELL, 0), (k * CELL, rows * CELL), (0, 0, 255), 1)
            cv.imwrite(f"debug_grid_{rows}x{cols}.png", dbg)

        return self._read_grid(grid, rows, cols)
        
        
        
    
    def _normalize_odd_size(self, size, minimum=3):
        """Ensure a kernel or block size is an odd integer >= minimum."""
        size = max(minimum, int(size))
        if size % 2 == 0:
            size += 1
        return size
    
    def _adaptive_threshold(self, cell, block_size=11, c=2):
        block_size = self._normalize_odd_size(block_size)

        return cv.adaptiveThreshold(
            cell,
            255,
            cv.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv.THRESH_BINARY,
            block_size,
            c
        )
        
    def _otsu_threshold(self, cell, blur_ksize=5):
        blur_ksize = self._normalize_odd_size(blur_ksize)

        blur = cv.GaussianBlur(
            cell,
            (blur_ksize, blur_ksize),
            0
        )

        _, result = cv.threshold(
            blur,
            0,
            255,
            cv.THRESH_BINARY + cv.THRESH_OTSU
        )

        return result
    
    
    def _find_contours(self, binary):
        # عكس الألوان لجعل الحرف أبيض والخلفية سوداء
        contour_input = cv.bitwise_not(binary)

        contours, _ = cv.findContours(
            contour_input,
            cv.RETR_EXTERNAL,
            cv.CHAIN_APPROX_SIMPLE
        )

        return contours
        
    def _connected_components(self, binary):
        # عكس الألوان لجعل الحرف والخطوط بيضاء
        binary = cv.bitwise_not(binary)
        num_labels, labels, stats, centroids = cv.connectedComponentsWithStats(
            binary,
            connectivity=8
        )

        return num_labels, labels, stats, centroids
    
    
    
    def _resize_character(self, character, target_size=CELL, padding=8):
        # المساحة المتاحة للحرف بعد ترك الهوامش
        available_size = target_size - (2 * padding)

        # استخراج أبعاد الحرف
        h, w = character.shape[:2]

        # حساب معامل التصغير أو التكبير مع الحفاظ على التناسب
        scale = min(available_size / w, available_size / h)

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        # تغيير حجم الحرف
        resized = cv.resize(
            character,
            (new_w, new_h),
            interpolation=cv.INTER_NEAREST
        )

        return resized
    
    
    def _center_character(self, character, target_size=CELL):
        # إنشاء خلفية سوداء بالحجم النهائي
        canvas = np.zeros((target_size, target_size), dtype="uint8")

        h, w = character.shape[:2]

        # حساب موضع الحرف في منتصف الصورة
        x = (target_size - w) // 2
        y = (target_size - h) // 2

        # وضع الحرف داخل الخلفية
        canvas[y:y + h, x:x + w] = character

        return canvas
    
    
    def _filter_components(self, stats, cell_shape):
        cell_h, cell_w = cell_shape

        filtered = []

        for i in range(1, len(stats)):
            x, y, w, h, area = stats[i]

            # استبعاد المكونات القريبة من حواف الخلية
            # margin = 3

            # if (x <= margin or y <= margin or
            #     x + w >= cell_w - margin or
            #     y + h >= cell_h - margin):
          

            #     continue
            
            
            # استبعاد المكونات التي تلامس الحافة مباشرة فقط
            if (x == 0 or y == 0 or
                x + w >= cell_w or
                y + h >= cell_h):
                continue

            # استبعاد المكونات الصغيرة جداً
            if area < 5:
                continue

            filtered.append(i)

        return filtered

    def _normalize_character(self, character):
        # استخراج حدود الحرف
        points = cv.findNonZero(character)

        if points is None:
            return None

        x, y, w, h = cv.boundingRect(points)

        # قص منطقة الحرف فقط
        cropped = character[y:y + h, x:x + w]

        # تغيير حجم الحرف
        resized = self._resize_character(cropped)

        # توسيط الحرف داخل صورة ثابتة
        normalized = self._center_character(resized)

        return normalized




    
    def _load_templates(self):
        templates = {}

        generated_dir = os.path.join(
            os.path.dirname(__file__),
            "templates",
            "generated"
        )

        if not os.path.isdir(generated_dir):
            raise FileNotFoundError(f"template directory not found: {generated_dir}")

        for font_name in sorted(os.listdir(generated_dir)):
            font_dir = os.path.join(generated_dir, font_name)

            if not os.path.isdir(font_dir):
                continue

            for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                image_path = os.path.join(font_dir, f"{letter}.png")

                image = cv.imdecode(np.fromfile(image_path, dtype=np.uint8), cv.IMREAD_GRAYSCALE)

                if image is None:
                    continue

                if letter not in templates:
                    templates[letter] = []

                templates[letter].append((font_name, image))

        return templates

    
    def _plot_confusion_matrix(self, cm, labels):
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(16, 14))

        ax.imshow(cm, cmap="Blues")
        fig.colorbar(ax.images[0], ax=ax)

        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))

        ax.set_xticklabels(labels, fontsize=11)
        ax.set_yticklabels(labels, fontsize=11)

        # خطوط فاصلة بين الخلايا
        ax.set_xticks(np.arange(-0.5, len(labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(labels), 1), minor=True)

        ax.grid(
            which="minor",
            color="gray",
            linestyle="-",
            linewidth=0.7
        )

        ax.tick_params(which="minor", bottom=False, left=False)

        ax.set_xlabel("Predicted Letter", fontsize=12, labelpad=12)
        ax.set_ylabel("Actual Letter", fontsize=12, labelpad=12)
        ax.set_title("Letter Recognition Confusion Matrix", fontsize=14, pad=18)

        # إظهار الأرقام داخل الخلايا
        for i in range(len(labels)):
            for j in range(len(labels)):
                if cm[i, j] > 0:
                    ax.text(
                        j, i, cm[i, j],
                        ha="center",
                        va="center",
                        fontsize=9
                    )

        # منع قص الحروف والعناوين
        ax.set_xlim(-0.5, len(labels) - 0.5)
        ax.set_ylim(len(labels) - 0.5, -0.5)

        fig.tight_layout(pad=2.5)
        plt.show()
        
        
        
        
    def _count_holes(self, character):
        contours, hierarchy = cv.findContours(
            character,
            cv.RETR_TREE,
            cv.CHAIN_APPROX_SIMPLE
        )

        if hierarchy is None:
            return 0

        holes = 0

        for contour in hierarchy[0]:
            parent = contour[3]

            if parent != -1:
                holes += 1

        return holes  
        
        
        
    def _get_aspect_ratio(self, character):
        points = cv.findNonZero(character)

        if points is None:
            return 0

        x, y, w, h = cv.boundingRect(points)

        if h == 0:
            return 0

        return w / h
    
    
    
    
    def _match_skeleton(self, character, skeleton_templates):
        candidates = []

        character_skeleton = self._find_skeleton(character)

        for letter, font_templates in skeleton_templates.items():
            scores = []

            for font_name, template_skeleton in font_templates:
                result = cv.matchTemplate(
                    character_skeleton,
                    template_skeleton,
                    cv.TM_CCOEFF_NORMED
                )

                score = cv.minMaxLoc(result)[1]
                scores.append(score)

            best_score = max(scores)
            candidates.append((letter, best_score))

        candidates.sort(key=lambda item: item[1], reverse=True)

        return candidates[0][0], candidates[0][1], candidates[:3]
    

    
    def _extract_edges(self, image):
        # تحويل الصورة إلى Binary مع جعل الحرف أبيض والخلفية سوداء
        _, binary = cv.threshold(
            image,
            0,
            255,
            cv.THRESH_BINARY + cv.THRESH_OTSU
        )

        # التأكد من أن الخلفية سوداء
        border = np.concatenate([
            binary[0, :],
            binary[-1, :],
            binary[:, 0],
            binary[:, -1]
        ])

        if np.mean(border) > 127:
            binary = cv.bitwise_not(binary)

        # استخراج حدود الحرف
        contours, _ = cv.findContours(
            binary,
            cv.RETR_LIST,
            cv.CHAIN_APPROX_NONE
        )

        edges = np.zeros_like(binary)

        cv.drawContours(
            edges,
            contours,
            -1,
            255,
            1
        )

        return edges


    def _chamfer_distance(self, edges1, edges2):
        # إنشاء خرائط المسافات للحافتين
        distance1 = cv.distanceTransform(
            cv.bitwise_not(edges1),
            cv.DIST_L2,
            3
        )

        distance2 = cv.distanceTransform(
            cv.bitwise_not(edges2),
            cv.DIST_L2,
            3
        )

        # متوسط المسافات من الحرف الأول إلى الثاني
        distance_a_to_b = np.mean(distance2[edges1 > 0])

        # متوسط المسافات من الحرف الثاني إلى الأول
        distance_b_to_a = np.mean(distance1[edges2 > 0])

        # حساب المسافة المتناظرة
        return (distance_a_to_b + distance_b_to_a) / 2


    def _match_chamfer(self, character, templates):
        candidates = []

        # استخراج حواف الحرف المطلوب التعرف عليه
        character_edges = self._extract_edges(character)

        for letter, font_templates in templates.items():
            distances = []

            for font_name, template in font_templates:
                # استخراج حواف القالب
                template_edges = self._extract_edges(template)

                # حساب Chamfer Distance
                distance = self._chamfer_distance(
                    character_edges,
                    template_edges
                )

                distances.append(distance)

            # اختيار أصغر مسافة بين قوالب الحرف
            best_distance = min(distances)

            # تحويل المسافة إلى درجة ثقة قابلة للترتيب
            score = 1 / (1 + best_distance)

            candidates.append((letter, score))

        # الترتيب من أعلى درجة إلى أقل درجة
        candidates.sort(key=lambda item: item[1], reverse=True)

        top_candidates = candidates[:3]

        best_letter = top_candidates[0][0]
        confidence = top_candidates[0][1]

        return best_letter, confidence, top_candidates

    
    
        
    
    def _get_template_bank(self, templates):
        """Build a normalized template-vector bank once per reader instance.

        For equal-sized images, TM_CCOEFF_NORMED is normalized correlation
        between mean-centred flattened vectors. A single matrix multiply can
        score all template images for all cells in one operation.
        """
        if hasattr(self, "_template_bank_cache"):
            return self._template_bank_cache

        labels, vectors = [], []
        for letter in sorted(templates):
            for _font_name, template in templates[letter]:
                vector = template.astype(np.float32).reshape(-1)
                vector -= float(vector.mean())
                norm = float(np.linalg.norm(vector))
                if norm <= 1e-8:
                    continue
                vectors.append(vector / norm)
                labels.append(letter)

        if not vectors:
            raise RuntimeError("No usable A-Z templates were loaded")

        bank = np.ascontiguousarray(np.stack(vectors), dtype=np.float32)
        unique_letters = tuple(sorted(set(labels)))
        letter_indices = {
            letter: np.asarray([i for i, label in enumerate(labels) if label == letter], dtype=np.int32)
            for letter in unique_letters
        }
        self._template_bank_cache = (bank, unique_letters, letter_indices)
        return self._template_bank_cache

    def _match_templates_batch(self, characters, templates):
        if not characters:
            return []

        bank, letters, letter_indices = self._get_template_bank(templates)
        vectors = np.stack([ch.astype(np.float32).reshape(-1) for ch in characters])
        vectors -= vectors.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        valid = norms[:, 0] > 1e-8
        vectors[valid] /= norms[valid]
        vectors[~valid] = 0.0

        template_scores = vectors @ bank.T
        letter_scores = np.column_stack([
            template_scores[:, letter_indices[letter]].max(axis=1)
            for letter in letters
        ])
        top_indices = np.argsort(letter_scores, axis=1)[:, ::-1][:, :3]

        results = []
        for row_index, indices in enumerate(top_indices):
            candidates = [
                (letters[int(index)], float(np.clip((letter_scores[row_index, index] + 1.0) * 0.5, 0.0, 1.0)))
                for index in indices
            ]
            results.append((candidates[0][0], candidates[0][1], candidates))
        return results

    def _match_template(self, character, templates):
        """Single-character compatibility wrapper around the vectorized matcher."""
        return self._match_templates_batch([character], templates)[0]

    def _read_rotations(self, warped, rows, cols, searcher, words):

        rotations = [
            ("Original - 0", warped, rows, cols),
            (
                "90 Clockwise",
                cv.rotate(warped, cv.ROTATE_90_CLOCKWISE),
                cols,
                rows
            ),
            (
                "180 Degrees",
                cv.rotate(warped, cv.ROTATE_180),
                rows,
                cols
            ),
            (
                "90 Counterclockwise",
                cv.rotate(warped, cv.ROTATE_90_COUNTERCLOCKWISE),
                cols,
                rows
            )
        ]

        best_rotation = None
        best_score = (-1, -1)

        for title, rotated, rotated_rows, rotated_cols in rotations:

            # قراءة الحروف
            results = self.read(rotated, rotated_rows, rotated_cols)

            # البحث عن الكلمات
            matches = searcher.search(results, words)

            found_count = sum(
                match.status == MatchStatus.FOUND for match in matches
            )
            doubtful_count = sum(
                match.status == MatchStatus.DOUBT for match in matches
            )
            score = (found_count, doubtful_count)

            # Prefer confirmed matches over doubtful matches when selecting
            # the sheet orientation; doubtful matches are only the tie-breaker.
            if score > best_score:
                best_score = score
                best_rotation = (title, rotated, results, matches)

       
        
        if self.debug and best_rotation is not None:
            title, _rotated, results, matches = best_rotation
            found_count = sum(m.status != MatchStatus.NOT_FOUND for m in matches)
            print(f"\n{'=' * 20} Selected: {title} {'=' * 20}")
            for row in results:
                print(" ".join(reading.letter or "?" for reading in row))
            print(f"Found Words: {found_count}/{len(words)}")

        return best_rotation

    
