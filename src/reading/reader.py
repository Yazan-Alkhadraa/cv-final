"""T3a (Student C). Stub: returns blank cells so the pipeline runs. Keep the class name."""
from ..contracts import CELL, CellReading
import cv2 as cv
import numpy as np 
import os
import matplotlib.pyplot as plt


class TemplateLetterReader:
    
    
    def _extract_cells(self, warped, rows, cols):
        cells = []

        for i in range(rows):
            row_cells = []

            for j in range(cols):
                y1 = i * CELL
                y2 = y1 + CELL
                x1 = j * CELL
                x2 = x1 + CELL

                cell = warped[y1:y2, x1:x2]
                row_cells.append(cell)

            cells.append(row_cells)

        return cells
    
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
            margin = 3

            if (x <= margin or y <= margin or
                x + w >= cell_w - margin or
                y + h >= cell_h - margin):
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

        for font_name in os.listdir(generated_dir):
            font_dir = os.path.join(generated_dir, font_name)

            if not os.path.isdir(font_dir):
                continue

            for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                image_path = os.path.join(font_dir, f"{letter}.png")

                image = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

                if image is None:
                    continue

                if letter not in templates:
                    templates[letter] = []

                templates[letter].append((font_name, image))

        return templates





    def _load_skeleton_templates(self):
        templates = self._load_templates()
        skeleton_templates = {}

        for letter, font_templates in templates.items():
            skeleton_templates[letter] = []

            for font_name, template in font_templates:
                skeleton = self._find_skeleton(template)

                skeleton_templates[letter].append(
                    (font_name, skeleton)
                )

        return skeleton_templates


    

    

    
    
    def _plot_confusion_matrix(self, cm, labels):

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
    
    
    
    def _find_skeleton(self, binary):
        skeleton = np.zeros_like(binary)
        shape = binary.copy()

        cross = cv.getStructuringElement(
            cv.MORPH_CROSS,
            (3, 3)
        )

        while cv.countNonZero(shape) > 0:
            eroded = cv.erode(shape, cross)
            opened = cv.dilate(eroded, cross)
            thin_part = cv.subtract(shape, opened)

            skeleton = cv.bitwise_or(skeleton, thin_part)
            shape = eroded

        return skeleton
    
    
    
    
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
    
    
    
    
    
    
    
    
    
    
    
                
    
    def _match_template(self, character, templates):
        candidates = []

        character_holes = self._count_holes(character)
        character_ratio = self._get_aspect_ratio(character)

        for letter, font_templates in templates.items():
            scores = []
            ratio_differences = []

            for font_name, template in font_templates:

                result = cv.matchTemplate(
                    character,
                    template,
                    cv.TM_CCOEFF_NORMED
                )

                score = cv.minMaxLoc(result)[1]
                scores.append(score)

                template_ratio = self._get_aspect_ratio(template)
                difference = abs(character_ratio - template_ratio)
                ratio_differences.append(difference)

            best_score = max(scores)
            best_difference = min(ratio_differences)

            # مقارنة عدد الثقوب
            template_holes = self._count_holes(font_templates[0][1])

            if character_holes != template_holes:
                best_score *= 0.5

            # إضافة تأثير Aspect Ratio
            ratio_score = 1 / (1 + best_difference)

            final_score = best_score * ratio_score

            candidates.append((letter, final_score))

        candidates.sort(key=lambda item: item[1], reverse=True)

        top_candidates = candidates[:3]

        best_letter = top_candidates[0][0]
        confidence = top_candidates[0][1]

        return best_letter, confidence, top_candidates




    def _read_rotations(self, warped, rows, cols):
        # تجهيز الاتجاهات الأربعة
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

        # اختبار قراءة الحروف في كل اتجاه
        for title, rotated, rotated_rows, rotated_cols in rotations:
            results = self.read(rotated, rotated_rows, rotated_cols)

            print(f"\n{'=' * 20} {title} {'=' * 20}")

            for row in results:
                letters = " ".join(reading.letter for reading in row)
                print(letters)

        return rotations
    
    
    
        
            
    def read(self, warped, rows, cols):
        cells = self._extract_cells(warped, rows, cols)

        templates = self._load_templates()

        readings = []

        for row_index, row in enumerate(cells):
            row_readings = []

            for col_index, cell in enumerate(row):

                # تحويل الخلية إلى Binary
                binary = self._adaptive_threshold(cell)

                # استخراج المكونات
                num_labels, labels, stats, centroids = self._connected_components(binary)

                # تصفية المكونات
                filtered = self._filter_components(stats, cell.shape)

                best_reading = None

                # اختبار المكونات المقبولة
                for i in filtered:

                    # إنشاء قناع للمكوّن
                    character_mask = (labels == i).astype("uint8") * 255

                    # تطبيع الحرف
                    
                    character = self._normalize_character(character_mask)

                    if character is None:
                        continue
                    
                    
                    
                    
                    if (row_index + 1, col_index + 1) in [
                        (1, 9), (2, 3), (2, 5),
                        (5, 1), (9, 4), (10, 10)
                    ]:
                        region = character[24:40, 32:56]

                        white_pixels = cv.countNonZero(region)

                        print(
                            f"Cell ({row_index + 1}, {col_index + 1}) "
                            f"- Right Region: {white_pixels}"
                        )

                    aspect_ratio = self._get_aspect_ratio(character)


                    # مطابقة الحرف باستخدام Aspect Ratio فقط
                    letter, confidence, candidates = self._match_template(
                        character,
                        templates
                    )
                    
                   # تصحيح الالتباس بين C و G
                    if letter == "G":
                        region = character[24:40, 32:56]
                        white_pixels = cv.countNonZero(region)

                        if white_pixels < 30:
                            letter = "C"
                    # الاحتفاظ بأفضل نتيجة
                    if best_reading is None or confidence > best_reading.confidence:
                        best_reading = CellReading(
                            letter,
                            confidence,
                            tuple(candidates)
                        )

                # إذا لم نجد مكوّناً صالحاً
                if best_reading is None:
                    best_reading = CellReading("", 0.0, ())

                row_readings.append(best_reading)

            readings.append(row_readings)

        return readings
    
    
    
    
    
    
    def _read_with_skeleton(self, warped, rows, cols):
        cells = self._extract_cells(warped, rows, cols)

        skeleton_templates = self._load_skeleton_templates()

        readings = []

        for row in cells:
            row_readings = []

            for cell in row:
                binary = self._adaptive_threshold(cell)

                num_labels, labels, stats, centroids = (
                    self._connected_components(binary)
                )

                filtered = self._filter_components(stats, cell.shape)

                best_reading = None

                for i in filtered:
                    character_mask = (labels == i).astype("uint8") * 255

                    character = self._normalize_character(character_mask)

                    if character is None:
                        continue

                    letter, confidence, candidates = self._match_skeleton(
                        character,
                        skeleton_templates
                    )

                    if (
                        best_reading is None
                        or confidence > best_reading.confidence
                    ):
                        best_reading = CellReading(
                            letter,
                            confidence,
                            tuple(candidates)
                        )

                if best_reading is None:
                    best_reading = CellReading("", 0.0, ())

                row_readings.append(best_reading)

            readings.append(row_readings)

        return readings