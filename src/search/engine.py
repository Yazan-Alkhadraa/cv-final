"""T3b (Student E). Stub: every word reported as not found. Keep the class name."""

from ..contracts import MatchStatus, WordMatch,DIRECTIONS
from pathlib import Path



class StraightLineSearcher:
    
    def load_words(self):
        # تحديد مسار ملف الكلمات
        #file_path = Path(__file__).with_name("grid.txt")
        file_path = Path(__file__).with_name("src/search/example1.txt")
        #file_path = Path(__file__).with_name("gardening.txt")
        #file_path = Path(__file__).with_name("photo_test.txt")
        #file_path = Path(__file__).with_name("coffe.txt")
        #file_path = Path(__file__).with_name("travel.txt")
        
        
        # قراءة الكلمات وتنظيفها
        words = [
            line.strip().upper()
            for line in file_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        return words    
    
    
    
    def _is_word_at(self, matrix, word, row, col, direction):
        drow, dcol = direction
        cells = []

        for i, letter in enumerate(word):
            current_row = row + i * drow
            current_col = col + i * dcol

            # التحقق من حدود المصفوفة
            if not (0 <= current_row < len(matrix)):
                return None

            if not (0 <= current_col < len(matrix[0])):
                return None

            # التحقق من تطابق الحرف
            if matrix[current_row][current_col].letter != letter:
                return None

            cells.append((current_row, current_col))

        return tuple(cells)
    
    
    
    
    def _find_word(self, matrix, word):
        matches = []

        for row in range(len(matrix)):
            for col in range(len(matrix[0])):
                for direction in DIRECTIONS:

                    cells = self._is_word_at(
                        matrix, word, row, col, direction
                    )

                    if cells is not None:
                        matches.append(
                            WordMatch(word, MatchStatus.FOUND, cells)
                        )

        return matches
    
    
    
    def _find_word_tolerant(self, matrix, word, confidence_threshold=0.7, max_errors=2):
        matches = []

        rows = len(matrix)
        cols = len(matrix[0])

        for row in range(rows):
            for col in range(cols):
                for direction in DIRECTIONS:

                    drow, dcol = direction
                    cells = []
                    errors = 0
                    valid = True

                    for i, letter in enumerate(word):
                        current_row = row + i * drow
                        current_col = col + i * dcol

                        # التحقق من حدود المصفوفة
                        if not (0 <= current_row < rows and
                                0 <= current_col < cols):
                            valid = False
                            break

                        cell = matrix[current_row][current_col]

                        # إذا كان الحرف المقروء صحيحاً
                        if cell.letter == letter:
                            cells.append((current_row, current_col))
                            continue

                        # # لا نسمح بتصحيح الخلايا ذات الثقة العالية
                        # if cell.confidence >= confidence_threshold:
                        #     valid = False
                        #     break

                        # التحقق من وجود الحرف المطلوب ضمن Candidates
                        candidate_letters = [
                            candidate[0]
                            for candidate in cell.candidates
                        ]

                        if letter not in candidate_letters:
                            valid = False
                            break

                        errors += 1
                        cells.append((current_row, current_col))

                        # عدم السماح بأكثر من عدد الأخطاء المحدد
                        if errors > max_errors:
                            valid = False
                            break

                    if valid and errors > 0:
                        matches.append(
                            WordMatch(word, MatchStatus.DOUBT, tuple(cells))
                        )

        return matches
        
        
        
        
    
    def search(self, matrix, words):
        results = []

        for word in words:
            matches = self._find_word(matrix, word)
            
            if not matches:
                matches = self._find_word_tolerant(matrix, word)

            if matches:
                results.extend(matches)
            else:
                results.append(WordMatch(word, MatchStatus.NOT_FOUND))

        return results
