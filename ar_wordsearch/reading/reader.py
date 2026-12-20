"""T3a (Student C). Stub: returns blank cells so the pipeline runs. Keep the class name."""
from ..contracts import CellReading


class TemplateLetterReader:
    def read(self, warped, rows, cols):
        blank = CellReading("", 0.0, ())
        return [[blank] * cols for _ in range(rows)]
