"""يولّد ورقة A4 بشبكة حروف عربية تحتوي كلمات الملف.
python -m <package>.make_arabic_sheet words_ar.txt
"""
import random
import sys

from PIL import Image, ImageDraw

from .contracts import DIRECTIONS
from .reading.arabic_alphabet import LETTERS, find_fonts
from .reading.arabic_reader import render_letter
from .search.arabic_engine import load_words


def make_grid(words, rows=10, cols=10, seed=1):
    rng = random.Random(seed)
    grid = [[None] * cols for _ in range(rows)]
    for word in sorted(words, key=len, reverse=True):
        places = [(r, c, dr, dc) for r in range(rows) for c in range(cols) for dr, dc in DIRECTIONS]
        rng.shuffle(places)
        for r, c, dr, dc in places:
            cells = [(r + i * dr, c + i * dc) for i in range(len(word))]
            if all(0 <= y < rows and 0 <= x < cols and grid[y][x] in (None, ch)
                   for (y, x), ch in zip(cells, word)):
                for (y, x), ch in zip(cells, word):
                    grid[y][x] = ch
                break
        else:
            raise ValueError(f"cannot place word: {word}")
    return [[ch or rng.choice(list(LETTERS)) for ch in row] for row in grid]


def draw_sheet(grid, path="arabic_sheet.png", cell=200):
    rows, cols = len(grid), len(grid[0])
    sheet = Image.new("L", (2480, 3508), 255)          # A4 @ 300 dpi
    x0, y0 = (2480 - cols * cell) // 2, 500
    draw = ImageDraw.Draw(sheet)
    font = find_fonts()[0]
    for r, row in enumerate(grid):
        for c, letter in enumerate(row):
            tile = Image.fromarray(render_letter(letter, font, size=cell))
            sheet.paste(tile, (x0 + c * cell, y0 + r * cell))
    for r in range(rows + 1):
        draw.line((x0, y0 + r * cell, x0 + cols * cell, y0 + r * cell), fill=0, width=5)
    for c in range(cols + 1):
        draw.line((x0 + c * cell, y0, x0 + c * cell, y0 + rows * cell), fill=0, width=5)
    sheet.save(path, dpi=(300, 300))


if __name__ == "__main__":
    draw_sheet(make_grid(load_words(sys.argv[1])))
    print("saved arabic_sheet.png")
