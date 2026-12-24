
import json
from pathlib import Path

from tools.make_synthetic import make_letters, render_sheet
import numpy as np
import cv2

OUT = Path("data/examples/live_reference")
OUT.mkdir(parents=True, exist_ok=True)

words = Path("data/examples/words.txt").read_text().splitlines()
words = [w.strip().upper() for w in words if w.strip()]

rows, cols = 10, 10
seed = 42

rng = np.random.default_rng(seed)
letters, placed = make_letters(rows, cols, words, rng)

# Generate a clean, flat, printable Word Search sheet.
sheet, corners = render_sheet(letters, cell_lines=True, words=words)

cv2.imwrite(str(OUT / "reference_print.png"), sheet)

truth = {
    "rows": rows,
    "cols": cols,
    "letters": letters,
    "placed": placed,
    "corners": corners.tolist(),
}

(OUT / "ground_truth.json").write_text(
    json.dumps(truth, indent=2),
    encoding="utf-8"
)

print("Reference generated successfully.")
print("Printable sheet:", OUT / "reference_print.png")
print("Ground truth:", OUT / "ground_truth.json")
print("Grid:", rows, "x", cols)
