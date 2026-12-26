"""Confusion matrix للعربي (ومقارنة بالإنكليزي) + أصغر حجم خلية تبقى معه النقاط.
python -m <package>.eval_arabic
تنبيه: صور مولّدة من نفس خطوط القوالب، فالنتائج متفائلة مقارنة بصور الكاميرا.
"""
import cv2 as cv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .contracts import CELL
from .reading.arabic_alphabet import LETTERS
from .reading.arabic_reader import ArabicTemplateLetterReader, render_letter

SIZES = (64, 40, 32, 24, 20, 16, 12)
SIGMAS = (0.0, 1.0, 2.0)


def degrade(image, size, sigma, rng):
    shift = np.float32([[1, 0, rng.uniform(-2, 2)], [0, 1, rng.uniform(-2, 2)]])
    out = cv.warpAffine(image, shift, (CELL, CELL), borderValue=255)
    if sigma:
        out = cv.GaussianBlur(out, (0, 0), sigma)
    out = cv.resize(out, (size, size), interpolation=cv.INTER_AREA)
    out = cv.resize(out, (CELL, CELL), interpolation=cv.INTER_CUBIC)
    return np.clip(out + rng.normal(0, 4, out.shape), 0, 255).astype(np.uint8)


def evaluate(predict, letters, fonts, size, sigma, repeats=5):
    rng = np.random.default_rng(0)
    cm = np.zeros((len(letters), len(letters) + 1), int)     # آخر عمود: لم يُقرأ
    index = {ch: i for i, ch in enumerate(letters)}
    for i, letter in enumerate(letters):
        for font in fonts:
            clean = render_letter(letter, font)
            for _ in range(repeats):
                got = predict(degrade(clean, size, sigma, rng))
                cm[i, index.get(got, len(letters))] += 1
    return cm


def accuracy(cm):
    return np.trace(cm[:, :-1]) / cm.sum()


def plot(cm, letters, title, path):
    fig, ax = plt.subplots(figsize=(14, 12))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(letters) + 1), list(letters) + ["?"])
    ax.set_yticks(range(len(letters)), list(letters))
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for i, j in zip(*np.nonzero(cm)):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    reader = ArabicTemplateLetterReader()
    letters = list(LETTERS)
    predict = lambda img: reader.classify_cell(img).letter

    print("size sigma  letter  body   dots-errors")
    total = 0
    for sigma in SIGMAS:
        for size in SIZES:
            cm = evaluate(predict, letters, reader.fonts, size, sigma)
            same_body = sum(cm[i, j] for i, a in enumerate(letters)
                            for j, b in enumerate(letters) if LETTERS[a][0] == LETTERS[b][0])
            body = same_body / cm.sum()
            print(f"{size:4d} {sigma:5.1f}  {accuracy(cm):.3f}  {body:.3f}  {body - accuracy(cm):.3f}")
    for size, sigma in ((64, 0.0), (24, 1.0)):
        cm = evaluate(predict, letters, reader.fonts, size, sigma)
        plot(cm, letters, f"Arabic {size}px sigma={sigma} acc={accuracy(cm):.3f}",
             f"cm_arabic_{size}.png")
        try:      # المقارنة بقارئ الإنكليزي الموجود عندكم
            from .reading.reader import TemplateLetterReader
            english = TemplateLetterReader()
            az = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
            cm = evaluate(lambda img: english.read(img, 1, 1)[0][0].letter,
                          az, reader.fonts, size, sigma)
            plot(cm, az, f"English {size}px sigma={sigma} acc={accuracy(cm):.3f}",
                 f"cm_english_{size}.png")
            print(f"English {size}px sigma={sigma}: {accuracy(cm):.3f}")
        except (ImportError, FileNotFoundError) as exc:
            print("English comparison skipped:", exc)


if __name__ == "__main__":
    main()
