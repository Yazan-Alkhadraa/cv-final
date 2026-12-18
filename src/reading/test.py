import cv2 as cv

from src.contracts import CELL
from src.search.engine import StraightLineSearcher

from .reader import TemplateLetterReader
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# قراءة صورة الشبكة
image = cv.imread("src/reading/images/example1.jpeg")

# تحويل الصورة إلى Grayscale
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

# إنشاء القارئ
reader = TemplateLetterReader()

# عدد الصفوف والأعمدة في الشبكة
rows = 10
cols = 10

warped = cv.resize(gray, (cols * CELL, rows * CELL))

#results = reader.read(warped, rows, cols)
results = reader._read_with_skeleton(warped, rows, cols)



# إنشاء الباحث
searcher = StraightLineSearcher()

# تحميل الكلمات
words = searcher.load_words()

# البحث عن الكلمات في الشبكة المقروءة
matches = searcher.search(results, words)

# طباعة النتائج
for match in matches:
    print(
        f"Word: {match.word} | "
        f"Status: {match.status.value} | "
        f"Cells: {match.cells}"
    )


for row_index, row in enumerate(results):
    for col_index, cell in enumerate(row):
        print(
            f"Cell ({row_index}, {col_index}) | "
            f"Letter: {cell.letter} | "
            f"Confidence: {cell.confidence:.3f} | "
            f"Candidates: {cell.candidates}"
        )

# الحروف الصحيحة لكل صف في الشبكة
ground_truth = [
    "ELSBKQGBCN",
    "NGCHCERNBS",
    "DHDUUSR BSS".replace(" ", ""),
    "MBHEB R MNEJ".replace(" ", ""),
    "CAMERAROEN",   
    "PERDTESIJL",
    "IRVRTFDSSS",
    "XUILGLDIRW",
    "EXICSBTVGP",
    "LFVRRE NROC".replace(" ", "")
]

# تحويل الحروف إلى قائمة واحدة بالترتيب
ground_truth = list("".join(ground_truth))



# استخراج الحروف التي توقعها Reader
predictions = [
    cell.letter
    for row in results
    for cell in row
]

print("Ground Truth:", len(ground_truth))
print("Predictions:", len(predictions))

# حساب عدد الأحرف الصحيحة
correct = sum(
    actual == predicted
    for actual, predicted in zip(ground_truth, predictions)
)

accuracy = correct / len(ground_truth)

print(f"Correct Predictions: {correct}/{len(ground_truth)}")
print(f"Accuracy: {accuracy * 100:.2f}%")



for row in results:
    print(" ".join(cell.letter for cell in row))
    
    
    
# إنشاء Confusion Matrix
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

cm = confusion_matrix(
    ground_truth,
    predictions,
    labels=labels
)


reader._plot_confusion_matrix(cm, labels)


#reader._read_rotations(warped, rows, cols)