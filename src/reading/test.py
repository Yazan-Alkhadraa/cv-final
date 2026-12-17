import cv2 as cv

from src.contracts import CELL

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

results = reader.read(warped, rows, cols)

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
for row in results:
    print(" ".join(cell.letter for cell in row))
    
    
    
# إنشاء Confusion Matrix
labels = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

cm = confusion_matrix(
    ground_truth,
    predictions,
    labels=labels
)


#reader._plot_confusion_matrix(cm, labels)


reader._read_rotations(warped, rows, cols)