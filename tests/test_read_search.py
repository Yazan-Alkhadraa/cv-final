import cv2 as cv

from src.contracts import CELL
from src.search.engine import StraightLineSearcher

from ..src.reading.reader import TemplateLetterReader
import numpy as np
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt

# قراءة صورة الشبكة
#image = cv.imread("src/reading/images/grid.jpg")
image = cv.imread("src/reading/images/example1.jpeg")
#image = cv.imread("src/reading/images/gardening.jpg")
#image = cv.imread("src/reading/images/photo_test.jpg")
#image = cv.imread("src/reading/images/coffe.jpg")
#image = cv.imread("src/reading/images/travel.jpg")


# تحويل الصورة إلى Grayscale
gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

# إنشاء القارئ
reader = TemplateLetterReader()



# عدد الصفوف والأعمدة في الشبكة
#grid
# rows = 8
# cols = 8

#example1
rows = 10
cols = 10

#gardening
# rows = 18
# cols = 15

#photo_test
# rows = 17
# cols = 17

#coffee
# rows = 19
# cols = 19

#travel
# rows = 15
# cols = 16


grid = reader._prepare_grid(gray, rows, cols)
cells = reader._extract_cells(grid, rows, cols)

# 1) كل الحروف المستخرجة بصورة وحدة (montage)
blank = np.zeros((CELL, CELL), np.uint8)
rows_img = []
for i in range(rows):
    row_imgs = []
    for j in range(cols):
        ch = reader._cell_to_character(cells[i][j])
        row_imgs.append(ch if ch is not None else blank)
    rows_img.append(np.hstack(row_imgs))
cv.imwrite("debug_all_chars.png", np.vstack(rows_img))

# 2) اتجاه القوالب
templates = reader._load_templates()
t = templates["E"][0][1]
print("template shape:", t.shape, "| corner pixel:", t[0, 0], "| mean:", t.mean())
print("char (0,0) shape:", ch.shape if ch is not None else None)

# 3) خلية (0,0) الحرف الصحيح E: شو ترتيبه؟
ch = reader._cell_to_character(cells[0][0])
letter, conf, top3 = reader._match_template(ch, templates)
print("pred:", letter, conf, top3)
cv.imwrite("debug_char_00.png", ch)
cv.imwrite("debug_template_E.png", t)
        
   
   
   
# إنشاء الباحث
searcher = StraightLineSearcher()

# تحميل الكلمات
words = searcher.load_words()
       

#results = reader.read(gray, rows, cols)
title, rotated, results, matches = reader._read_rotations(
    gray, rows, cols, searcher, words
)


# البحث عن الكلمات في الشبكة المقروءة
matches = searcher.search(results, words)

# طباعة النتائج
for match in matches:
    print(
        f"Word: {match.word} | "
        f"Status: {match.status.value} | "
        f"Cells: {match.cells}"
    )


# for row_index, row in enumerate(results):
#     for col_index, cell in enumerate(row):
#         print(
#             f"Cell ({row_index}, {col_index}) | "
#             f"Letter: {cell.letter} | "
#             f"Confidence: {cell.confidence:.3f} | "
#             f"Candidates: {cell.candidates}"
#         )



# الحروف الصحيحة لكل صف في الشبكة
#هي لصورة example1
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


#هي لصورة 2026
# ground_truth = [
# "XSGMERCYJK",
# "EALDWISDOM",  
# "FLPOJFHITV",
# "OVAOVHEJEG",
# "RATVQEAWAR",
# "GTIRDALECA",
# "IIEFAITHHC",
# "VONYMPALEE",
# "ENCTRUSTRE",
# "QQEKKGUIDE"

# ]


#هي لصورة gardening
# ground_truth = [
#     "FPORBSYFTAOCSUD",
#     "NRARDRELRMUFFSE",
#     "UHUPRIOOASMPONE",
#     "LALIEHGWACHVRPS",
#     "JHNITRAENHLOCII",
#     "UAPEAOLRIOELVCN",
#     "PRNSWOTEVSVTOET",    
#     "RVROKCHATEEAOXL",
#     "OECIASODECGMBER",
#     "TSSULROATHETBTS",
#     "RTSNOWPLANTNARU",
#     "SUNPUMPKIIAELYM",
#     "WGSNERODHSBHLBM",
#     "HOSEVOLGUTLDRAE",
#     "LHOWELTERMECRBR",
#     "GARDENADRAZZWLB",
#     "EOBEMKEEWSLOAHL",
#     "YGNIRPSHPOSOILE"
# ]



#هي لصورة photo_test
# ground_truth = [
#     "VPJKEKSPCOOCCMCVD",
#     "LVLNOQJWSOEFFSNRX",
#     "GMCFWEUBLRREATYSL",
#     "PPITNSDFOLQNWYHIJ",
#     "UVEROMLCDJYVWEOZF",
#     "BTWVMISCBORNJRAAL",
#     "EYLCQJHCROPHTORIG",
#     "FHLSALEVVXOQCHNIG",
#     "OAAFMSJXGRICUCOYP",
#     "RGARZAZFSZFLMDKSW",
#     "ENNPDOREWERXDQBYM",
#     "QGBRQSRTXVYBSRJZG",
#     "ATKOONTTXULJKOSRU",
#     "JMXGOGFTRHZXUUYRE",
#     "NGSGVMAOLAABVNMTL",
#     "AROSTKRPIMPDBFWUF",
#     "ZQXZAWMHOSMXJKESY"
# ]



#هي لصورة coffee_test
# ground_truth = [
#     "OPASTRIESIMCNSARNTL",
#     "ZOAQIOCMNPOUROVERWB",
#     "CGXYRBTQINUCNKZZSKP",
#     "CBVZIWPAAMACCHIATOJ",
#     "ZMNHSVQCRTFCEDEASFY",
#     "KAPATMIFGOQGVTTSYZQ",
#     "CAQVRRGBZPMBTSEEQOY",
#     "DRGJEMALSERAIRBEANS",
#     "AAAMTIANEELRPSXJOKR",
#     "BBARTCIFEDASFNPANPS",
#     "RIIXOFFFJBELZAPKODD",
#     "ECYSFOFYCAPPUCCINOU",
#     "WAOUCOQWLXQWMKLEYSU",
#     "IKMDCOYZJCFZNSINMZJ",
#     "NAEPCQTJOALMCREAMBO",
#     "GCIWPLYTJCAFFEMOCHA",
#     "IRGATHERINGUAZWUJDI",
#     "DFWEULSDARKROASTOIW",
#     "FRENCHPRESSUABYBFGY"
# ]



#هي لصورة grid
# ground_truth = [
#     "CCPSEVER",
#     "LURCHNOO",
#     "COSTALLU",
#     "OIIONDZT",
#     "MAJORESE",
#     "PLHGPARD",
#     "LBURLYNY",
#     "YTCARGON"
# ]



#هي لصورة travil
# ground_truth = [
#     "VACATIONXPLANETQ",
#     "TRAVELDFFLIGHTBK",
#     "SUITCASEXPLORERJ",
#     "MAPCGGLOBEQRTDVN",
#     "DESTINATIONZTRIP",
#     "BAGGAGENKLMPLACE",
#     "CATHERATICKETQSV",
#     "HOTELFBEACHROADP",
#     "PASSPORTDKFLYXGN",
#     "AIRPLANEMTOURIST",
#     "CITYEXPLOREATIRE",
#     "GUIDETRAINSTATON",
#     "SOUVENIRBVACATON",
#     "LANDMARKSDREAMTR",
#     "STATIONTRAVELERQ"
# ]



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