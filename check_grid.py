import cv2
from src.grid.detector import ContourGridDetector
from src.video.preprocess import BasicPreprocessor

path = "data/examples/travel_test.png"
image = cv2.imread(path)

if image is None:
    print("ERROR: Image not found")
else:
    detector = ContourGridDetector(BasicPreprocessor())
    gray = detector.pre.gray(image)
    candidates = detector.candidates(gray)

    print("Image size:", image.shape)
    print("Candidates found:", len(candidates))

    result = detector.detect(image)

    if result is None:
        print("GRID DETECTION: FAILED")
    else:
        print("GRID DETECTION: SUCCESS")
        print("Rows:", result.rows)
        print("Columns:", result.cols)
        print("Score:", result.score)
