import cv2
from src.grid.detector import ContourGridDetector, PROBE
from src.grid.geometry import order_corners, homography, side_lengths
from src.grid.structure import clean_ink, period_from_profile, fill_ratio

image = cv2.imread("data/examples/travel_test.png")
detector = ContourGridDetector(Basic := __import__(
    "src.video.preprocess", fromlist=["BasicPreprocessor"]
).BasicPreprocessor())

gray = detector.pre.gray(image)
candidates = detector.candidates(gray)

print("Candidates:", len(candidates))

for i, quad in enumerate(candidates):
    corners = order_corners(quad)
    width, height = side_lengths(corners)
    k = PROBE / max(width, height)
    w, h = max(64, int(width*k)), max(64, int(height*k))

    H, _ = homography(corners, w, h)
    warped = cv2.warpPerspective(gray, H, (w, h))
    binary = detector.pre.binary(warped)
    ink = clean_ink(binary)

    cols, cx = period_from_profile((ink > 0).mean(axis=0))
    rows, cy = period_from_profile((ink > 0).mean(axis=1))
    contrast = min(cx, cy)
    aspect = (w/cols)/(h/rows)
    fill = fill_ratio(ink, rows, cols)

    print("\\nCandidate:", i)
    print("Corners:", corners)
    print("Warp size:", w, h)
    print("Rows / Columns:", rows, cols)
    print("Contrast X / Y:", cx, cy)
    print("Aspect ratio:", aspect)
    print("Fill ratio:", fill)
    print("Contrast passed:", contrast >= 0.55)
    print("Aspect passed:", 0.6 < aspect < 1.6)
    print("Fill passed:", fill >= 0.80)
