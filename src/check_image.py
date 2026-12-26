import sys, cv2
from .grid.arabic_detector import ArabicGridDetector
from .grid.arabic_structure import analyse, clean_ink
from .grid.geometry import order_corners, homography
from .video.preprocess import BasicPreprocessor

pre = BasicPreprocessor()
det = ArabicGridDetector(pre)
img = cv2.imread(sys.argv[1])
gray = pre.gray(img)
quads = det.candidates(gray)
print("image:", img.shape, "| quads:", len(quads))
for i, q in enumerate(quads):
    H, _ = homography(order_corners(q), 640, 640)
    binary = pre.binary(cv2.warpPerspective(gray, H, (640, 640)))
    cv2.imwrite(f"check_{i}.png", clean_ink(binary))
    print(i, analyse(binary, min_contrast=0, min_fill=0))
print("detect:", det.detect(img) is not None)