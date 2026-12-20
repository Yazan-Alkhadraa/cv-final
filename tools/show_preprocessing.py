import cv2
from pathlib import Path
from ar_wordsearch.video.preprocess import BasicPreprocessor

image_path = "data/examples/example_1.png"

image = cv2.imread(image_path)

if image is None:
    raise FileNotFoundError(image_path)

pre = BasicPreprocessor()

gray = pre.gray(image)
binary = pre.binary(gray)

cv2.imshow("Original", image)
cv2.imshow("Grayscale", gray)
cv2.imshow("Preprocessing Output - Binary", binary)

cv2.imwrite("preprocessing_gray.png", gray)
cv2.imwrite("preprocessing_binary.png", binary)

print("Original:", image.shape)
print("Grayscale:", gray.shape)
print("Binary:", binary.shape)
print("Unique binary values:", set(binary.flatten().tolist()))

cv2.waitKey(0)
cv2.destroyAllWindows()