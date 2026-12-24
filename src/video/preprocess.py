
"""T1 (Student A). Image preprocessing utilities."""

import cv2
import numpy as np


def _validate_image(image):
    if not isinstance(image, np.ndarray):
        raise ValueError("image must be a NumPy array")
    if image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError("image must be a grayscale uint8 array")


def _validate_ksize(ksize):
    if not isinstance(ksize, int) or isinstance(ksize, bool):
        raise ValueError("ksize must be an odd integer")
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError("ksize must be odd and >= 3")


class BasicPreprocessor:
    """Original baseline preprocessing; behavior intentionally unchanged."""

    def gray(self, bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr

    def binary(self, gray: np.ndarray) -> np.ndarray:
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        block = max(15, (min(gray.shape) // 20) | 1)
        return cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            10,
        )


def denoise(image, kind="none", ksize=3, sigma_color=75, sigma_space=75):
    """Apply a selectable denoising filter to a grayscale image."""

    _validate_image(image)

    if kind not in ("none", "gaussian", "median", "bilateral"):
        raise ValueError(f"Unsupported denoise method: {kind}")

    if kind == "none":
        return image.copy()

    _validate_ksize(ksize)

    if kind == "gaussian":
        return cv2.GaussianBlur(image, (ksize, ksize), 0)

    if kind == "median":
        return cv2.medianBlur(image, ksize)

    return cv2.bilateralFilter(
        image,
        ksize,
        sigma_color,
        sigma_space,
    )


def binarize(image, method="adaptive", block=31, C=10):
    """Convert grayscale image to binary; dark ink is represented by 255."""

    _validate_image(image)

    if method == "otsu":
        _, result = cv2.threshold(
            image,
            0,
            255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
        )
        return result

    if method == "adaptive":
        if block is None:
            block = max(15, (min(image.shape) // 20) | 1)

        if (
            not isinstance(block, int)
            or isinstance(block, bool)
            or block < 3
            or block % 2 == 0
        ):
            raise ValueError("block must be an odd integer >= 3")

        return cv2.adaptiveThreshold(
            image,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            block,
            C,
        )

    raise ValueError(f"Unsupported threshold method: {method}")


class ConfigurablePreprocessor:
    """Preprocessor with selectable denoising and threshold methods."""

    def __init__(self, denoise="none", ksize=3, threshold="adaptive"):
        if denoise not in ("none", "gaussian", "median", "bilateral"):
            raise ValueError(f"Unsupported denoise method: {denoise}")

        if denoise != "none":
            _validate_ksize(ksize)

        if threshold not in ("otsu", "adaptive"):
            raise ValueError(f"Unsupported threshold method: {threshold}")

        self.denoise_kind = denoise
        self.ksize = ksize
        self.threshold = threshold

    def gray(self, bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr

    def binary(self, gray: np.ndarray) -> np.ndarray:
        cleaned = globals()["denoise"](
            gray,
            self.denoise_kind,
            self.ksize,
        )
        return binarize(cleaned, self.threshold)

    def describe(self):
        return f"{self.denoise_kind} {self.ksize} + {self.threshold}"
