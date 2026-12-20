"""T1 (Student A). Pre-processing: gray -> denoise filter -> threshold.

`BasicPreprocessor` is the day-1 baseline (Gaussian 3x3 + adaptive threshold) and its output is frozen by a
test. `ConfigurablePreprocessor` lets you pick the filter and the threshold; the measurements that say which
combination to use are in experiments/T1/NOTES.md (python -m experiments.T1.noise_blur_benchmark).

    pre = ConfigurablePreprocessor(denoise="median", ksize=5, threshold="adaptive")
    ink = pre.binary(gray)            # ink = 255
"""
import cv2
import numpy as np

DENOISERS = ("none", "gaussian", "median", "bilateral")
THRESHOLDS = ("adaptive", "otsu")


def denoise(gray: np.ndarray, kind: str = "gaussian", ksize: int = 3,
            sigma_color: float = 50.0, sigma_space: float = 50.0) -> np.ndarray:
    """Smooth a gray image.

    gaussian  : weighted average over ksize x ksize; fast, blurs edges as much as noise.
    median    : middle value of the ksize x ksize window; removes salt-and-pepper, keeps edges, slower.
    bilateral : average over a window of diameter `ksize`, but only of pixels with a similar gray value
                (sigma_color) that are close (sigma_space); keeps edges, by far the slowest.
    """
    if kind == "none":
        return gray
    if kind not in DENOISERS:
        raise ValueError(f"unknown denoise filter {kind!r}; choose one of {', '.join(DENOISERS)}")
    if ksize < 3 or ksize % 2 == 0:
        raise ValueError(f"ksize must be odd and >= 3, got {ksize}")
    if kind == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    if kind == "median":
        return cv2.medianBlur(gray, ksize)
    return cv2.bilateralFilter(gray, ksize, sigma_color, sigma_space)


def binarize(gray: np.ndarray, method: str = "adaptive", block: int = None, c: float = 10) -> np.ndarray:
    """Gray -> binary with ink = 255 (dark ink on light paper).

    otsu     : ONE global threshold chosen from the histogram. Cleanest result when the light is even,
               breaks when part of the paper is in shadow.
    adaptive : the threshold is the Gaussian-weighted mean of the `block` x `block` neighbourhood minus `c`,
               so it follows the light. `block` defaults to 1/20 of the short side (at least 15).
    """
    if method == "otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    if method == "adaptive":
        block = int(block) if block else max(15, (min(gray.shape) // 20) | 1)
        return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                                     block | 1, c)
    raise ValueError(f"unknown threshold {method!r}; choose one of {', '.join(THRESHOLDS)}")


class ConfigurablePreprocessor:
    """Implements the Preprocessor protocol with a chosen filter and threshold."""

    def __init__(self, denoise: str = "gaussian", ksize: int = 3, threshold: str = "adaptive",
                 sigma_color: float = 50.0, sigma_space: float = 50.0, block: int = None, c: float = 10):
        if denoise not in DENOISERS:
            raise ValueError(f"unknown denoise filter {denoise!r}; choose one of {', '.join(DENOISERS)}")
        if threshold not in THRESHOLDS:
            raise ValueError(f"unknown threshold {threshold!r}; choose one of {', '.join(THRESHOLDS)}")
        if denoise != "none" and (ksize < 3 or ksize % 2 == 0):
            raise ValueError(f"ksize must be odd and >= 3, got {ksize}")
        self.denoise_kind, self.ksize, self.threshold = denoise, ksize, threshold
        self.sigma_color, self.sigma_space, self.block, self.c = sigma_color, sigma_space, block, c

    def gray(self, bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr

    def smooth(self, gray: np.ndarray) -> np.ndarray:
        return denoise(gray, self.denoise_kind, self.ksize, self.sigma_color, self.sigma_space)

    def binary(self, gray: np.ndarray) -> np.ndarray:
        return binarize(self.smooth(gray), self.threshold, self.block, self.c)

    def describe(self) -> str:
        filt = "no filter" if self.denoise_kind == "none" else f"{self.denoise_kind} {self.ksize}"
        return f"{filt} + {self.threshold} threshold"


class BasicPreprocessor(ConfigurablePreprocessor):
    """Baseline: Gaussian 3x3 + adaptive threshold (Gaussian mean, C = 10). Output is frozen by a test."""

    def __init__(self):
        super().__init__("gaussian", 3, "adaptive")
