"""Shared tool: artificial image degradations for experiments (T1 part 2).

All functions take a uint8 image (gray or BGR) and return a new uint8 image of the same shape.
Every random function takes a `seed`, so an experiment can be repeated exactly.

    noisy = gaussian_noise(frame, sigma=15, seed=1)
    noisy = salt_pepper(frame, amount=0.03, seed=1)
    lit   = uneven_light(frame, "shadow")            # one of LIGHTING
    blur  = motion_blur(frame, length=9, angle=30)   # length in pixels, angle in degrees
"""
from __future__ import annotations
import cv2
import numpy as np

LIGHTING = ("none", "ramp", "spot", "shadow")


def gaussian_noise(img: np.ndarray, sigma: float, seed: int = 0) -> np.ndarray:
    """Additive Gaussian noise, independent per pixel and per channel (sensor noise in dim light)."""
    if sigma <= 0:
        return img.copy()
    rng = np.random.default_rng(seed)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def salt_pepper(img: np.ndarray, amount: float, seed: int = 0) -> np.ndarray:
    """A fraction `amount` of the pixels becomes pure black or pure white (dead / hot pixels, bit errors)."""
    out = img.copy()
    if amount <= 0:
        return out
    chance = np.random.default_rng(seed).random(img.shape[:2])
    out[chance < amount / 2] = 0
    out[(chance >= amount / 2) & (chance < amount)] = 255
    return out


def light_gain(shape, kind: str) -> np.ndarray:
    """float32 (H, W) multiplier that imitates one kind of uneven lighting.

    ramp   : left side 55% as bright as the right side (a lamp at one side)
    spot   : a bright spot with dim corners (desk lamp right above the paper)
    shadow : the right half is in a soft-edged diagonal shadow at 40% (a hand, the phone, a wall)
    """
    h, w = shape[:2]
    x = np.arange(w, dtype=np.float32)[None, :]
    y = np.arange(h, dtype=np.float32)[:, None]
    if kind == "none":
        return np.ones((h, w), np.float32)
    if kind == "ramp":
        return np.broadcast_to(np.linspace(0.45, 1.0, w, dtype=np.float32), (h, w)).copy()
    if kind == "spot":
        d2 = (x - 0.35 * w) ** 2 + (y - 0.4 * h) ** 2
        return (0.3 + 0.7 * np.exp(-d2 / (2 * (0.32 * w) ** 2))).astype(np.float32)
    if kind == "shadow":
        a = np.radians(20)
        s = (x - 0.5 * w) * np.cos(a) + (y - 0.5 * h) * np.sin(a)          # signed distance to the shadow edge
        return (1.0 - 0.6 * np.clip(0.5 + s / 80.0, 0.0, 1.0)).astype(np.float32)
    raise ValueError(f"unknown lighting {kind!r}; choose one of {', '.join(LIGHTING)}")


def uneven_light(img: np.ndarray, kind: str) -> np.ndarray:
    gain = light_gain(img.shape, kind)
    if img.ndim == 3:
        gain = gain[:, :, None]
    return np.clip(img.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def motion_blur_kernel(length: int, angle: float) -> np.ndarray:
    """Line-shaped point spread function: the camera moved `length` pixels in direction `angle` (degrees,
    0 = horizontal, counter-clockwise on screen) during the exposure. Sums to 1."""
    length = int(length)
    if length <= 1:
        return np.ones((1, 1), np.float32)
    size = length | 1
    c = size // 2
    a = np.radians(angle)
    dx, dy = np.cos(a) * (length - 1) / 2, -np.sin(a) * (length - 1) / 2
    kernel = np.zeros((size, size), np.uint8)
    cv2.line(kernel, (int(round(c - dx)), int(round(c - dy))), (int(round(c + dx)), int(round(c + dy))), 255, 1)
    return kernel.astype(np.float32) / kernel.sum()


def motion_blur(img: np.ndarray, length: int, angle: float = 0.0) -> np.ndarray:
    if length <= 1:
        return img.copy()
    return cv2.filter2D(img, -1, motion_blur_kernel(length, angle), borderType=cv2.BORDER_REPLICATE)


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    """Peak signal-to-noise ratio in dB between two uint8 images (higher = closer). 99 dB if identical."""
    mse = float(np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))
