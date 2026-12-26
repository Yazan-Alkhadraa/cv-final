"""Zero-mean Normalized Cross-Correlation (same as TM_CCOEFF_NORMED)."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def match_template(image, template):
    image = image.astype(np.float64)
    t = template.astype(np.float64)
    t -= t.mean()
    windows = sliding_window_view(image, t.shape)

    # sum(t) == 0, so the window mean cancels in the numerator
    num = np.einsum("ijkl,kl->ij", windows, t)
    total = windows.sum(axis=(2, 3))
    squares = np.einsum("ijkl,ijkl->ij", windows, windows)
    variance = np.maximum(squares - total**2 / t.size, 0)
    den = np.sqrt(variance * (t**2).sum())
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)
