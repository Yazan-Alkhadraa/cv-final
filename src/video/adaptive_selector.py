"""Adaptive preprocessing selection on an already detected and warped grid."""

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import numpy as np

from ..contracts import GridDetection
from ..grid.structure import analyse
from .preprocess import ConfigurablePreprocessor


# Configurations supported by the T1 benchmark findings.
# Adaptive threshold is intentionally fixed for all candidates.
CONFIGURATIONS = (
    ("gaussian_3_adaptive", "gaussian", 3, "adaptive"),
    ("median_3_adaptive", "median", 3, "adaptive"),
    ("median_5_adaptive", "median", 5, "adaptive"),
    ("bilateral_5_adaptive", "bilateral", 5, "adaptive"),
    ("bilateral_9_adaptive", "bilateral", 9, "adaptive"),
    ("none_adaptive", "none", 3, "adaptive"),
)


@dataclass(frozen=True)
class CandidateResult:
    name: str
    score: Optional[float]
    elapsed_ms: float
    accepted: bool
    reason: str


@dataclass(frozen=True)
class SelectionResult:
    selected_binary: Optional[np.ndarray]
    selected_name: Optional[str]
    score: Optional[float]
    elapsed_ms: float
    candidates: tuple[CandidateResult, ...]


class AdaptivePreprocessingSelector:
    """Compare preprocessing configurations on the same detected grid."""

    def __init__(self):
        self.preprocessors = []

        for name, denoise, ksize, threshold in CONFIGURATIONS:
            preprocessor = ConfigurablePreprocessor(
                denoise=denoise,
                ksize=ksize,
                threshold=threshold,
            )
            self.preprocessors.append((name, preprocessor))

    def select(self, detection: GridDetection) -> SelectionResult:
        """Return the best binary image without repeating grid detection."""

        total_start = perf_counter()

        best_binary = None
        best_name = None
        best_score = None

        results = []

        # Every candidate receives the exact same warped image.
        frozen_warped = detection.warped

        for name, preprocessor in self.preprocessors:
            candidate_start = perf_counter()

            # Denoising + Adaptive Threshold.
            binary = preprocessor.binary(frozen_warped)

            # Evaluate the resulting binary image.
            analysis = analyse(binary)

            elapsed_ms = (perf_counter() - candidate_start) * 1000

            if analysis is None:
                results.append(
                    CandidateResult(
                        name=name,
                        score=None,
                        elapsed_ms=elapsed_ms,
                        accepted=False,
                        reason="Grid structure analysis failed",
                    )
                )
                continue

            rows, cols, score = analysis

            # Reject candidates that changed the detected grid dimensions.
            if rows != detection.rows or cols != detection.cols:
                results.append(
                    CandidateResult(
                        name=name,
                        score=float(score),
                        elapsed_ms=elapsed_ms,
                        accepted=False,
                        reason=(
                            f"Grid mismatch: expected "
                            f"{detection.rows}x{detection.cols}, "
                            f"got {rows}x{cols}"
                        ),
                    )
                )
                continue

            results.append(
                CandidateResult(
                    name=name,
                    score=float(score),
                    elapsed_ms=elapsed_ms,
                    accepted=True,
                    reason="Valid grid dimensions",
                )
            )

            if best_score is None or score > best_score:
                best_binary = binary
                best_name = name
                best_score = float(score)

        total_elapsed_ms = (perf_counter() - total_start) * 1000

        return SelectionResult(
            selected_binary=best_binary,
            selected_name=best_name,
            score=best_score,
            elapsed_ms=total_elapsed_ms,
            candidates=tuple(results),
        )
