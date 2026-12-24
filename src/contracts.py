"""Shared data types and interfaces.  FROZEN: change only by a PR approved by all affected owners.

Conventions
  image points : (x, y) pixels in the full-resolution, already un-mirrored frame
  grid points  : (x, y) pixels in the warped grid; one cell = CELL x CELL
  cells        : (row, col), 0-based
  H            : image -> warped grid          H_inv : warped grid -> image
  corners      : float32 (4, 2), image points of warped (0,0), (W,0), (W,H), (0,H)
  The paper may be rotated: the detector frame is NOT necessarily upright.
  Only T3 cares; every cell it publishes is expressed in the detector frame.
"""
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol
import numpy as np

CELL = 64
DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))  # (drow, dcol)


@dataclass(frozen=True)
class Frame:
    image: np.ndarray          # BGR uint8
    index: int
    timestamp: float


@dataclass(frozen=True)
class GridDetection:
    corners: np.ndarray
    rows: int
    cols: int
    H: np.ndarray
    H_inv: np.ndarray
    warped: np.ndarray         # gray uint8, shape (rows*CELL, cols*CELL)
    score: float               # 0..1


@dataclass(frozen=True)
class CellReading:
    letter: str                # "" if nothing readable
    confidence: float          # 0..1
    candidates: tuple          # ((letter, score), ...) best first, up to 3


LetterMatrix = list            # list[list[CellReading]]  (rows x cols)


class MatchStatus(Enum):
    FOUND = "found"
    DOUBT = "found with doubt"
    NOT_FOUND = "not found"


@dataclass(frozen=True)
class WordMatch:
    word: str
    status: MatchStatus
    cells: tuple = ()          # ((row, col), ...) first letter -> last letter


class TrackState(Enum):
    SEARCH = 1
    LOCK = 2
    READ = 3
    TRACK = 4
    LOST = 5


@dataclass(frozen=True)
class Scene:
    """Everything the renderer needs for one frame (produced by T4, consumed by T5)."""
    state: TrackState
    H_inv: Optional[np.ndarray] = None
    rows: int = 0
    cols: int = 0
    matches: tuple = ()                    # tuple[WordMatch]
    occluded: Optional[np.ndarray] = None  # bool (rows, cols), True = covered
    result_version: int = 0                # bump whenever matches change (overlay cache key)


class Preprocessor(Protocol):
    def gray(self, bgr: np.ndarray) -> np.ndarray: ...
    def binary(self, gray: np.ndarray) -> np.ndarray: ...   # ink = 255


class GridDetector(Protocol):
    def detect(self, bgr: np.ndarray, hint_corners: Optional[np.ndarray] = None) -> Optional[GridDetection]: ...


class LetterReader(Protocol):
    def read(self, warped: np.ndarray, rows: int, cols: int) -> LetterMatrix: ...


class WordSearcher(Protocol):
    def search(self, matrix: LetterMatrix, words: list) -> list: ...   # list[WordMatch]


class Controller(Protocol):
    def step(self, frame: Frame) -> Scene: ...
    def reset(self) -> None: ...


class Renderer(Protocol):
    def render(self, bgr: np.ndarray, scene: Scene, fps: float) -> np.ndarray: ...


def warped_to_cell_maps(rows: int, cols: int, k: int):
    """For a matrix read from np.rot90(warped, k): upright (r, c) -> detector-frame (r, c)."""
    index = np.rot90(np.arange(rows * cols).reshape(rows, cols), k)
    return {(r, c): divmod(int(index[r, c]), cols)
            for r in range(index.shape[0]) for c in range(index.shape[1])}
    