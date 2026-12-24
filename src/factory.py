"""Owner: Student A. Wires modules; `fake` swaps in test doubles without editing any code."""

from . import fakes
from .grid.detector import ContourGridDetector
from .reading.reader import TemplateLetterReader
from .render.renderer import AROverlayRenderer
from .search.engine import StraightLineSearcher
from .tracking.controller import TrackingController
from .video.preprocess import BasicPreprocessor


def build(words, fake=(), truth_path=None, preprocessor=None):
    """`preprocessor`: any Preprocessor (default BasicPreprocessor), e.g. ConfigurablePreprocessor('median', 5)."""
    truth = fakes.load_truth(truth_path) if fake else None
    detector = (
        fakes.FakeDetector(truth)
        if "detector" in fake   
        else ContourGridDetector(preprocessor or BasicPreprocessor())
    )
    reader = fakes.FakeReader(truth) if "reader" in fake else TemplateLetterReader()
    searcher = (
        fakes.FakeSearcher(truth) if "searcher" in fake else StraightLineSearcher()
    )
    return TrackingController(detector, reader, searcher, words), AROverlayRenderer()
