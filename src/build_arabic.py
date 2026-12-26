"""مثل build() الأصلي لكن بالقارئ والباحث العربيين."""
from .grid.arabic_detector import ArabicGridDetector
from .reading.arabic_reader import ArabicTemplateLetterReader
from .render.arabic_renderer import ArabicAROverlayRenderer
from .search.arabic_engine import ArabicStraightLineSearcher, load_display_words, load_words
from .tracking.arabic_controller import ArabicTrackingController
from .video.preprocess import BasicPreprocessor


def build(words_path, preprocessor=None):
    controller = ArabicTrackingController(
        ArabicGridDetector(preprocessor or BasicPreprocessor()),
        ArabicTemplateLetterReader(),
        ArabicStraightLineSearcher(),
        load_words(words_path),
    )
    return controller, ArabicAROverlayRenderer(load_display_words(words_path))
