"""نفس AROverlayRenderer، لكن شريط الحالة يكتب العربي عبر PIL (cv2.putText لا يدعمه)."""
import arabic_reshaper
import numpy as np
from bidi.algorithm import get_display
from PIL import Image, ImageDraw, ImageFont

from ..contracts import MatchStatus
from ..reading.arabic_alphabet import find_fonts
from .renderer import AROverlayRenderer


class ArabicAROverlayRenderer(AROverlayRenderer):

    def __init__(self, display_words=None, smoothing=0.25, line_width=22):
        super().__init__(smoothing, line_width)
        self.display_words = display_words or {}
        # BASIC: التشكيل والاتجاه نعملهما نحن، حتى لا ينعكس النص مرتين
        self.font = ImageFont.truetype(find_fonts()[0], 18,
                                       layout_engine=ImageFont.Layout.BASIC)

    def _shape(self, text):
        return get_display(arabic_reshaper.reshape(text))

    def _status_layout(self, scene, width):
        """الكلمات مرتبة من اليمين إلى اليسار."""
        placements = []
        right, y = width - 12, 34
        for index, match in enumerate(scene.matches):
            color = self.COLORS[index % len(self.COLORS)]
            word = self.display_words.get(match.word, match.word)
            if match.status == MatchStatus.DOUBT:
                word += " ؟"
            elif match.status == MatchStatus.NOT_FOUND:
                word, color = word + " ✗", (150, 150, 150)
            label = self._shape(word)
            text_width = int(self.font.getlength(label))
            if right < width - 12 and right - text_width < 12:
                right, y = width - 12, y + 28
            placements.append((label, color, right - text_width, y))
            right -= text_width + 20
        return max(66, y + 32), placements

    def _draw_status(self, panel, scene, fps):
        width = panel.shape[1]
        _height, placements = self._status_layout(scene, width)
        image = Image.new("RGB", (width, panel.shape[0]), (25, 25, 25))
        draw = ImageDraw.Draw(image)
        state = f"{scene.state.name}  {scene.rows}x{scene.cols}  FPS {fps:.1f}"
        draw.text((12, 5), state, font=self.font, fill=(255, 255, 255))
        for label, color, x, y in placements:
            draw.text((x, y), label, font=self.font, fill=color[::-1])   # BGR -> RGB
        panel[:] = np.asarray(image)[:, :, ::-1]
        return panel
