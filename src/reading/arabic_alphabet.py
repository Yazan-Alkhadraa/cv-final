"""الحروف العربية الـ28: لكل حرف شكل أساسي (body) وعدد نقاط وموضعها."""
import os

ABOVE, BELOW, NONE = "above", "below", "none"

# letter: (body_group, dot_count, dot_position)
# نقطة الجيم داخل الحوض وجسم الحرف فوقها، لذلك تعتبر below
LETTERS = {
    "ا": ("ا", 0, NONE),
    "ب": ("ٮ", 1, BELOW), "ت": ("ٮ", 2, ABOVE), "ث": ("ٮ", 3, ABOVE),
    "ج": ("ح", 1, BELOW), "ح": ("ح", 0, NONE),  "خ": ("ح", 1, ABOVE),
    "د": ("د", 0, NONE),  "ذ": ("د", 1, ABOVE),
    "ر": ("ر", 0, NONE),  "ز": ("ر", 1, ABOVE),
    "س": ("س", 0, NONE),  "ش": ("س", 3, ABOVE),
    "ص": ("ص", 0, NONE),  "ض": ("ص", 1, ABOVE),
    "ط": ("ط", 0, NONE),  "ظ": ("ط", 1, ABOVE),
    "ع": ("ع", 0, NONE),  "غ": ("ع", 1, ABOVE),
    "ف": ("ف", 1, ABOVE), "ق": ("ق", 2, ABOVE),
    "ك": ("ك", 0, NONE),  "ل": ("ل", 0, NONE),  "م": ("م", 0, NONE),
    "ن": ("ن", 1, ABOVE), "ه": ("ه", 0, NONE),  "و": ("و", 0, NONE),
    "ي": ("ي", 2, BELOW),
}

FONT_DIRS = (
    os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"),
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/truetype/freefont",
    "/System/Library/Fonts/Supplemental",
)
FONT_FILES = ("arial.ttf", "tahoma.ttf", "times.ttf", "segoeui.ttf",
              "Arial.ttf", "Tahoma.ttf", "DejaVuSans.ttf")


def find_fonts():
    found, seen = [], set()
    for directory in FONT_DIRS:
        for name in FONT_FILES:
            path = os.path.join(directory, name)
            if os.path.isfile(path) and name.lower() not in seen:
                seen.add(name.lower())
                found.append(path)
    if not found:
        raise FileNotFoundError("no Arabic-capable font found; add its path to FONT_FILES/FONT_DIRS")
    return found
