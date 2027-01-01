"""The lines of a specimen sheet, and how they are stacked into one picture."""
import unicodedata
from types import SimpleNamespace

SENTENCE = "The quick brown fox jumps over the lazy dog."
ROWS = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz", "0123456789 & ! ? . , : ; @ # %")
MOST_HEIGHT = 12000


def sizes(value):
    try:
        found = [int(part) for part in str(value).split(",") if part.strip()]
    except ValueError:
        raise ValueError("write sizes as whole numbers with commas, such as 72,48,24") from None
    if not found or len(found) > 12 or not all(6 <= size <= 300 for size in found):
        raise ValueError("give 1 to 12 sizes from 6 to 300 pixels")
    return found


def shown(font, text):
    """The characters of a text that the font can draw, keeping single spaces."""
    kept = "".join(c for c in text if c.isspace() or font.get_nominal_glyph(ord(c)) is not None)
    return " ".join(kept.split())


def own_characters(font, unicodes):
    """Prefer letters, then show digits and signs in code point order."""
    letters = [chr(code) for code in sorted(unicodes)
               if unicodedata.category(chr(code))[0] in "LNPS" and font.get_nominal_glyph(code) is not None]
    letters.sort(key=lambda c: not unicodedata.category(c).startswith("L"))
    return "".join(letters[:40])


def fitting(text, measure, room):
    """The text cut after a word, or a character, so that it is no wider than the room."""
    if measure(text) <= room:
        return text
    cut = text
    while cut and measure(cut) > room:
        cut = cut.rsplit(" ", 1)[0] if " " in cut else cut[:-1]
    return cut


def stack(lines, width, margin):
    """lines: (raster, size, right to left). Returns one coverage picture that _save_png can write."""
    height = margin * 2 + sum(int(size * 0.45) + raster.extents.height for raster, size, _ in lines)
    if height > MOST_HEIGHT:
        raise ValueError("the sheet would be too tall: use fewer or smaller sizes")
    page = bytearray(width * height)
    top = margin
    for raster, size, right_to_left in lines:
        box, pixels = raster.extents, raster.buffer
        left = width - margin - box.width if right_to_left else margin
        left = max(0, left)
        take = min(box.width, width - left)
        for row in range(box.height):
            start = (top + row) * width + left
            page[start:start + take] = pixels[row * box.stride:row * box.stride + take]
        top += box.height + int(size * 0.45)
    extents = SimpleNamespace(width=width, height=height, stride=width)
    return SimpleNamespace(buffer=bytes(page), extents=extents)
