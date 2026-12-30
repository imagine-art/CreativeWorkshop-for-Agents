"""Place the words with word_cloud, and write them as a picture and as outlines."""
import math
import os
import re
import sys
import unicodedata
from random import Random
from xml.sax.saxutils import escape

import arabic_reshaper
import matplotlib
import numpy as np
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont, ImageOps
from wordcloud import WordCloud

import words
from stop import Stop

FONTS = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "font")
PLAN = 800                      # the words are placed on a plan with this longer side
SMALLEST = 6                    # letters on the plan
ON_LIGHT = "#1d4ed8,#c2410c,#047857,#7c3aed,#be185d,#334155"
ON_DARK = "#93c5fd,#fdba74,#6ee7b7,#c4b5fd,#f9a8d4,#e2e8f0"
JOINED = re.compile(r"[\u0700-\u074f\u0780-\u07bf\u0900-\u0dff\u0e00-\u0eff\u0f00-\u109f\u1780-\u17ff\u1800-\u18af]")


def _colour(value, name):
    found = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})", value.strip())
    if not found:
        raise Stop("setting.invalid", f"{name} has {value.strip()!r}, which is not a colour", "use hex colours such as #1d4ed8")
    text = "".join(c * 2 for c in found[1]) if len(found[1]) == 3 else found[1]
    return "#" + text.lower()


def _dark(colour):
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return 0.299 * r + 0.587 * g + 0.114 * b < 128


def shown(word):
    """The letters in the order and the form in which they are drawn, from left to right."""
    kinds = {unicodedata.bidirectional(letter) for letter in word}
    if "AL" in kinds:
        word = arabic_reshaper.reshape(word)
    if not kinds & {"AL", "R"}:
        return word
    # Turn everything around, and then the numbers and foreign words back.
    parts = re.findall(r"[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff]+|[^\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufeff\s]+|\s+", word)
    clusters = [re.findall(r".[\u0591-\u05c7]*", part)[::-1] if "\u0590" <= part[0] <= "\u08ff" or part[0] >= "\ufb1d" else [part] for part in parts]
    return "".join("".join(cluster) for cluster in reversed(clusters))


def _missing(path, letters):
    try:
        with open(path, "rb") as f, TTFont(f, fontNumber=0, lazy=True) as font:
            cmap = font.getBestCmap() or {}
    except Exception as exc:
        raise Stop("font.unreadable", "the font cannot be read", "give a TTF or OTF font") from exc
    return sorted(letter for letter in letters if ord(letter) not in cmap and not letter.isspace())


def _font(given, names):
    letters = set("".join(names))
    if any(JOINED.match(letter) for letter in letters):
        raise Stop("words.script", "the letters of this language change their shape next to each other, which this tool cannot do", "use Latin, Cyrillic, Greek, Arabic, Urdu, Hebrew, Chinese, Japanese or Korean words")
    if given:
        lost = _missing(given, letters)
        if lost:
            raise Stop("font.letters", "the font has no " + " ".join(lost[:10]), "give a font with all letters of the words")
        return given
    for path in (os.path.join(FONTS, "Poppins-SemiBold.ttf"), os.path.join(FONTS, "Amiri-Bold.ttf"),
                 os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans-Bold.ttf")):
        lost = _missing(path, letters)
        if not lost:
            return path
    raise Stop("font.letters", "our fonts have no " + " ".join(lost[:10]), "give a font with these letters as the font input")


# ---------------------------------------------------------------- shapes

def _shape(name, given, wide, high):
    """Where words can stand: 0, and 255 where not. None for the whole picture."""
    if given:
        try:
            with Image.open(given) as image:
                image = ImageOps.exif_transpose(image).convert("RGBA")
        except Exception as exc:
            raise Stop("outline.unreadable", "the outline cannot be read as a picture", "give a PNG or JPEG; for an SVG use vector.render.raster") from exc
        alpha = image.getchannel("A")
        if alpha.getextrema()[0] < 128:                 # a cut-out: its visible part
            part = alpha.point(lambda v: 255 if v >= 128 else 0)
        else:
            part = image.convert("L").point(lambda v: 255 if v < 128 else 0)
        box = part.getbbox()
        if not box or np.asarray(part).mean() > 252:
            raise Stop("outline.empty", "the outline has no dark shape on a light or transparent background", "give a black shape on white, or a cut-out PNG")
        part = part.crop(box)
    elif name == "rectangle":
        return None
    else:
        part = Image.new("L", (1200, 1200))
        draw = ImageDraw.Draw(part)
        if name == "circle":
            draw.ellipse((0, 0, 1199, 1199), fill=255)
        elif name == "heart":
            turns = [math.tau * i / 400 for i in range(400)]
            draw.polygon([(600 + 37 * 16 * math.sin(t) ** 3, 520 - 37 * (13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t))) for t in turns], fill=255)
        elif name == "star":
            draw.polygon([(600 + r * math.sin(math.pi * i / 5), 620 - r * math.cos(math.pi * i / 5)) for i in range(10) for r in [600 if i % 2 == 0 else 300]], fill=255)
        elif name == "cloud":
            for x, y, r in ((270, 660, 230), (520, 480, 290), (840, 540, 240), (980, 710, 190)):
                draw.ellipse((x - r, y - r, x + r, y + r), fill=255)
            draw.rounded_rectangle((60, 600, 1170, 900), 150, fill=255)
        part = part.crop(part.getbbox())
    k = min(wide / part.width, high / part.height)
    part = part.resize((max(1, round(part.width * k)), max(1, round(part.height * k))), Image.LANCZOS)
    plan = Image.new("L", (wide, high))
    plan.paste(part, ((wide - part.width) // 2, (high - part.height) // 2))
    return np.where(np.asarray(plan) >= 128, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- placing

def _place(weights, font, mask, wide, high, settings, colours, background):
    seed = int(settings.get("seed", 1))
    names = {shown(word): amount for word, amount in weights}

    def paint(*_, random_state=None, **__):
        paint.last = random_state.choice([c for c in colours if c != paint.last] or colours)
        return paint.last

    def attempt(largest):
        paint.last = None
        cloud = WordCloud(font_path=font, width=wide, height=high, mask=mask, margin=3, max_words=len(names), min_font_size=SMALLEST, max_font_size=largest,
                          relative_scaling=float(settings.get("scaling", 0.5)), prefer_horizontal=1 - float(settings.get("vertical", 0.1)), random_state=Random(seed),
                          color_func=paint, mode="RGBA", background_color=background)
        return cloud.generate_from_frequencies(names)

    try:
        best = attempt(None)
        largest = max(size for _, size, *_ in best.layout_)
        for _ in range(5):                              # smaller words until all of them have a place
            if len(best.layout_) == len(names) or largest * 0.75 < SMALLEST:
                break
            largest = int(largest * 0.75)
            other = attempt(largest)
            if len(other.layout_) > len(best.layout_):
                best = other
    except ValueError as exc:
        raise Stop("shape.too-small", "there is no room for the words", "use a larger picture or a wider shape") from exc
    return best


def _outline(font, glyphs, cmap, word):
    """(draw into a pen with this transform, the box around the letters) in units of the font"""
    def draw(pen, a, b, c, d, e, f):
        x = 0
        for letter in word:
            glyph = glyphs[cmap.get(ord(letter), ".notdef")]
            glyph.draw(TransformPen(pen, (a, b, c, d, e + a * x, f + b * x)))
            x += glyph.width
    pen = BoundsPen(glyphs)
    draw(pen, 1, 0, 0, 1, 0, 0)
    return draw, pen.bounds


def _svg(cloud, placed, path, wide, high, title, background):
    font = TTFont(cloud.font_path, fontNumber=0)
    glyphs, cmap = font.getGlyphSet(), font.getBestCmap()
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{wide}" height="{high}" viewBox="0 0 {wide} {high}" role="img"><title>{escape(title)}</title>']
    if background:
        parts.append(f'<rect width="{wide}" height="{high}" fill="{background}"/>')
    for name, word, x, y, w, h, turned, colour in placed:
        draw, box = _outline(font, glyphs, cmap, word)
        if box is None:
            continue
        left, bottom, right, top = box
        # Fill exactly the room that the word has in the picture.
        across, down = (h, w) if turned else (w, h)
        kx, ky = across / max(right - left, 1), down / max(top - bottom, 1)
        pen = SVGPathPen(glyphs, lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        if turned:                                      # from the bottom to the top
            draw(pen, 0, -kx, -ky, 0, x + top * ky, y + h + left * kx)
        else:
            draw(pen, kx, 0, 0, -ky, x - left * kx, y + top * ky)
        parts.append(f'<path fill="{colour}" d="{pen.getCommands()}"><title>{escape(name)}</title></path>')
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(parts) + "\n</svg>\n")


def write(source, given_font, outline, settings, out_dir):
    weights, notes = words.read(source, settings)
    count = len(weights)
    weights = sorted(weights.items(), key=lambda item: (-item[1], item[0]))[:int(settings.get("words", 100))]
    back = str(settings.get("background", "#ffffff")).strip()
    background = None if back.lower() == "transparent" else _colour(back, "background")
    chosen = str(settings.get("colors", "")).strip() or (ON_DARK if background and _dark(background) else ON_LIGHT)
    colours = [_colour(part, "colors") for part in chosen.split(",") if part.strip()]
    wide, high = int(settings.get("width", 1600)), int(settings.get("height", 900))
    edge = round(min(wide, high) * 0.025)
    k = max(wide, high) / PLAN
    across, down = max(1, int((wide - 2 * edge) / k)), max(1, int((high - 2 * edge) / k))

    names = {}
    for word, _ in weights:
        names.setdefault(shown(word), word)
    font = _font(given_font, names)
    cloud = _place(weights, font, _shape(settings.get("shape", "rectangle"), outline, across, down), across, down, settings, colours, background)

    image = Image.new("RGBA", (wide, high), background or (0, 0, 0, 0))
    draw, placed = ImageDraw.Draw(image), []
    for (word, _), size, (y, x), turn, colour in cloud.layout_:
        letters = ImageFont.TransposedFont(ImageFont.truetype(font, max(1, int(size * k))), orientation=turn)
        x, y = edge + int(x * k), edge + int(y * k)
        draw.text((x, y), word, fill=colour, font=letters)
        box = letters.getmask(word).getbbox()           # the ink alone, without the space beside it
        if box is None:
            continue
        placed.append((names[word], word, x + box[0], y + box[1], box[2] - box[0], box[3] - box[1], turn is not None, colour))
    picture, vector = os.path.join(out_dir, "cloud.png"), os.path.join(out_dir, "cloud.svg")
    image.convert("RGB" if background else "RGBA").save(picture)
    _svg(cloud, placed, vector, wide, high, "Word cloud: " + ", ".join(item[0] for item in placed[:10]), background)

    there = {item[0] for item in placed}
    left = [word for word, _ in weights if word not in there]
    notes |= {"width": wide, "height": high, "words": len(placed), "found": count, "most": {word: int(n) if n == int(n) else n for word, n in weights[:10]}}
    if left:
        notes["no_room"] = left[:50]
    return {"image": {"path": picture, "format": "png", "props": notes}, "vector": {"path": vector, "format": "svg", "props": {"width": wide, "height": high}}}
