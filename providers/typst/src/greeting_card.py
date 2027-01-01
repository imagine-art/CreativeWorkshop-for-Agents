"""Lay out a folded greeting card on one side of one sheet: front, back, inside left and inside right.

The sheet is folded twice, first across the middle with the print outside, then in half the other way, so the card
is a quarter of the sheet. Folding turns the top half upside down, so the two inside panels are printed upside down.
"""
import io
import json
import os
import re
import shutil
import struct
import tempfile
import unicodedata

import typst
from PIL import Image, ImageCms, ImageOps

import labels

INCH = 25.4
PAPERS = {"a4": (210, 297), "letter": (8.5 * INCH, 11 * INCH), "a5": (148, 210), "a3": (297, 420)}
SMALLEST = 6            # points: the smallest words that are still easy to read on a card
DPI = 300               # photos are kept at up to this sharpness on paper
BLURRY = 150            # and a photo below this many dots an inch may look soft when printed
MOST_PIXELS = 100_000_000
# Where each panel sits on the sheet, as (row, column, turned upside down), for a card whose spine is on the left of
# the front. Seen from the back, the fold that brings the top half behind turns it upside down and swaps left and
# right; folding the left half behind puts the bottom right panel in front and the bottom left one on the back.
SLOTS = {"front": (1, 1, False), "back": (1, 0, False), "inside_left": (0, 1, True), "inside_right": (0, 0, True)}
# The largest size of each text in points on a card the size of A6 (105 by 148 mm), set smaller as the words need
LARGEST = {"front": 30, "inside_left": 18, "inside_right": 22, "back": 10}
NAMES = {"front": "front_text", "inside_left": "inside_text", "inside_right": "message", "back": "back_text"}
PLACES = {"front": "the front", "inside_left": "the inside left panel", "inside_right": "the inside right panel",
          "back": "the back"}
# The words and photos arrive as data, never as markup, so a message such as "#1 @mum" is printed as it is.
SOURCE = r"""
#let data = json("card.json")
#set text(font: data.fonts, fill: rgb(data.color), top-edge: "ascender", bottom-edge: "descender")
#set par(leading: 0.45em)
#let (pw, ph, gap) = (data.panel.at(0) * 1mm, data.panel.at(1) * 1mm, data.margin * 1mm)
// The largest size up to the one asked for at which every line fits the space and no word is wider than it.
#let fit(words, longest, width, height, biggest, smallest, name, weight) = context {
  let set-in(size) = text(size: size * 1pt, weight: weight, words)
  let fits(size) = {
    measure(block(width: width, set-in(size))).height <= height and longest.all(word => measure(text(size: size * 1pt, weight: weight, word)).width <= width)
  }
  let size = biggest
  if not fits(size) {
    if not fits(smallest) { panic("does-not-fit " + name) }
    let (low, high) = (smallest, biggest)
    while high - low > 0.05 {
      let middle = (low + high) / 2
      if fits(middle) { low = middle } else { high = middle }
    }
    size = low
  }
  block(width: width, height: height, align(center + horizon, set-in(size)))
}
#let words(panel, width, height) = {
  let shown = fit(panel.text.map(line => [#line]).join(linebreak()), panel.longest, width, height,
                  panel.largest, panel.smallest, panel.name, panel.weight)
  if panel.lang != "" { text(lang: panel.lang, shown) } else { shown }
}
#let photo(name, width, height, fit) = box(width: width, height: height, clip: true,
  image(name, width: 100%, height: 100%, fit: fit))
#let inside(panel) = {
  let (width, height) = (pw - 2 * gap, ph - 2 * gap)
  if panel.photo != none and panel.text.len() > 0 {
    let below = height * panel.share
    let spacing = calc.min(4mm, height * 0.03)
    stack(dir: ttb, spacing: spacing, photo(panel.photo, width * panel.photo_width, (height - below - spacing) * panel.photo_height, panel.fit),
          words(panel, width, below))
  } else if panel.photo != none {
    align(center + horizon, photo(panel.photo, width * panel.photo_width, height * panel.photo_height, panel.fit))
  } else if panel.text.len() > 0 {
    words(panel, width, height * panel.text_height)
  }
}
#set page(width: data.sheet.at(0) * 1mm, height: data.sheet.at(1) * 1mm, margin: 0mm)
#if data.guides {
  let fold = (paint: luma(140), thickness: 0.5pt, dash: "dotted")
  place(top + left, line(start: (data.sheet.at(0) * 0.5mm, 0mm), end: (data.sheet.at(0) * 0.5mm, data.sheet.at(1) * 1mm), stroke: fold))
  place(top + left, line(start: (0mm, data.sheet.at(1) * 0.5mm), end: (data.sheet.at(0) * 1mm, data.sheet.at(1) * 0.5mm), stroke: fold))
}
#for panel in data.panels {
  let body = block(width: pw, height: ph, inset: gap, align(center + horizon, inside(panel)))
  place(top + left, dx: panel.column * pw, dy: panel.row * ph,
        if panel.turned { rotate(180deg, origin: center + horizon, body) } else { body })
}
"""


def slots(binding):
    """Each panel's (row, column, upside down) on the sheet. A card opened from the left has its spine on the right
    of the front: the front and the back change places, and the inside stays where it is."""
    if binding == "left":
        return dict(SLOTS)
    if binding == "right":
        return {**SLOTS, "front": SLOTS["back"], "back": SLOTS["front"]}
    raise ValueError("binding must be left or right")


def _choice(s, key, default, allowed):
    value = s.get(key, default)
    if value not in allowed:
        raise ValueError(f"{key} must be one of {', '.join(map(str, allowed))}, not {value!r}")
    return value


def _number(s, key, default, low, high):
    value = s.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{key} must be a number from {low:g} to {high:g}, not {value!r}")
    return float(value)


def settings(s):
    """The settings with their defaults, checked, so a call with no settings and one with every default agree."""
    found = {
        "paper": _choice(s, "paper", "a4", list(PAPERS)),
        "card": _choice(s, "card", "portrait", ["portrait", "landscape"]),
        "binding": _choice(s, "binding", "left", ["left", "right"]),
        "photo_fit": _choice(s, "photo_fit", "fill", ["fill", "whole"]),
        "margin_mm": _number(s, "margin_mm", 6, 0, 20),
        "guides": s.get("guides", True),
        "color": s.get("color", "#222222"),
    }
    for key in NAMES.values():
        value = s.get(key, "")
        if not isinstance(value, str):
            raise ValueError(f"{key} must be text, not {value!r}")
        found[key] = value
    if not isinstance(found["guides"], bool):
        raise ValueError("guides must be true or false")
    if not isinstance(found["color"], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", found["color"]):
        raise ValueError(f"color must be a colour such as #222222, not {found['color']!r}")
    return found


def geometry(s):
    """The sheet and one panel in millimetres. The card is the shape of the sheet, a quarter of its size."""
    width, height = PAPERS[s["paper"]]
    if s["card"] == "landscape":
        width, height = height, width
    panel = (width / 2, height / 2)
    if 2 * s["margin_mm"] >= min(panel) * 0.5:
        raise ValueError(f"margin_mm {s['margin_mm']:g} leaves too little room on a card of {panel[0]:g} by "
                         f"{panel[1]:g} mm. Make margin_mm smaller or choose larger paper")
    return (width, height), panel


def _lines(text):
    """The lines of a text. A typed \n, as a command line passes it, also starts a new line."""
    lines = [line.strip() for line in text.replace("\\n", "\n").replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    while lines and not lines[0]:
        lines.pop(0)
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _longest(lines):
    """The words that cannot be broken, to check that none is wider than its panel. Chinese, Japanese and Korean
    writing breaks between any two letters, so their words are left out."""
    found = {word for line in lines for word in line.split()
             if not any(unicodedata.east_asian_width(char) in ("W", "F") for char in word)}
    return sorted(found, key=len, reverse=True)[:40]


def _print_profile():
    """The sRGB profile every printed card uses. Its date is fixed, so the same card always makes the same PDF."""
    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    profile[24:36] = struct.pack(">6H", 2020, 1, 1, 0, 0, 0)
    return bytes(profile)


def _to_srgb(picture, clear, profile, name, warnings):
    """The photo in sRGB, with its transparency kept. A photo without a profile is taken to be sRGB already."""
    plain = picture.convert("RGBA" if clear else "RGB")
    if not profile:
        return plain
    if picture.mode in ("CMYK", "LAB", "L"):
        source = picture
    elif picture.mode == "LA":
        source = picture.getchannel("L")
    elif picture.mode == "1":
        source = picture.convert("L")
    else:
        source = plain.convert("RGB") if clear else plain
    try:
        converted = ImageCms.profileToProfile(source, io.BytesIO(profile), ImageCms.createProfile("sRGB"),
                                              outputMode="RGB")
    except (ImageCms.PyCMSError, OSError, ValueError):
        warnings.append(f"the {name} photo has a colour profile that cannot be read or does not match the photo; "
                        "its colours are printed as if they were sRGB. Convert the photo to sRGB first to keep its colours")
        return plain
    if clear:
        converted.putalpha(plain.getchannel("A"))
    return converted


def _photo(path, name, folder, room_mm, cover, warnings):
    """A photo turned upright as its camera meant, saved where typst reads it, at most 300 dpi for its space."""
    Image.MAX_IMAGE_PIXELS = MOST_PIXELS
    try:
        picture = Image.open(path)
        picture.load()
    except Image.DecompressionBombError:
        raise ValueError(f"the {name} photo has more than {MOST_PIXELS // 1_000_000} million pixels. "
                         "Make it smaller first") from None
    except (OSError, SyntaxError, ValueError):
        raise ValueError(f"the {name} photo cannot be read as a picture. Use a JPEG, PNG or WebP") from None
    frames = getattr(picture, "n_frames", 1)
    if frames > 1 and picture.format in ("MPO", "TIFF"):
        # Camera JPEGs can carry a second view, and a TIFF can hold several still pages. Neither is an animation.
        warnings.append(f"the {name} photo holds {frames} still images ({picture.format}); the card uses the first, "
                        "primary image. To print another one, save that image as a separate PNG or JPEG first")
    elif frames > 1:
        raise ValueError(f"the {name} photo is an animation with {picture.n_frames} frames, and a card prints one. "
                         "Save the frame you want as a PNG or JPEG first")
    profile = picture.info.get("icc_profile")
    with picture:
        picture = ImageOps.exif_transpose(picture)
    if picture.mode in ("I;16", "I;16B", "I;16L", "I"):
        # 16-bit greys are 0 to 65535; Pillow would cut them off at 255 instead of scaling them
        picture = picture.point(lambda value: value / 256).convert("L")
    elif picture.mode == "F":
        picture = picture.convert("L")
    clear = picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info
    picture = _to_srgb(picture, clear, profile, name, warnings)
    if clear and picture.getchannel("A").getextrema() == (255, 255):
        picture, clear = picture.convert("RGB"), False
    if picture.width < 2 or picture.height < 2:
        raise ValueError(f"the {name} photo is only {picture.width} by {picture.height} pixels")
    # millimetres a pixel takes on paper: a cropped photo fills its space, a whole one fits inside it
    scale = (max if cover else min)(room_mm[0] / picture.width, room_mm[1] / picture.height)
    dpi = INCH / scale
    if dpi > DPI:
        factor = DPI / dpi
        picture = picture.resize((max(1, round(picture.width * factor)), max(1, round(picture.height * factor))),
                                 Image.LANCZOS)
        dpi = DPI
    elif dpi < BLURRY:
        dpi_need = BLURRY / dpi
        warnings.append(f"the {name} photo prints at {dpi:.0f} dpi and may look soft; "
                        f"a photo {round(picture.width * dpi_need)} pixels wide or more prints sharp")
    file = f"{name}.png" if clear else f"{name}.jpg"
    printed = _print_profile()
    if clear:
        picture.save(os.path.join(folder, file), optimize=True, icc_profile=printed)
    else:
        picture.save(os.path.join(folder, file), quality=92, subsampling=0, icc_profile=printed)
    return file, round(dpi)


def plan(s, photos, language=lambda _text: ""):
    """What each panel holds and where it sits on the sheet, before any photo is read."""
    s = settings(s)
    sheet, panel = geometry(s)
    places = slots(s["binding"])
    panels = []
    for name in ("front", "back", "inside_left", "inside_right"):
        lines = _lines(s[NAMES[name]])
        code, shown = labels._right_to_left(lines, language) if lines else ("", lines)
        row, column, turned = places[name]
        has_photo = bool(photos.get(name))
        panels.append({
            "name": name, "row": row, "column": column, "turned": turned, "text": shown, "lang": code,
            "longest": _longest(shown), "largest": round(LARGEST[name] * min(panel) / 105, 2), "smallest": SMALLEST,
            "weight": "bold" if name == "front" else "regular", "photo": None,
            # the share of the space under a photo kept for its words
            "share": {"front": 0.24, "inside_left": 0.3, "back": 0.25}.get(name, 0),
            "photo_width": 0.6 if name == "back" else 1,
            "photo_height": 0.6 if name == "back" else 1,
            # the back holds a small photo or logo, shown whole so that nothing of it is cut off
            "fit": "contain" if name == "back" or s["photo_fit"] == "whole" else "cover",
            "text_height": 0.25 if name == "back" and not has_photo else 1,
        })
    return s, sheet, panel, panels


def write(photos, s, out_dir, font=None, undated="", language=lambda _text: "", kind="pdf", ppi=None):
    """The card as a PDF, with what is known about it. photos maps front, inside_left and back to files."""
    s, sheet, panel, panels = plan(s, photos, language)
    if not photos.get("front"):
        raise ValueError("a greeting card needs a photo for its front")
    margin = s["margin_mm"]
    warnings, sharpness = [], {}
    folder = tempfile.mkdtemp(dir=out_dir)
    try:
        font_paths, fonts = labels._fonts(font, folder)
        letters = labels._letters(line for p in panels for line in p["text"])
        missing = labels._missing(letters, fonts, font_paths, folder) if letters else []
        if missing:
            shown = " ".join(missing[:20]) + (f" and {len(missing) - 20} more" if len(missing) > 20 else "")
            raise ValueError(f"no font on this computer has these letters, so they would print as empty boxes: {shown}. "
                             "Give a font that has them with --font")
        inner = (panel[0] - 2 * margin, panel[1] - 2 * margin)
        for p in panels:
            path = photos.get(p["name"])
            if not path:
                continue
            words = p["share"] if p["text"] else 0
            room = (inner[0] * p["photo_width"], inner[1] * (1 - words) * p["photo_height"])
            p["photo"], sharpness[p["name"]] = _photo(path, p["name"].replace("_", "-"), folder, room, p["fit"] == "cover",
                                                      warnings)
        data = {"fonts": fonts, "color": s["color"], "sheet": sheet, "panel": panel, "margin": margin,
                "guides": s["guides"], "panels": panels}
        with open(os.path.join(folder, "card.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        source = os.path.join(folder, "card.typ")
        with open(source, "w", encoding="utf-8") as f:
            f.write(undated + SOURCE)
        try:
            made = typst.compile(source, font_paths=font_paths, format=kind, ppi=ppi)
        except typst.TypstError as exc:
            name = re.search(r"does-not-fit (\w+)", str(exc))
            if not name:
                raise
            raise ValueError(f"{NAMES[name[1]]} does not fit on {PLACES[name[1]]} even at {SMALLEST} points. Shorten "
                             "it, choose larger paper or make margin_mm smaller") from None
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if kind != "pdf":
        return made
    out = os.path.join(out_dir, "greeting-card.pdf")
    with open(out, "wb") as f:
        f.write(made)
    where = {p["name"]: ("top " if p["row"] == 0 else "bottom ") + ("left" if p["column"] == 0 else "right")
             + (", upside down" if p["turned"] else "") for p in panels}
    return {"document": {"path": out, "format": "pdf", "props": {
        "format": "pdf", "pages": 1, "paper": s["paper"], "sheet_mm": [round(v, 2) for v in sheet],
        "card_mm": [round(v, 2) for v in panel], "card": s["card"], "binding": s["binding"], "panels": where,
        "photos": len(sharpness), "photo_dpi": sharpness, "warnings": warnings, "bytes": len(made)}}}
