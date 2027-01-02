"""Turn 3 or 4 photos into classic 2x6 in photo-booth strips, laid out two to a 4x6 in (10x15 cm) print sheet.

Each sheet holds two identical 2x6 in strips side by side (vertical) or stacked (horizontal), so you print once at
300 DPI (PDF or PNG) and slice once down the middle to get two strips.
"""
import io
import json
import os
import re
import shutil
import struct
import tempfile
import unicodedata
import zipfile

import typst
from PIL import Image, ImageCms, ImageOps

import labels

INCH = 25.4
SHEET_SHORT_MM = 4.0 * INCH          # 101.6 mm
SHEET_LONG_MM = 6.0 * INCH           # 152.4 mm
STRIP_SHORT_MM = 2.0 * INCH          # 50.8 mm
STRIP_LONG_MM = 6.0 * INCH           # 152.4 mm
DPI = 300                            # 4x6 in at 300 DPI = 1200x1800 px
BLURRY = 150                         # below this effective DPI on paper a photo may look soft
MOST_PIXELS = 100_000_000
MOST_BYTES = 400_000_000
PICTURES = re.compile(r"\.(jpe?g|png|webp|gif|tiff?|bmp|mpo)$", re.I)

STRIP_COLOURS = {
    "white": "#ffffff",
    "cream": "#f6efe0",
    "black": "#181818",
    "pink": "#f7cad5",
    "blue": "#c9dcf2",
    "mint": "#c9ebd9",
    "yellow": "#f9e9a8",
}
ORIENTATIONS = ("vertical", "horizontal")
COLOR_MODES = ("color", "bw", "sepia")
FRAME_COUNTS = (3, 4)

# Footer band reserved for the caption/date (or classic deeper bottom margin on vertical strips).
VERTICAL_FOOTER_CAPTION_MM = 16.0
VERTICAL_FOOTER_PLAIN_MM = 10.0
HORIZONTAL_FOOTER_CAPTION_MM = 9.5

# Captions arrive as JSON data, never as Typst markup, so "#1 @party 2027" prints literally.
SOURCE = r"""
#let data = json("strip.json")
#set text(font: data.fonts, fallback: true, top-edge: "ascender", bottom-edge: "descender")
#set par(leading: 0.3em)
#let footer_text(c, width, height) = context {
  let body = {
    set text(fill: rgb(c.ink))
    if c.lang != "" { set text(lang: c.lang, dir: rtl) }
    c.lines.map(line => [#line]).join(linebreak())
  }
  let fits(size) = {
    measure(block(width: width, text(size: size * 1pt, body))).height <= height and c.longest.all(word => measure(text(size: size * 1pt, [#word])).width <= width)
  }
  let size = c.largest
  if not fits(size) {
    if not fits(c.smallest) { panic("does-not-fit") }
    let (low, high) = (c.smallest, c.largest)
    while high - low > 0.05 {
      let middle = (low + high) / 2
      if fits(middle) { low = middle } else { high = middle }
    }
    size = low
  }
  block(width: width, height: height, align(center + horizon, text(size: size * 1pt, body)))
}
#set page(width: data.sheet.at(0) * 1mm, height: data.sheet.at(1) * 1mm, margin: 0mm, fill: rgb(data.strip_color))
#for strip in data.strips {
  for f in strip.frames {
    place(top + left, dx: f.x * 1mm, dy: f.y * 1mm,
      box(width: f.w * 1mm, height: f.h * 1mm, clip: true,
          image(f.photo, width: 100%, height: 100%, fit: "cover")))
  }
  if data.caption != none {
    place(top + left, dx: strip.footer.x * 1mm, dy: strip.footer.y * 1mm,
          footer_text(data.caption, strip.footer.w * 1mm, strip.footer.h * 1mm))
  }
}
#if data.cut_marks {
  let guide = data.guide
  place(top + left, line(
    start: (guide.dash.at(0) * 1mm, guide.dash.at(1) * 1mm),
    end: (guide.dash.at(2) * 1mm, guide.dash.at(3) * 1mm),
    stroke: (paint: rgb(guide.dash_color), thickness: 0.25pt, dash: (2pt, 2.5pt)),
  ))
  for tick in guide.ticks {
    place(top + left, line(
      start: (tick.at(0) * 1mm, tick.at(1) * 1mm),
      end: (tick.at(2) * 1mm, tick.at(3) * 1mm),
      stroke: 0.45pt + rgb(guide.tick_color),
    ))
  }
}
"""


def _choice(s, key, default, allowed):
    value = s.get(key, default)
    if isinstance(value, bool) or value not in allowed:
        raise ValueError(f"{key} must be one of {', '.join(map(str, allowed))}, not {value!r}")
    return value


def _number(s, key, default, low, high):
    value = s.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{key} must be a number from {low:g} to {high:g}, not {value!r}")
    return float(value)


def _colour(value, key):
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a colour such as #ffffff, not {value!r}")
    named = STRIP_COLOURS.get(value.strip().lower())
    if named:
        return named
    if re.fullmatch(r"#[0-9a-fA-F]{6}", value.strip()):
        return value.strip().lower()
    raise ValueError(f"{key} must be one of {', '.join(STRIP_COLOURS)}, or a colour such as #1d1d1d, not {value!r}")


def settings(s):
    """Validate and normalize settings so {} and explicit schema defaults behave identically."""
    found = {
        "frames": int(_choice(s, "frames", 4, FRAME_COUNTS)),
        "orientation": _choice(s, "orientation", "vertical", ORIENTATIONS),
        "border_mm": _number(s, "border_mm", 3.5, 1.5, 8.0),
        "gap_mm": _number(s, "gap_mm", 2.5, 0.0, 8.0),
        "strip_color": _colour(s.get("strip_color", "white"), "strip_color"),
        "color_mode": _choice(s, "color_mode", "color", COLOR_MODES),
        "caption": s.get("caption", ""),
        "cut_marks": s.get("cut_marks", True),
    }
    if not isinstance(found["caption"], str):
        raise ValueError(f"caption must be text, not {found['caption']!r}")
    if not isinstance(found["cut_marks"], bool):
        raise ValueError("cut_marks must be true or false")
    return found


def _rgb(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def _luma(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def ink_for(strip_color):
    """High-contrast ink colour for the footer text."""
    return "#262626" if _luma(_rgb(strip_color)) >= 110 else "#f2f2f2"


def guide_colours(strip_color):
    """Visible tick and dashed-line colours for the centre cut guide."""
    if _luma(_rgb(strip_color)) >= 110:
        return "#404040", "#9a9a9a"
    return "#d8d8d8", "#787878"


# ---------------------------------------------------------------- photos

def _natural(name):
    return [(1, int(part), "") if part.isdigit() else (0, 0, part.lower()) for part in re.split(r"(\d+)", name) if part]


def photos_in(path, folder, expected):
    """Extract photos from a ZIP in natural filename order (2 before 10) and check the exact frame count."""
    if not zipfile.is_zipfile(path):
        raise ValueError(
            f"photos must be a ZIP archive containing {expected} photos (JPEG, PNG or WebP). "
            "Always pass a ZIP at the CLI and in recipes"
        )
    found = []
    with zipfile.ZipFile(path) as archive:
        entries = [
            e for e in archive.infolist()
            if not e.is_dir()
            and PICTURES.search(e.filename)
            and "__MACOSX" not in e.filename
            and not os.path.basename(e.filename).startswith(".")
        ]
        if sum(e.file_size for e in entries) > MOST_BYTES:
            raise ValueError("the photos are larger than 400 MB in total. Make them smaller first")
        entries.sort(key=lambda e: _natural(e.filename))
        for number, entry in enumerate(entries):
            name = f"in{number:03d}" + os.path.splitext(entry.filename)[1].lower()
            target = os.path.join(folder, name)
            with open(target, "wb") as f:
                f.write(archive.read(entry))
            found.append((entry.filename, target))
    count = len(found)
    if count == 0:
        raise ValueError(f"the ZIP holds no photos. Put {expected} JPEG, PNG or WebP pictures in it")
    if count < expected:
        if count == 3 and expected == 4:
            raise ValueError("the ZIP has 3 photos, but frames is 4. Pass --frames 3 for a 3-frame strip, or add 1 more photo")
        raise ValueError(f"the ZIP has {count} photo{'s' if count != 1 else ''}, but a {expected}-frame strip needs {expected} photos. "
                         f"Add {expected - count} more photo{'s' if expected - count != 1 else ''}")
    if count > expected:
        if count == 4 and expected == 3:
            raise ValueError("the ZIP has 4 photos, but frames is 3. Pass --frames 4 for a 4-frame strip, or remove 1 photo")
        raise ValueError(f"the ZIP has {count} photos, and a {expected}-frame strip holds exactly {expected}. "
                         f"Put {expected} photos in the ZIP")
    return found


def _several_frames(image):
    """Whether using only the first frame would discard an animation frame, page, or stereo view.

    Allows MPO files whose extra images are only previews/thumbnails.
    """
    if getattr(image, "n_frames", 1) == 1:
        return False
    if image.format != "MPO":
        return True
    width, height = image.size
    kinds = [entry["Attribute"]["MPType"] for entry in image.mpinfo.get(0xB002, ())]
    try:
        for n in range(1, image.n_frames):
            try:
                image.seek(n)
            except (OSError, ValueError, SyntaxError, EOFError):
                continue
            smaller = image.width < width and image.height < height
            kind = kinds[n] if n < len(kinds) else "Unknown"
            if not (kind.startswith("Large Thumbnail") or (kind == "Undefined" and smaller)):
                return True
        return False
    finally:
        image.seek(0)


def _print_profile():
    """Deterministic sRGB ICC profile so identical inputs always produce byte-identical outputs."""
    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    profile[24:36] = struct.pack(">6H", 2020, 1, 1, 0, 0, 0)
    return bytes(profile)


def _to_srgb(picture, clear, profile, name, warnings):
    """Convert to sRGB keeping alpha when present. Photos without an ICC profile are treated as sRGB."""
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
        converted = ImageCms.profileToProfile(
            source, io.BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB"
        )
    except (ImageCms.PyCMSError, OSError, ValueError):
        warnings.append(
            f"{name} has a colour profile that cannot be read or does not match the photo; its colours "
            "are printed as if they were sRGB. Convert the photo to sRGB first to keep its colours"
        )
        return plain
    if clear:
        converted.putalpha(plain.getchannel("A"))
    return converted


def apply_color_mode(picture, mode):
    """Apply color, BT.709 black-and-white, or warm sepia over BT.709 luma."""
    if mode == "color":
        return picture
    grey = picture.convert("L", (0.2126, 0.7152, 0.0722, 0))
    if mode == "bw":
        return Image.merge("RGB", (grey, grey, grey))
    # sepia: warm classic photo-booth tone built from BT.709 luma
    red = [min(255, round(v * 0.98 + 18)) for v in range(256)]
    green = [min(255, round(v * 0.85 + 10)) for v in range(256)]
    blue = [min(255, round(v * 0.67 + 2)) for v in range(256)]
    return Image.merge("RGB", (grey.point(red), grey.point(green), grey.point(blue)))


def prepare(path, name, frame_mm, s, folder, number, warnings):
    """Load, orient, convert to sRGB, centre-crop to frame aspect, composite alpha, apply color mode, and save."""
    Image.MAX_IMAGE_PIXELS = MOST_PIXELS
    try:
        with open(path, "rb") as handle, Image.open(handle) as opened:
            several = _several_frames(opened)
            frames = getattr(opened, "n_frames", 1)
            opened.seek(0)
            opened.load()
            picture = opened.copy()
            picture.format = opened.format
            picture.info = dict(opened.info)
    except Image.DecompressionBombError:
        raise ValueError(f"{name} has more than {MOST_PIXELS // 1_000_000} million pixels. Make it smaller first") from None
    except (OSError, SyntaxError, ValueError, EOFError):
        raise ValueError(f"{name} cannot be read as a picture. Use a JPEG, PNG or WebP") from None
    if several:
        kind = "an animation" if picture.format in ("GIF", "PNG", "WEBP") else "a file with several pictures"
        raise ValueError(
            f"{name} is {kind} with {frames} frames, and a photo-booth strip prints still photos. "
            "Save the single frame you want as a PNG or JPEG first"
        )
    if frames > 1:
        warnings.append(
            f"{name} holds {frames} images; the extra ones are previews, so the strip uses the first, main photo"
        )
    profile = picture.info.get("icc_profile")
    picture = ImageOps.exif_transpose(picture)
    if picture.mode in ("I;16", "I;16B", "I;16L", "I"):
        picture = picture.point(lambda value: value / 256).convert("L")
    elif picture.mode == "I;16A" or (picture.mode == "LA" and picture.getextrema()[0][1] > 255):
        picture = picture.convert("LA")
    elif picture.mode == "F":
        picture = picture.convert("L")
    clear = picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info
    picture = _to_srgb(picture, clear, profile, name, warnings)
    if clear:
        picture = picture.convert("RGBA")
        if picture.getchannel("A").getextrema() == (255, 255):
            picture, clear = picture.convert("RGB"), False
    else:
        picture = picture.convert("RGB")

    # Smart centre-crop to fill the frame cleanly without stretching
    fw, fh = frame_mm
    aspect = fw / fh
    w, h = picture.size
    if w / h > aspect:
        cut = min(w, max(1, round(h * aspect)))
        left = (w - cut) // 2
        picture = picture.crop((left, 0, left + cut, h))
    else:
        cut = min(h, max(1, round(w / aspect)))
        top = (h - cut) // 2
        picture = picture.crop((0, top, w, top + cut))

    target = (max(1, round(fw / INCH * DPI)), max(1, round(fh / INCH * DPI)))
    dpi = min(picture.width / (fw / INCH), picture.height / (fh / INCH))
    if picture.width > target[0] or picture.height > target[1]:
        picture = picture.resize(target, Image.LANCZOS)
        dpi = DPI
    elif dpi < BLURRY:
        warnings.append(
            f"{name} prints at {max(dpi, 1):.0f} dpi and may look soft; a photo at least "
            f"{round(fw / INCH * BLURRY)} by {round(fh / INCH * BLURRY)} pixels after cropping prints sharp"
        )

    if clear:
        # Composite transparent and translucent pixels onto the strip colour so translucent art stays visible
        flat = Image.new("RGBA", picture.size, _rgb(s["strip_color"]) + (255,))
        picture = Image.alpha_composite(flat, picture).convert("RGB")

    picture = apply_color_mode(picture, s["color_mode"])
    file = f"photo{number:03d}.png"
    picture.save(os.path.join(folder, file), icc_profile=_print_profile())
    return file, round(dpi)


# ---------------------------------------------------------------- layout & captions

def _lines(text):
    text = text.replace("\\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    return [line.strip() for line in text.split("\n") if line.strip()]


def _wide(char):
    return unicodedata.east_asian_width(char) in ("W", "F")


def _longest(lines):
    found = {word for line in lines for word in line.split() if not any(_wide(c) for c in word)}
    return sorted(found, key=len, reverse=True)[:40]


def layout(s, has_caption):
    """Exact sheet, strip, frame, footer, and centre cut-guide geometry in millimetres."""
    n = s["frames"]
    b = s["border_mm"]
    g = s["gap_mm"]
    if s["orientation"] == "vertical":
        sheet = (SHEET_SHORT_MM, SHEET_LONG_MM)
        strip_size = (STRIP_SHORT_MM, STRIP_LONG_MM)
        footer_total = VERTICAL_FOOTER_CAPTION_MM if has_caption else max(b, VERTICAL_FOOTER_PLAIN_MM)
        fw = STRIP_SHORT_MM - 2 * b
        fh = (STRIP_LONG_MM - b - footer_total - (n - 1) * g) / n
        if fw <= 5 or fh <= 5:
            raise ValueError("border_mm and gap_mm leave too little room for the photos")
        strips = []
        for idx in range(2):
            ox = idx * STRIP_SHORT_MM
            frames = [
                {"x": round(ox + b, 4), "y": round(b + i * (fh + g), 4), "w": round(fw, 4), "h": round(fh, 4)}
                for i in range(n)
            ]
            footer_top = b + n * fh + (n - 1) * g
            footer = {
                "x": round(ox + b, 4),
                "y": round(footer_top + 1.0, 4),
                "w": round(fw, 4),
                "h": round(max(4.0, STRIP_LONG_MM - footer_top - max(1.5, b * 0.5) - 1.0), 4),
            }
            strips.append({"origin": [round(ox, 4), 0.0], "frames": frames, "footer": footer})
        mid_x = round(STRIP_SHORT_MM, 4)
        tick = 4.0
        guide = {
            "dash": [mid_x, tick, mid_x, round(SHEET_LONG_MM - tick, 4)],
            "ticks": [
                [mid_x, 0.0, mid_x, tick],
                [mid_x, round(SHEET_LONG_MM - tick, 4), mid_x, round(SHEET_LONG_MM, 4)],
            ],
        }
    else:
        sheet = (SHEET_LONG_MM, SHEET_SHORT_MM)
        strip_size = (STRIP_LONG_MM, STRIP_SHORT_MM)
        footer_total = max(b, HORIZONTAL_FOOTER_CAPTION_MM) if has_caption else b
        fw = (STRIP_LONG_MM - 2 * b - (n - 1) * g) / n
        fh = STRIP_SHORT_MM - b - footer_total
        if fw <= 5 or fh <= 5:
            raise ValueError("border_mm and gap_mm leave too little room for the photos")
        strips = []
        for idx in range(2):
            oy = idx * STRIP_SHORT_MM
            frames = [
                {"x": round(b + i * (fw + g), 4), "y": round(oy + b, 4), "w": round(fw, 4), "h": round(fh, 4)}
                for i in range(n)
            ]
            footer_top = oy + b + fh
            footer = {
                "x": round(b, 4),
                "y": round(footer_top + 0.8, 4),
                "w": round(STRIP_LONG_MM - 2 * b, 4),
                "h": round(max(4.0, oy + STRIP_SHORT_MM - footer_top - 1.6), 4),
            }
            strips.append({"origin": [0.0, round(oy, 4)], "frames": frames, "footer": footer})
        mid_y = round(STRIP_SHORT_MM, 4)
        tick = 4.0
        guide = {
            "dash": [tick, mid_y, round(SHEET_LONG_MM - tick, 4), mid_y],
            "ticks": [
                [0.0, mid_y, tick, mid_y],
                [round(SHEET_LONG_MM - tick, 4), mid_y, round(SHEET_LONG_MM, 4), mid_y],
            ],
        }
    return {
        "sheet": [round(v, 4) for v in sheet],
        "strip": [round(v, 4) for v in strip_size],
        "frame": [round(fw, 4), round(fh, 4)],
        "strips": strips,
        "guide": guide,
    }


# ---------------------------------------------------------------- writing

def write(source, s, out_dir, font=None, undated="", language=lambda _text: ""):
    s = settings(s)
    warnings = []
    lines = _lines(s["caption"])
    has_caption = bool(lines)
    lay = layout(s, has_caption)
    folder = tempfile.mkdtemp(dir=out_dir)
    try:
        photos = photos_in(source, folder, s["frames"])
        font_paths, fonts = labels._fonts(font, folder)
        files, sharpness = [], {}
        for number, (name, path) in enumerate(photos):
            file, dpi = prepare(path, name, lay["frame"], s, folder, number, warnings)
            files.append(file)
            sharpness[name] = dpi

        caption_obj = None
        if has_caption:
            code, shown = labels._right_to_left(lines, language)
            largest = 13.0 if s["orientation"] == "vertical" else 10.0
            caption_obj = {
                "lines": shown,
                "lang": code,
                "longest": _longest(shown),
                "ink": ink_for(s["strip_color"]),
                "largest": largest,
                "smallest": 5.5,
            }
            letters = labels._letters(shown)
            missing = labels._missing(letters, fonts, font_paths, folder) if letters else []
            if missing:
                preview_chars = " ".join(missing[:20]) + (f" and {len(missing) - 20} more" if len(missing) > 20 else "")
                warnings.append(
                    f"no font on this computer has these letters of the caption, so they may print as empty boxes: "
                    f"{preview_chars}. To print every letter, give a font that has them with --font"
                )

        tick_color, dash_color = guide_colours(s["strip_color"])
        guide = {**lay["guide"], "tick_color": tick_color, "dash_color": dash_color}
        strips = [
            {
                "frames": [{**slot, "photo": files[i]} for i, slot in enumerate(st["frames"])],
                "footer": st["footer"],
            }
            for st in lay["strips"]
        ]
        data = {
            "sheet": lay["sheet"],
            "strip_color": s["strip_color"],
            "fonts": fonts,
            "strips": strips,
            "caption": caption_obj,
            "cut_marks": s["cut_marks"],
            "guide": guide,
        }
        with open(os.path.join(folder, "strip.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        source_typ = os.path.join(folder, "strip.typ")
        with open(source_typ, "w", encoding="utf-8") as f:
            f.write(undated + SOURCE)
        try:
            pdf = typst.compile(source_typ, font_paths=font_paths, root=folder)
            png_bytes = typst.compile(source_typ, font_paths=font_paths, root=folder, format="png", ppi=DPI)
        except typst.TypstError as exc:
            if "does-not-fit" in str(exc):
                raise ValueError(
                    "the caption does not fit in the strip footer, even at 5.5 points. Shorten it"
                ) from None
            raise
        if isinstance(png_bytes, list):
            png_bytes = png_bytes[0]
        sheet_img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        expected_px = (round(lay["sheet"][0] / INCH * DPI), round(lay["sheet"][1] / INCH * DPI))
        if sheet_img.size != expected_px:
            sheet_img = sheet_img.resize(expected_px, Image.LANCZOS)
    finally:
        shutil.rmtree(folder, ignore_errors=True)

    pdf_path = os.path.join(out_dir, "photo-booth-strip.pdf")
    png_path = os.path.join(out_dir, "photo-booth-strip.png")
    with open(pdf_path, "wb") as f:
        f.write(pdf)
    sheet_img.save(png_path, dpi=(DPI, DPI), icc_profile=_print_profile())
    return {
        "document": {
            "path": pdf_path,
            "format": "pdf",
            "props": {
                "format": "pdf",
                "pages": 1,
                "dpi": DPI,
                "sheet_mm": [round(v, 2) for v in lay["sheet"]],
                "strip_mm": [round(v, 2) for v in lay["strip"]],
                "frame_mm": [round(v, 2) for v in lay["frame"]],
                "strips_per_sheet": 2,
                "frames": s["frames"],
                "orientation": s["orientation"],
                "border_mm": s["border_mm"],
                "gap_mm": s["gap_mm"],
                "strip_color": s["strip_color"],
                "color_mode": s["color_mode"],
                "cut_marks": s["cut_marks"],
                "photo_dpi": sharpness,
                "warnings": warnings,
                "bytes": len(pdf),
            },
        },
        "sheet": {
            "path": png_path,
            "format": "png",
            "props": {
                "format": "png",
                "width": sheet_img.width,
                "height": sheet_img.height,
                "dpi": DPI,
                "color_space": "sRGB",
            },
        },
    }
