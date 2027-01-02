"""Turn photos into instant-film prints (classic Polaroid, Instax mini or Instax wide) on sheets to print and cut.

Every print has the real size of the film, with its white frame and thicker bottom edge, and is placed at that size on
A4 or Letter. Frame colour runs past each cut line (bleed), and cut marks in the margin of the sheet show where to cut.
"""
import csv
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
from PIL import Image, ImageCms, ImageEnhance, ImageOps

import labels

INCH = 25.4
PAPERS = {"a4": (210.0, 297.0), "letter": (8.5 * INCH, 11 * INCH)}
# Outer size and picture window in millimetres, from the film makers' published sizes (see docs/guides/instant-prints.md).
# The side borders are equal, and the top border is as wide as a side border, so the rest is the thick bottom edge.
FILMS = {
    "classic": {"print": (88.0, 107.0), "picture": (79.0, 79.0)},   # Polaroid 600, i-Type and SX-70
    "mini": {"print": (54.0, 86.0), "picture": (46.0, 62.0)},        # Fujifilm instax mini
    "wide": {"print": (108.0, 86.0), "picture": (99.0, 62.0)},       # Fujifilm instax WIDE
}
for _film in FILMS.values():
    (_pw, _ph), (_iw, _ih) = _film["print"], _film["picture"]
    _film["side"] = (_pw - _iw) / 2
    _film["top"] = _film["side"]
    _film["bottom"] = _ph - _ih - _film["top"]
FRAME_COLOURS = {"white": "#ffffff", "cream": "#f4ecd8", "black": "#1d1d1d", "kraft": "#c8a77a",
                 "pink": "#f6c6d3", "blue": "#c5d9f1", "mint": "#c8ead8", "yellow": "#f8e7a1"}
TONES = ("none", "instant", "warm", "mono")
DPI = 300               # photos are kept at up to this sharpness on paper
BLURRY = 150            # a photo below this many dots an inch may look soft when printed
PREVIEW_PPI = 110
MOST_PIXELS = 100_000_000
MOST_BYTES = 400_000_000
MOST_PHOTOS = 500
SAFE = 4.0              # millimetres from the edge of the sheet that many printers cannot print
MARK = 3.0              # length of a cut mark
MARK_GAP = 1.0          # space between the bleed and a cut mark
GAP = 4.0               # space between the bleed of one print and the bleed of the next
BLEED = 2.0
PICTURES = re.compile(r"\.(jpe?g|png|webp|gif|tiff?|bmp|mpo)$", re.I)

# Captions arrive as data, never as markup, so "#1 @mum" is printed as it is.
SOURCE = r"""
#let data = json("prints.json")
#set text(font: data.fonts, fallback: true, top-edge: "ascender", bottom-edge: "descender")
#set par(leading: 0.35em)
// The largest size up to the one asked for at which the caption fits its space, lines and longest word alike.
#let caption(c, width, height) = context {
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
    if not fits(c.smallest) { panic("does-not-fit " + str(c.number)) }
    let (low, high) = (c.smallest, c.largest)
    while high - low > 0.05 {
      let middle = (low + high) / 2
      if fits(middle) { low = middle } else { high = middle }
    }
    size = low
  }
  block(width: width, height: height, align(center + horizon, text(size: size * 1pt, body)))
}
#for (n, sheet) in data.sheets.enumerate() {
  if n > 0 { pagebreak() }
  set page(width: data.page.at(0) * 1mm, height: data.page.at(1) * 1mm, margin: 0mm)
  for p in sheet.prints {
    place(top + left, dx: (p.x - data.bleed) * 1mm, dy: (p.y - data.bleed) * 1mm,
      rect(width: (data.print.at(0) + 2 * data.bleed) * 1mm, height: (data.print.at(1) + 2 * data.bleed) * 1mm,
           fill: rgb(data.frame), stroke: none))
  }
  for p in sheet.prints {
    place(top + left, dx: (p.x + data.side) * 1mm, dy: (p.y + data.top) * 1mm,
      box(width: data.picture.at(0) * 1mm, height: data.picture.at(1) * 1mm, clip: true,
          image(p.photo, width: 100%, height: 100%, fit: "cover")))
    if p.caption != none {
      place(top + left, dx: (p.x + data.side) * 1mm, dy: (p.y + data.top + data.picture.at(1)) * 1mm,
            caption(p.caption, data.picture.at(0) * 1mm, data.bottom * 1mm))
    }
  }
  for m in sheet.marks {
    place(top + left, line(start: (m.at(0) * 1mm, m.at(1) * 1mm), end: (m.at(2) * 1mm, m.at(3) * 1mm),
          stroke: 0.25pt + luma(60)))
  }
}
"""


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


def _colour(value, key):
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a colour such as #ffffff, not {value!r}")
    named = FRAME_COLOURS.get(value.strip().lower())
    if named:
        return named
    if re.fullmatch(r"#[0-9a-fA-F]{6}", value.strip()):
        return value.strip().lower()
    raise ValueError(f"{key} must be one of {', '.join(FRAME_COLOURS)}, or a colour such as #f6c6d3, not {value!r}")


def settings(s):
    """The settings with their defaults, checked, so a call with no settings and one with every default agree."""
    found = {
        "film": _choice(s, "film", "classic", list(FILMS)),
        "paper": _choice(s, "paper", "a4", list(PAPERS)),
        "orientation": _choice(s, "orientation", "auto", ["auto", "portrait", "landscape"]),
        "frame_color": _colour(s.get("frame_color", "white"), "frame_color"),
        "tone": _choice(s, "tone", "none", list(TONES)),
        "caption_text": s.get("caption_text", ""),
        "bleed_mm": _number(s, "bleed_mm", BLEED, 0, 5),
        "cut_marks": s.get("cut_marks", True),
    }
    if not isinstance(found["caption_text"], str):
        raise ValueError(f"caption_text must be text, one caption for each photo separated by |, not {found['captions']!r}")
    if not isinstance(found["cut_marks"], bool):
        raise ValueError("cut_marks must be true or false")
    return found


def _rgb(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def _luma(rgb):
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def ink_for(frame):
    """Dark ink on a light frame, light ink on a dark one."""
    return "#2b2b2b" if _luma(_rgb(frame)) >= 110 else "#f2f2f2"


# ---------------------------------------------------------------- photos

def _natural(name):
    return [(1, int(part), "") if part.isdigit() else (0, 0, part.lower()) for part in re.split(r"(\d+)", name) if part]


def photos_in(path, folder):
    """The photos of the input: a ZIP in the order of its names (2 before 10), or one picture given directly to the adapter."""
    found = []
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            entries = [e for e in archive.infolist() if not e.is_dir() and PICTURES.search(e.filename)
                       and "__MACOSX" not in e.filename and not os.path.basename(e.filename).startswith(".")]
            if sum(e.file_size for e in entries) > MOST_BYTES:
                raise ValueError("the photos are larger than 400 MB in total. Make them smaller first")
            entries.sort(key=lambda e: _natural(e.filename))
            for number, entry in enumerate(entries):
                name = f"in{number:03d}" + os.path.splitext(entry.filename)[1].lower()
                with open(os.path.join(folder, name), "wb") as f:
                    f.write(archive.read(entry))
                found.append((entry.filename, os.path.join(folder, name)))
        if not found:
            raise ValueError("the ZIP holds no photos. Put JPEG, PNG or WebP pictures in it")
    else:
        try:
            with Image.open(path) as probe:
                probe.load()
        except Exception:
            raise ValueError("the input is neither a ZIP of photos nor a picture. Give a ZIP of photos, "
                             "or one JPEG, PNG or WebP") from None
        found.append((os.path.basename(path), path))
    if len(found) > MOST_PHOTOS:
        raise ValueError(f"there are {len(found)} photos, and at most {MOST_PHOTOS} fit in one run. Split them up")
    return found


def _several_frames(image):
    """Whether using only the first picture would lose a frame, a page or a view.

    Phones and cameras add previews, depth maps and gain maps to a photo. Pillow calls such a JPEG an MPO, but so it
    does the two views of a stereo photo. An extra picture is only a companion of the photo if the file calls it a
    preview, or says nothing about it and it is smaller than the photo on both sides. When in doubt, it is a view.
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
                continue                    # listed, but cut off: there is nothing to lose
            smaller = image.width < width and image.height < height
            kind = kinds[n] if n < len(kinds) else "Unknown"
            if not (kind.startswith("Large Thumbnail") or kind == "Undefined" and smaller):
                return True
        return False
    finally:
        image.seek(0)


def _print_profile():
    """The sRGB profile every print uses. Its date is fixed, so the same photos always make the same PDF."""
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
        warnings.append(f"{name} has a colour profile that cannot be read or does not match the photo; its colours "
                        "are printed as if they were sRGB. Convert the photo to sRGB first to keep its colours")
        return plain
    if clear:
        converted.putalpha(plain.getchannel("A"))
    return converted


def tone(picture, kind):
    """A subtle instant-film look on an RGB picture. instant lifts the blacks and softens contrast, warm adds a
    warm cast, and mono turns the picture grey by luma."""
    if kind == "none":
        return picture
    if kind == "mono":
        grey = picture.convert("L", (0.2126, 0.7152, 0.0722, 0))
        picture = Image.merge("RGB", (grey, grey, grey))
        kind = "instant"
    picture = ImageEnhance.Contrast(picture).enhance(0.92)
    picture = ImageEnhance.Color(picture).enhance(0.9)
    lifted = [round(14 + value * (255 - 14) / 255) for value in range(256)]
    picture = picture.point(lifted * 3)
    if kind == "warm":
        red = [min(255, round(value * 1.04 + 3)) for value in range(256)]
        blue = [round(value * 0.94) for value in range(256)]
        r, g, b = picture.split()
        picture = Image.merge("RGB", (r.point(red), g, b.point(blue)))
    return picture


def prepare(path, name, film, s, folder, number, warnings):
    """One photo turned upright, in sRGB, cropped to the middle of the film window, toned, and flattened onto the
    frame colour where it is transparent. Saved with an sRGB profile where typst reads it."""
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
        raise ValueError(f"{name} is {kind} with {frames} frames, and a print shows one picture. "
                         "Save the frame you want as a PNG or JPEG first")
    if frames > 1:
        warnings.append(f"{name} holds {frames} images; the extra ones are previews, so the print uses the first, "
                        "main photo")
    profile = picture.info.get("icc_profile")
    picture = ImageOps.exif_transpose(picture)
    if picture.mode in ("I;16", "I;16B", "I;16L", "I"):
        # 16-bit greys are 0 to 65535; Pillow would cut them off at 255 instead of scaling them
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
    # crop to the shape of the window, keeping the middle
    width, height = film["picture"]
    aspect = width / height
    w, h = picture.size
    if w / h > aspect:
        cut = min(w, max(1, round(h * aspect)))
        left = (w - cut) // 2
        picture = picture.crop((left, 0, left + cut, h))
    else:
        cut = min(h, max(1, round(w / aspect)))
        top = (h - cut) // 2
        picture = picture.crop((0, top, w, top + cut))
    target = (max(1, round(width / INCH * DPI)), max(1, round(height / INCH * DPI)))
    dpi = picture.width / (width / INCH)
    if picture.width > target[0]:
        picture = picture.resize(target, Image.LANCZOS)
        dpi = DPI
    elif dpi < BLURRY:
        warnings.append(f"{name} prints at {max(dpi, 1):.0f} dpi and may look soft; a photo at least "
                        f"{round(width / INCH * BLURRY)} pixels wide after cropping prints sharp")
    if clear:
        # see-through parts show the frame, and half see-through parts blend with it
        flat = Image.new("RGBA", picture.size, _rgb(s["frame_color"]) + (255,))
        picture = Image.alpha_composite(flat, picture).convert("RGB")
    picture = tone(picture, s["tone"])
    file = f"photo{number:03d}.png"
    picture.save(os.path.join(folder, file), icc_profile=_print_profile())
    return file, round(dpi)


# ---------------------------------------------------------------- captions

def split_captions(text):
    """Captions from the setting: one for each photo, separated by | or by line breaks."""
    text = text.replace("\\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return None
    parts = text.split("|") if "|" in text else text.split("\n")
    return [part.strip() for part in parts]


def read_captions(path):
    """Captions from a file: a CSV with a caption column (and a photo column to match by name), or one per line."""
    with open(path, "rb") as f:
        data = f.read()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16")
    else:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = data.decode("cp1252", "replace")
    rows = list(csv.reader(io.StringIO(text)))
    head = [cell.strip().lower() for cell in rows[0]] if rows else []
    if "caption" in head:
        column = head.index("caption")
        photo = next((head.index(k) for k in ("photo", "file", "filename", "name") if k in head), None)
        listed = [row for row in rows[1:] if any(cell.strip() for cell in row)]
        captions = [row[column].strip() if column < len(row) else "" for row in listed]
        names = [os.path.basename(row[photo].strip()) if photo is not None and photo < len(row) else None
                 for row in listed]
        return captions, (names if photo is not None else None)
    return [line.strip() for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")], None


def match_captions(captions, names, photos):
    """One caption for each photo, in the order of the photos."""
    files = [os.path.basename(name) for name, _ in photos]
    if names is not None:
        by_name = {}
        for name, caption in zip(names, captions):
            if name not in files:
                raise ValueError(f"the captions name {name!r}, which is not a photo in the input")
            by_name[name] = caption
        return [by_name.get(name, "") for name in files]
    while captions and not captions[-1]:
        captions = captions[:-1]
    if len(captions) > len(photos):
        raise ValueError(f"there are {len(captions)} captions for {len(photos)} photos. Give one caption for each "
                         "photo, in the order of the photos, or a CSV with a photo column")
    return captions + [""] * (len(photos) - len(captions))


def _lines(text):
    return [line.strip() for line in text.replace("\\n", "\n").split("\n") if line.strip()]


def _longest(lines):
    found = {word for line in lines for word in line.split()
             if not any(unicodedata_wide(char) for char in word)}
    return sorted(found, key=len, reverse=True)[:40]


def unicodedata_wide(char):
    return unicodedata.east_asian_width(char) in ("W", "F")


# ---------------------------------------------------------------- layout

def layout(film, paper, orientation, bleed):
    """The sheet, how many prints fit across and down, and where each print goes, in millimetres."""
    pw, ph = film["print"]
    # The space outside the bleed for the cut marks. Each step below already counts the bleed on both sides of every
    # print, so the bleed around the outside of the grid is not counted a second time here.
    margin = SAFE + MARK_GAP + MARK
    best = None
    for turned in (False, True):
        if orientation == "portrait" and turned or orientation == "landscape" and not turned:
            continue
        width, height = PAPERS[paper]
        if turned:
            width, height = height, width
        across = int((width - 2 * margin + GAP) // (pw + 2 * bleed + GAP))
        down = int((height - 2 * margin + GAP) // (ph + 2 * bleed + GAP))
        if across < 1 or down < 1:
            continue
        if best is None or across * down > best["per_page"]:
            best = {"page": (width, height), "across": across, "down": down, "per_page": across * down,
                    "turned": turned}
    if best is None:
        raise ValueError("the print does not fit on the paper")
    width, height = best["page"]
    step_x, step_y = pw + 2 * bleed + GAP, ph + 2 * bleed + GAP
    grid_w = best["across"] * step_x - GAP
    grid_h = best["down"] * step_y - GAP
    left = (width - grid_w) / 2 + bleed
    top = (height - grid_h) / 2 + bleed
    best["places"] = [(left + c * step_x, top + r * step_y) for r in range(best["down"]) for c in range(best["across"])]
    best["margin"] = margin
    return best


def cut_marks(places, film, page, bleed):
    """Short lines in the margin of the sheet, in line with every cut edge."""
    pw, ph = film["print"]
    width, height = page
    xs = sorted({round(x, 4) for x, _ in places} | {round(x + pw, 4) for x, _ in places})
    ys = sorted({round(y, 4) for _, y in places} | {round(y + ph, 4) for _, y in places})
    grid_top = min(y for _, y in places)
    grid_bottom = max(y + ph for _, y in places)
    grid_left = min(x for x, _ in places)
    grid_right = max(x + pw for x, _ in places)
    marks = []
    for x in xs:
        marks.append((x, grid_top - bleed - MARK_GAP - MARK, x, grid_top - bleed - MARK_GAP))
        marks.append((x, grid_bottom + bleed + MARK_GAP, x, grid_bottom + bleed + MARK_GAP + MARK))
    for y in ys:
        marks.append((grid_left - bleed - MARK_GAP - MARK, y, grid_left - bleed - MARK_GAP, y))
        marks.append((grid_right + bleed + MARK_GAP, y, grid_right + bleed + MARK_GAP + MARK, y))
    return [tuple(round(v, 3) for v in m) for m in marks
            if all(SAFE - 0.01 <= v <= (width if i % 2 == 0 else height) - SAFE + 0.01 for i, v in enumerate(m))]


# ---------------------------------------------------------------- writing

def write(source, s, out_dir, captions_path=None, font=None, undated="", language=lambda _text: ""):
    s = settings(s)
    film = FILMS[s["film"]]
    warnings = []
    folder = tempfile.mkdtemp(dir=out_dir)
    try:
        photos = photos_in(source, folder)
        given, names = None, None
        if captions_path:
            given, names = read_captions(captions_path)
            if s["caption_text"].strip():
                raise ValueError("captions are given both as a setting and as a file. Give one of them")
        elif s["caption_text"]:
            given = split_captions(s["caption_text"])
        captions = match_captions(list(given), names, photos) if given is not None else [""] * len(photos)
        font_paths, fonts = labels._fonts(font, folder)
        fonts = ["Caveat", "Patrick Hand", *fonts]
        lay = layout(film, s["paper"], s["orientation"], s["bleed_mm"])
        prints, sharpness = [], {}
        ink = ink_for(s["frame_color"])
        bottom = film["bottom"]
        for number, ((name, path), caption) in enumerate(zip(photos, captions)):
            file, dpi = prepare(path, name, film, s, folder, number, warnings)
            sharpness[name] = dpi
            item = {"photo": file, "caption": None}
            lines = _lines(caption)
            if lines:
                code, shown = labels._right_to_left(lines, language)
                item["caption"] = {"lines": shown, "lang": code, "longest": _longest(shown), "number": number + 1,
                                   "ink": ink, "largest": round(min(22, bottom * 72 / INCH * 0.42), 2),
                                   "smallest": 6}
            prints.append(item)
        letters = labels._letters(line for p in prints if p["caption"] for line in p["caption"]["lines"])
        missing = labels._missing(letters, fonts, font_paths, folder) if letters else []
        if missing:
            shown = " ".join(missing[:20]) + (f" and {len(missing) - 20} more" if len(missing) > 20 else "")
            warnings.append(f"no font on this computer has these letters of the captions, so they may print as empty boxes: "
                            f"{shown}. To print every letter, give a font that has them with --font")
        per_page = lay["per_page"]
        sheets = []
        for start in range(0, len(prints), per_page):
            chunk = prints[start:start + per_page]
            places = lay["places"][:len(chunk)]
            sheets.append({"prints": [{**item, "x": round(x, 3), "y": round(y, 3)}
                                      for item, (x, y) in zip(chunk, places)],
                           "marks": cut_marks(places, film, lay["page"], s["bleed_mm"]) if s["cut_marks"] else []})
        data = {"page": lay["page"], "print": film["print"], "picture": film["picture"], "side": film["side"],
                "top": film["top"], "bottom": bottom, "bleed": s["bleed_mm"], "frame": s["frame_color"],
                "fonts": fonts, "sheets": sheets}
        with open(os.path.join(folder, "prints.json"), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
        source_typ = os.path.join(folder, "prints.typ")
        with open(source_typ, "w", encoding="utf-8") as f:
            f.write(undated + SOURCE)
        try:
            pdf = typst.compile(source_typ, font_paths=font_paths, root=folder)
            pngs = typst.compile(source_typ, font_paths=font_paths, root=folder, format="png", ppi=PREVIEW_PPI)
        except typst.TypstError as exc:
            failed = re.search(r"does-not-fit (\d+)", str(exc))
            if not failed:
                raise
            name = photos[int(failed[1]) - 1][0]
            raise ValueError(f"the caption of {name} does not fit on the bottom edge of its print, even at 6 points. "
                             "Shorten it") from None
        if isinstance(pngs, (bytes, bytearray)):
            pngs = [pngs]
        pages = [Image.open(io.BytesIO(p)).convert("RGB") for p in pngs]
        gap = 12
        preview = Image.new("RGB", (max(p.width for p in pages), sum(p.height for p in pages) + gap * (len(pages) - 1)),
                            (190, 190, 190))
        y = 0
        for page in pages:
            preview.paste(page, (0, y))
            y += page.height + gap
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    pdf_path = os.path.join(out_dir, "instant-prints.pdf")
    preview_path = os.path.join(out_dir, "instant-prints-preview.png")
    with open(pdf_path, "wb") as f:
        f.write(pdf)
    preview.save(preview_path, icc_profile=_print_profile())
    return {
        "document": {"path": pdf_path, "format": "pdf", "props": {
            "format": "pdf", "pages": len(sheets), "paper": s["paper"],
            "sheet_mm": [round(v, 2) for v in lay["page"]], "orientation": "landscape" if lay["turned"] else "portrait",
            "film": s["film"], "print_mm": list(film["print"]), "picture_mm": list(film["picture"]),
            "prints_per_page": per_page, "grid": [lay["across"], lay["down"]], "photos": len(photos),
            "bleed_mm": s["bleed_mm"], "frame_color": s["frame_color"], "tone": s["tone"],
            "photo_dpi": sharpness, "warnings": warnings, "bytes": len(pdf)}}
        ,
        "preview": {"path": preview_path, "format": "png", "props": {
            "width": preview.width, "height": preview.height, "pages": len(sheets)}},
    }
