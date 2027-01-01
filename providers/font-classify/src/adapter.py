"""Names the font in a picture with font-classify, a small model that knows the fonts of Google Fonts, on the CPU.

The model wants about one word, as large as it fits. So the words are cut out of the picture, and what the model says
about each one is put together.
"""
import io
import json
import os
import sys
from urllib.parse import quote_plus

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageCms, ImageOps

SIDE = 320              # the model sees a square of this size
LARGEST = 1600          # larger pictures are made smaller before the words are looked for
MANY = 600              # letters that are looked at; halftones and noise have far more specks
PIECES = 6              # more words than this change little
LONG = 6                # a piece is at most this many times as long as it is high
BUSY = 0.12             # above this much unrest between the letters, the picture is a photo and not a plain background
PATTERNS = {"Zilla Slab Highlight", "Raleway Dots", "Tilt Prism", "Rubik Puddles", "Rubik Maze"}      # what photos without lettering look like
_LOADED = {}


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _model():
    if not _LOADED:
        folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4
        _LOADED["model"] = ort.InferenceSession(os.path.join(folder, "fonts.onnx"), options, providers=["CPUExecutionProvider"])
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts.json"), encoding="utf-8") as handle:
            known = json.load(handle)
        _LOADED["families"], _LOADED["classes"], _LOADED["without_page"] = known["families"], np.array(known["classes"]), known["without_page"]
    return _LOADED


def _to_8bit(picture):
    """Pillow's own convert() turns deep greys white."""
    if picture.mode != "F" and not picture.mode.startswith("I"):
        return picture
    values = np.nan_to_num(np.asarray(picture).astype(np.float64), posinf=0, neginf=0)
    # A file of 16 bits has their whole range, however dark it is. One of 32 bits, or with fractions, does not say
    # where white is: there it is the value that all but a few stray pixels stay under.
    top = np.percentile(values, 99.9)
    likely = {"F": (1, 255, 65535), "I": (255, 65535)}.get(picture.mode, (65535,))
    most = next((white for white in likely if top <= white * 1.01), top)
    return Image.fromarray(np.rint(np.clip(values / most, 0, 1) * 255).astype(np.uint8))


def _low_halves(opened, path):
    """The lower 8 of the 16 bits of each colour, which Pillow leaves out, where one colour means see-through. Or None."""
    if "transparency" not in opened.info or [tile[3] for tile in opened.tile] not in (["RGB;16B"], [("RGB;16B",)]):
        return None
    with Image.open(path) as again:
        again.tile = [(*tile[:3], "RGB;16L") for tile in again.tile]        # read each pair of bytes the other way round
        again.load()
        return ImageOps.exif_transpose(again)


def open_picture(path):
    """The picture upright, in sRGB, and with paper behind it where it is transparent: white, or black when the writing is light."""
    try:
        with open(path, "rb") as handle, Image.open(handle) as opened:     # by its path, a raw TIFF would not be turned
            if getattr(opened, "n_frames", 1) > 1:          # the first picture that moves, not a poster in front of it
                opened.seek(1 if getattr(opened, "default_image", False) else 0)
            low = _low_halves(opened, path)
            opened.load()
            picture = ImageOps.exif_transpose(opened)
    except Image.DecompressionBombError:
        raise Unsuitable("the picture has too many pixels", "make it smaller first, or cut out the lettering") from None
    except (OSError, SyntaxError, ValueError):
        raise Unsuitable("the file cannot be read as a picture", "check that it opens in a picture viewer") from None
    if picture.mode.startswith("I") and "transparency" in picture.info:
        # Compare before RGBA conversion clips different deep greys to the same value.
        opaque = np.asarray(picture) != picture.info["transparency"]
        cover = Image.fromarray(opaque.astype(np.uint8) * 255)
    elif low is not None:
        key = np.array(picture.info["transparency"])
        opaque = ((np.asarray(picture) != key >> 8) | (np.asarray(low) != key & 255)).any(axis=2)
        cover = Image.fromarray(opaque.astype(np.uint8) * 255)
    else:
        cover = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
    profile = picture.info.get("icc_profile")
    picture = _to_8bit(picture)
    if profile:
        try:
            plain = picture if picture.mode in ("RGB", "CMYK", "L") else picture.convert("RGB")
            picture = ImageCms.profileToProfile(plain, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                                ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass                            # a damaged profile, or one for another kind of picture
    picture = picture.convert("RGB")
    if cover is not None:
        if cover.getextrema()[1] == 0:
            raise Unsuitable("the picture is fully transparent", "use a picture with something in it")
        box = cover.point(lambda value: 255 * (value > 127)).getbbox() or (0, 0, *cover.size)
        solid = np.asarray(cover.crop(box)) > 127
        inside = np.asarray(picture.crop(box))[solid]
        rim = np.concatenate([solid[0], solid[-1], solid[:, 0], solid[:, -1]])
        if rim.mean() > 0.8 and np.ptp(inside, axis=0).max() > 30:      # a card or a window with its own paper
            picture, cover = picture.crop(box), cover.crop(box)         # without its shadow
            behind = tuple(int(shade) for shade in np.median(inside, axis=0))
        else:
            behind = "black" if np.average(np.asarray(picture.convert("L")), weights=np.asarray(cover)) > 127 else "white"
        picture = Image.composite(picture, Image.new("RGB", picture.size, behind), cover)
    return picture


def _ground(light):
    """The shade behind the letters at every point: the middle one of its surroundings."""
    height, width = light.shape
    scale = min(1, 160 / max(height, width))
    small = cv2.resize(light, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur(small.astype(np.uint8), 61 if min(light.shape) >= 61 else 21)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), (width, height)).astype(np.float32)


def _lines(boxes, usual):
    """Letters beside each other, as lines: [left, top, right, bottom, number of letters]"""
    lines = []
    for x, y, width, height in sorted((tuple(int(value) for value in box) for box in boxes), key=lambda box: -box[3]):
        new = [x, y, x + width, y + height, 1]
        beside = [line for line in lines if _beside(line, new)]
        if not beside and height < 0.35 * usual:
            continue
        while beside:                           # a letter can be the link between two parts of a line
            for line in beside:
                new = [min(new[0], line[0]), min(new[1], line[1]), max(new[2], line[2]), max(new[3], line[3]), new[4] + line[4]]
                lines.remove(line)
            beside = [line for line in lines if _beside(line, new)]
        lines.append(new)
    return lines


def _beside(one, other):
    """Whether two boxes are at about the same height, and close"""
    tall, low = max(one[3] - one[1], other[3] - other[1]), min(one[3] - one[1], other[3] - other[1])
    together = min(one[3], other[3]) - max(one[1], other[1])
    return together > 0.5 * low and max(one[0], other[0]) - min(one[2], other[2]) < 1.5 * tall


def _letters(shades, light):
    """The best reading of what is a letter: (how far each point is from the paper, where letters are, lines). Or None."""
    best, most = None, 0
    ground = _ground(light)
    paper = np.median(shades.reshape(-1, 3), axis=0)
    ways = [side for behind in (np.float32(np.median(light)), ground) for side in (behind - light, light - behind)]     # dark letters, light ones
    ways.append(np.sqrt(((shades - paper) ** 2).sum(axis=2)))                   # and ones that only differ in colour
    ways = [np.clip(away, 0, 255) for away in ways]
    strengths = [_strongest(away) for away in ways]
    for away, strength in zip(ways, strengths):
        if strength < 20:
            continue
        level = max(12, cv2.threshold(away[away > 6].astype(np.uint8), 0, 255, cv2.THRESH_OTSU)[0])
        count, parts, sizes, _ = cv2.connectedComponentsWithStats((away > level).astype(np.uint8), connectivity=8)
        wide, high, ink = sizes[:, 2], sizes[:, 3], sizes[:, 4]
        good = (high >= 6) & (ink >= 12) & (high < 0.95 * light.shape[0]) & (wide < 0.97 * light.shape[1]) & (ink < 0.45 * light.size)
        good[0] = False
        chosen = np.flatnonzero(good)
        chosen = chosen[np.argsort(-ink[chosen], kind="stable")][:MANY]
        if not len(chosen):
            continue
        corners = np.column_stack([sizes[chosen, :2], sizes[chosen, :2] + sizes[chosen, 2:4]])
        across = [(corners[:, :2] > box[:2]).all(axis=1) & (corners[:, 2:] < box[2:]).all(axis=1) for box in corners]
        frames = np.array([inside.sum() > max(1, 0.6 * (len(chosen) - 1)) for inside in across])      # a line around the words
        chosen = chosen[~frames]
        order = chosen[np.argsort(high[chosen], kind="stable")]
        total = np.cumsum(ink[order])
        usual = high[order[int(np.searchsorted(total, total[-1] / 2))]]
        lines = _lines(sizes[chosen, :4], usual)
        score = sum(line[4] * (1 if line[4] > 2 else 0.3) for line in lines if line[3] - line[1] > 0.4 * usual) / (1 + 0.02 * (count - 1))
        score *= min(1, 3 * strength / max(strengths))     # where letters are as light as the paper, only their rims differ in light
        if score > 1.05 * most:
            keep = np.zeros(count, bool)
            keep[chosen] = True
            best, most = (away, keep[parts], lines), score
    return best


def _strongest(away):
    """How far the letters are from the paper, even where they are a small part of a large page"""
    few = max(1, min(away.size // 200, 60))
    return float(np.partition(away, -few, axis=None)[-few])


def _cut(line, letters, longest=LONG):
    """(left, right) of pieces that are not too long for their height, cut where the gaps are widest"""
    left, top, right, bottom = line[:4]
    used = letters[top:bottom, left:right].any(axis=0)
    tall = bottom - top
    waiting, pieces = [(0, len(used))], []
    while waiting:
        start, end = waiting.pop()
        inked = np.flatnonzero(used[start:end])
        if not len(inked):
            continue
        start, end = start + inked[0], start + inked[-1] + 1
        if end - start <= longest * tall:
            pieces.append((left + start, left + end))
            continue
        empty = np.flatnonzero(~used[start:end])
        gaps = [gap for gap in np.split(empty, np.flatnonzero(np.diff(empty) > 1) + 1)
                if len(gap) and min(gap[0], end - start - gap[-1]) > (1 if longest == LONG else 0.4) * tall]
        if gaps:
            widest = max(gaps, key=lambda gap: (len(gap), -abs((gap[0] + gap[-1]) - (end - start))))
            waiting += [(start, start + widest[0]), (start + widest[-1] + 1, end)]
        elif longest < LONG:            # joined letters stay whole
            pieces.append((left + start, left + end))
        else:
            middle = start + (end - start) // 2
            waiting += [(start, middle), (middle, end)]
    pieces.sort(key=lambda piece: piece[0] - piece[1])
    return [piece for piece in pieces if piece[1] - piece[0] > 0.6 * tall] or pieces[:1]


def words(picture, inside=False):
    """(pictures of about a word each, whether they are slices of a photo)"""
    shrink = min(1, LARGEST / max(picture.size))
    if shrink < 1:
        picture = picture.resize([max(1, round(length * shrink)) for length in picture.size], Image.Resampling.BOX)
    given = picture
    # Give letters at or near the edge of plain paper room before resizing.
    # The paper is the most common colour there. JPEG files have noise around the letters.
    pixels = np.asarray(picture)
    rim = np.concatenate((pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1])).astype(np.float32)
    shades, often = np.unique(rim // 32, axis=0, return_counts=True)
    paper = shades[often.argmax()] * 32 + 16
    for _ in range(3):
        paper = np.median(rim[np.max(abs(rim - paper), axis=1) < 32], axis=0)
    on_paper = np.max(abs(rim - paper), axis=1) < 32
    if on_paper.mean() > 0.4:             # also where a pixel or two of paper is left
        pad = max(2, round(min(picture.size) * 0.05))
        picture = ImageOps.expand(picture, pad, tuple(int(channel) for channel in paper))
    if max(picture.size) < 500:           # small letters have too few points to be told from specks
        picture = picture.resize([length * 3 for length in picture.size], Image.Resampling.BICUBIC)
    shades = cv2.cvtColor(np.asarray(picture), cv2.COLOR_RGB2LAB).astype(np.float32)
    light = shades[..., 0]
    if np.ptp(shades, axis=(0, 1)).max() < 20:
        raise Unsuitable("there is no lettering to be seen in the picture", "use a picture with letters that stand out")
    if not inside:
        button = _button(shades)
        if button:
            try:
                pieces, photo = words(picture.crop(button), True)
            except Unsuitable:                  # a bar with nothing in it
                photo = True
            if not photo:
                return pieces, False
    found = _letters(shades, light)
    if found:
        away, letters, lines = found
        tall = max(3, int(np.median([line[3] - line[1] for line in lines])) // 8)
        near = cv2.dilate(letters.astype(np.uint8), np.ones((2 * tall + 1,) * 2, np.uint8)) > 0
        rest = abs(light - _ground(np.where(near, np.median(light[~near]) if (~near).any() else 0, light)))[~near]
        if rest.size and (rest > 15).mean() > BUSY:
            found = None
    if not found:
        return _slices(given), True
    lines.sort(key=lambda line: -(line[3] - line[1]) * min(line[2] - line[0], 8 * (line[3] - line[1])))
    headline = lines[0][3] - lines[0][1]
    strongest = _strongest(away)
    pieces, halves = [], []
    for line in lines:
        if line[3] - line[1] < 0.55 * headline:             # small print is often in another font
            continue
        whole = _cut(line, letters)
        smaller = _cut(line, letters, 1.8) if len(whole) == 1 else []
        for left, right in whole + (smaller if len(smaller) > 1 else []):
            part = away[line[1]:line[3], left:right]
            strong = part[part > 0.3 * strongest]
            part = 255 - np.clip(part / (np.percentile(strong, 70) if strong.size else 255), 0, 1) * 255
            (pieces if (left, right) in whole else halves).append(Image.fromarray(np.pad(part, max(3, int(0.22 * part.shape[0])), constant_values=255).astype(np.uint8)).convert("RGB"))
    return (pieces + halves)[:PIECES], False            # parts of a word are a second look at it


def _button(shades):
    """The inside of a filled box that holds the lettering, as (left, top, right, bottom). Or None."""
    paper = np.median(np.concatenate([shades[0], shades[-1], shades[:, 0], shades[:, -1]]), axis=0)
    apart = (np.sqrt(((shades - paper) ** 2).sum(axis=2)) > 20).astype(np.uint8)
    count, parts, sizes, _ = cv2.connectedComponentsWithStats(apart, connectivity=8)
    if count < 2:
        return None
    largest = 1 + int(sizes[1:, 4].argmax())
    left, top, width, height, ink = sizes[largest]
    if ink < 0.6 * apart.sum():             # one fat letter of a word, such as an m, can be as solid as a button
        return None
    if ink < 0.5 * width * height or min(width, height) < 20 or not 0.02 < width * height / apart.size < 0.98:
        return None
    box = parts[top:top + height, left:left + width] == largest
    if np.concatenate([box[1], box[-2], box[:, 1], box[:, -2]]).mean() < 0.8:       # a fat letter, and not a box
        return None
    edge = max(2, min(width, height) // 12)
    return int(left + edge), int(top + edge), int(left + width - edge), int(top + height - edge)


def _slices(picture):
    """Overlapping parts of the picture in its own colours"""
    width, height = picture.size
    if width <= height:
        return [picture]
    size = min(width, int(2.2 * height))
    count = max(1, min(PIECES, int(np.ceil((width - 0.25 * size) / (0.75 * size)))))
    return [picture.crop((left, 0, left + size, height)) for left in
            (round(n * (width - size) / max(1, count - 1)) for n in range(count))]


def ask(pieces):
    """How well each family fits all of the pieces, from 0 to 1, and how well fonts do that draw no Latin letters.

    Those draw blocks, bars or pictures, and the model names them when it sees no letters at all."""
    model = _model()
    total, nothing = np.zeros(len(model["families"])), 0.0
    for piece in pieces:
        scale = SIDE / max(piece.size)
        size = [max(1, int(length * scale)) for length in piece.size]
        square = Image.new("RGB", (SIDE, SIDE), "white")
        square.paste(piece.resize(size, Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.LANCZOS), ((SIDE - size[0]) // 2, (SIDE - size[1]) // 2))
        given = (np.asarray(square, np.float32) / 255 - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        scores = model["model"].run(None, {"input": given.transpose(2, 0, 1)[None]})[0][0].astype(np.float64)
        chances = np.exp(scores - scores.max())
        chances /= chances.sum()
        known = model["classes"] >= 0
        total += np.log(np.bincount(model["classes"][known], chances[known], len(total)) + 1e-4)
        nothing += np.log(chances[model["classes"] == -2].sum() + 1e-4)
    fits = np.exp(total / len(pieces))
    return fits / max(1, fits.sum()), float(np.exp(nothing / len(pieces)))


def invoke(params):
    if params["capability"].split("@")[0] != "image.analyze.font-identify":
        raise LookupError(f"font-classify does not implement {params['capability']}")
    settings = params.get("settings") or {}
    pieces, photo = words(open_picture(params["inputs"]["image"]["path"]))
    fits, nothing = ask(pieces)
    families = _model()["families"]
    if nothing > fits.max() or photo and families[int(fits.argmax())][0] in PATTERNS:
        raise Unsuitable("no lettering could be read in the picture", "cut the picture to a few large words in one font")
    fonts = [{"font": families[n][0], "kind": families[n][1], "score": round(float(fits[n]), 2),
              **({} if families[n][0] in _model()["without_page"] else {"link": "https://fonts.google.com/specimen/" + quote_plus(families[n][0])}),
              **({"same_letters": families[n][2]} if len(families[n]) > 2 else {})}        # no picture tells these apart
             for n in np.argsort(-fits, kind="stable")[:settings.get("most", 5)]]
    path = os.path.join(params["output_dir"], "fonts.json")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"fonts": fonts}, handle, ensure_ascii=False, indent=2)
    props = {"font": fonts[0]["font"], "score": fonts[0]["score"]}
    warnings = []
    if fits.max() < 0.1:
        warnings.append("No font fits clearly. Compare these with the picture, or cut it to a few large words in one font.")
    if photo:
        warnings.append("The background is busy, so the whole picture was used. Without lettering in it, these names mean nothing.")
    if warnings:
        props["warnings"] = warnings
    return {"outputs": {"fonts": {"path": path, "format": "json", "props": props}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        method = request.get("method")
        try:
            if method == "describe":
                reply["result"] = {"provider": "font-classify", "bindings": ["image.analyze.font-identify@1"]}
            elif method == "invoke":
                reply["result"] = invoke(request.get("params") or {})
            elif method == "shutdown":
                reply["result"] = {"ok": True}
            else:
                raise ValueError(f"unknown method: {method}")
        except Exception as error:
            known = isinstance(error, Unsuitable)
            reply["error"] = {"code": -32000, "message": str(error), "data": {
                "code": "input.unsuitable" if known else "provider.failed", "message": str(error),
                "fix": error.fix if known else "check the picture, and that `bin/cw add font-classify` finished"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
