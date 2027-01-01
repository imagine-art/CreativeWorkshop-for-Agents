"""rapidocr provider: offline image OCR and searchable PDF generation using PP-OCRv4 ONNX."""
import json
import math
import os
import sys
from array import array
from collections import Counter
from difflib import SequenceMatcher

import fitz
import numpy as np
from PIL import ExifTags, Image, ImageDraw, ImageOps
from rapidocr_onnxruntime import RapidOCR

_OCR = None


def _engine():
    global _OCR
    if _OCR is None:
        _OCR = RapidOCR()
    return _OCR


def _from_32bit(image):
    """32-bit grays as 16-bit ones: whole numbers 0 to 65535, or decimals from 0 (black) to 1 (white)."""
    low, high = image.getextrema()
    if image.mode == "I":
        if low < 0 or high > 65535:
            raise ValueError("this picture has whole-number values outside 0 to 65535, so it cannot be read as a "
                             "16-bit gray. Save it as an unsigned 16-bit TIFF")
        return image.convert("I;16")
    # The extrema skip values that are not a number; one of those spoils the sum.
    if not (math.isfinite(sum(array("f", image.tobytes()))) and low >= -0.125 and high <= 2.0):
        raise ValueError("this picture's float values are not all between -0.125 and 2: 0 is black and 1 is white. "
                         "Save it with values from 0 to 1, or as a 16-bit TIFF")
    return image.point(lambda value: value * 65535 + 0.5).convert("I").convert("I;16")     # both conversions clip


def _load(path):
    """Hand the engine what it misreads as an upright 8-bit image.

    It ignores the EXIF orientation tag, so boxes would not fit what viewers show, reads CMYK as RGBA,
    clips 16-bit grey to white, and cannot read 32-bit grey at all.
    """
    with Image.open(path) as im:
        tagged = im.getexif().get(ExifTags.Base.Orientation, 1) != 1
        if tagged:
            im = ImageOps.exif_transpose(im)
        if im.mode == "CMYK":
            return im.convert("RGB")
        if im.mode in ("I", "F"):
            im = _from_32bit(im)
        if im.mode.startswith("I;16"):
            return Image.fromarray((np.asarray(im) >> 8).astype(np.uint8))
        return im if tagged else path


def _contrast(image, box):
    """Estimate the visible luminance range inside one upright OCR polygon."""
    xs, ys = zip(*box)
    left, top = max(0, math.floor(min(xs))), max(0, math.floor(min(ys)))
    right = min(image.width, math.ceil(max(xs)))
    bottom = min(image.height, math.ceil(max(ys)))
    if right <= left or bottom <= top:
        return None

    # Sample at most 512 pixels per axis, even for a long or tilted line.
    size = min(512, right - left), min(512, bottom - top)
    patch = image.resize(size, Image.Resampling.NEAREST, box=(left, top, right, bottom)).convert("RGBA")
    paper = Image.new("RGB", size, "white")
    paper.paste(patch, mask=patch.getchannel("A"))
    mask = Image.new("L", size)
    points = [((x - left) * size[0] / (right - left), (y - top) * size[1] / (bottom - top))
              for x, y in box]
    ImageDraw.Draw(mask).polygon(points, fill=1)
    pixels = np.asarray(paper)[np.asarray(mask, dtype=bool)]
    if not len(pixels):
        return None

    # Linearize sRGB before measuring relative luminance. Exclude isolated
    # bright or dark pixels that would make faint lettering look distinct.
    rgb = pixels.astype(np.float32) / 255
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear[:, 0] * 0.2126 + linear[:, 1] * 0.7152 + linear[:, 2] * 0.0722
    dark, light = np.percentile(luminance, [2, 98])
    return round(float((light + 0.05) / (dark + 0.05)), 2)


def _run_ocr(image_input, min_confidence, letters=False):
    """The lines of text in a picture. With letters, each line also says where each of its letters stands."""
    result, _ = _engine()(image_input, **({"return_word_box": True} if letters else {}))
    items = []
    if not result:
        return items
    for box, text, score, *more in result:
        conf = float(score)
        if conf < min_confidence:
            continue
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in box]
        items.append({"text": str(text), "confidence": round(conf, 4), "box": pts})
        if letters and more and "".join(more[1]) == text and len(more[0]) == len(text):
            items[-1]["letters"] = more[0]
    return items


def _plain(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def _page_words(page):
    """The words the page already holds, where they are displayed. Text that cannot be read back does not count."""
    words = [(fitz.Rect(w[:4]) * page.rotation_matrix, _plain(w[4])) for w in page.get_text("words")]
    return [(rect.normalize(), text) for rect, text in words if text]


def _new_text(text, box, words):
    """The parts of a recognised line that the page does not hold yet, each with the number of its first letter."""
    on_line = [(rect, word) for rect, word in words
               if box.y0 < (rect.y0 + rect.y1) / 2 < box.y1 and box.x0 < (rect.x0 + rect.x1) / 2 < box.x1]
    on_line.sort(key=lambda w: w[0].y0 if _is_upright(text, box) else w[0].x0)
    line = _plain(text)
    # Upside-down lines hold their words from right to left.
    held = max(({i for block in SequenceMatcher(None, line, "".join(order), autojunk=False).get_matching_blocks()
                 for i in range(block.a, block.a + block.size)}
                for order in ([w for _, w in on_line], [w for _, w in reversed(on_line)])), key=len)
    available = Counter(word for _, word in on_line)
    parts, joined, at, seen = [], False, 0, 0
    for token in text.split(" "):
        word = _plain(token)
        size = len(word)
        # A single wrong digit changes an amount or identifier. Match each occurrence exactly.
        if any(c.isdigit() for c in word):
            present = available[word] > 0
            if present:
                available[word] -= 1
        else:
            # Recognition misreads some letters, so most of a word is enough.
            present = on_line and len(held & set(range(seen, seen + size))) >= 0.6 * size
        if present:
            joined = False
        elif joined:
            parts[-1] = (f"{parts[-1][0]} {token}", parts[-1][1])
        else:
            parts.append((token, at))
            joined = True
        at += len(token) + 1
        seen += size
    return parts


def _is_upright(text, box):
    return len(text) > 2 and box.height > 1.5 * box.width


def _stretches(item, box, upright):
    """Where the letters of a line start and end along it. Without places from the engine, they share it evenly."""
    low, high = (box.y0, box.y1) if upright else (box.x0, box.x1)
    count = len(item["text"])
    if "letters" not in item:
        return [(low + (high - low) * i / count, low + (high - low) * (i + 1) / count) for i in range(count)]
    along = [[point[1 if upright else 0] * item["scale"] for point in letter] for letter in item["letters"]]
    return [(max(low, min(side)), min(high, max(side))) for side in along]


def _band(item, box, upright, first, last):
    """The two sides of a word across its line. On a scan that lies slightly askew, every word has its own."""
    (low, high), (start, stop) = ((box.x0, box.x1), (box.y0, box.y1)) if upright else ((box.y0, box.y1), (box.x0, box.x1))
    if "letters" not in item:
        return low, high
    middles = np.array([np.mean(letter, axis=0) for letter in item["letters"]], float)[:, ::-1 if upright else 1]
    along, across = (middles * item["scale"]).T
    from_middle = along - along.mean()
    spread = (from_middle ** 2).sum()
    slope = (from_middle * across).sum() / spread if spread else 0.0
    rise = abs(slope) * (stop - start)
    if rise < 0.15 * (high - low):      # no more than the letter boxes of a level line differ
        return low, high
    # The box of the line holds its rise as well. Without that, it is as high as the letters are.
    half = max(4.0, high - low - rise) / 2
    middle = (low + high) / 2 + slope * (along[first:last].mean() - (start + stop) / 2)
    return middle - half, middle + half


def _write_line(shape, item, box, parts, rotation):
    """Put each word of a line, invisible, exactly over the word in the picture. Marking, searching and blacking out
    text go by these places."""
    upright = _is_upright(item["text"], box)
    places = _stretches(item, box, upright)
    turn = (rotation + (270 if upright else 0)) % 360
    for text, first in parts:
        # Helvetica stores anything beyond Latin-1 as dots.
        name = "helv" if all(ord(c) < 256 for c in text) else "china-s"
        font, end = fitz.Font(name), first - 1
        for word in text.split(" "):
            at = end + 1
            end = at + len(word)
            if not word:
                continue
            start, stop = places[at][0], max(place[1] for place in places[at:end])
            low, high = _band(item, box, upright, at, end)
            size = max(4.0, min(72.0, (high - low) * 0.85))
            drop = (high - low) * 0.2       # letters such as g reach below the line that the others stand on
            pieces = [(word, start, stop)]
            if end + 1 < first + len(text):     # a space of its own fills the gap, so that a phrase is found as well
                pieces.append((" ", stop, places[end + 1][0]))
            for piece, start, stop in pieces:
                natural = font.text_length(piece, size)
                squeeze = max(0.1, min(10.0, (stop - start) / natural)) if natural else 1
                point = fitz.Point(low + drop, start) if upright else fitz.Point(start, high - drop)
                # OCR boxes are in the displayed page; insert_text wants unrotated coordinates.
                point = point * shape.page.derotation_matrix
                shape.insert_text(point, piece, rotate=turn, fontname=name, fontsize=size, render_mode=3,
                                  morph=(point, fitz.Matrix(1, squeeze) if turn % 180 else fitz.Matrix(squeeze, 1)))


def invoke(params):
    cap = params["capability"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    if cap == "image.analyze.text@1":
        src = params["inputs"]["image"]["path"]
        fmt = str(s.get("format", "json")).lower()
        min_conf = float(s.get("min_confidence", 0.2))
        image_input = _load(src)
        items = _run_ocr(image_input, min_conf)
        full_text = "\n".join(item["text"] for item in items)
        if fmt == "txt":
            out = os.path.join(out_dir, "ocr.txt")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(full_text + ("\n" if full_text else ""))
            return {"outputs": {"result": {"path": out, "format": "txt",
                                           "props": {"lines": len(items), "characters": len(full_text)}}}}
        if items:
            # Use the same orientation and bit depth as the recognition pass.
            with (image_input if isinstance(image_input, Image.Image) else Image.open(src)) as image:
                for item in items:
                    item["contrast"] = _contrast(image, item["box"])
        out = os.path.join(out_dir, "ocr.json")
        payload = {"text": full_text, "lines": items, "line_count": len(items)}
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return {"outputs": {"result": {"path": out, "format": "json",
                                       "props": {"lines": len(items), "characters": len(full_text)}}}}

    if cap == "document.ocr.searchable-pdf@1":
        src = params["inputs"]["document"]["path"]
        dpi = int(s.get("dpi", 200))
        min_conf = float(s.get("min_confidence", 0.2))
        doc = fitz.open(src)
        total_lines = 0
        try:
            scale = 72.0 / float(dpi)
            for page in doc:
                pix = page.get_pixmap(dpi=dpi, alpha=False)
                arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                items = _run_ocr(arr, min_conf, letters=True)
                words = _page_words(page)
                shape = page.new_shape()
                for item in items:
                    xs, ys = ([p[i] * scale for p in item["box"]] for i in (0, 1))
                    box = fitz.Rect(min(xs), min(ys), max(xs), max(max(ys), min(ys) + 4))
                    parts = _new_text(item["text"], box, words)
                    _write_line(shape, {**item, "scale": scale}, box, parts, page.rotation)
                    total_lines += bool(parts)
                shape.commit()
            out = os.path.join(out_dir, "searchable.pdf")
            pages = len(doc)
            doc.save(out, deflate=True, garbage=3)
        finally:
            doc.close()
        return {"outputs": {"document": {"path": out, "format": "pdf",
                                         "props": {"pages": pages, "ocr_lines": total_lines}}}}

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'rapidocr', "upstream_version": '1.4.4', "bindings": ['image.analyze.text@1', 'document.ocr.searchable-pdf@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "rapidocr.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
