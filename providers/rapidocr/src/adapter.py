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
from PIL import ExifTags, Image, ImageOps
from rapidocr_onnxruntime import RapidOCR

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import captions  # noqa: E402

_OCR = None


class Stop(Exception):
    """The file is fine but cannot give what was asked; says why and what to do instead."""
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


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


def _run_ocr(image_input, min_confidence):
    result, _ = _engine()(image_input)
    items = []
    if not result:
        return items
    for box, text, score in result:
        conf = float(score)
        if conf < min_confidence:
            continue
        pts = [[round(float(x), 1), round(float(y), 1)] for x, y in box]
        items.append({"text": str(text), "confidence": round(conf, 4), "box": pts})
    return items


def _plain(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def _page_words(page):
    """The words the page already holds, where they are displayed. Text that cannot be read back does not count."""
    words = [(fitz.Rect(w[:4]) * page.rotation_matrix, _plain(w[4])) for w in page.get_text("words")]
    return [(rect.normalize(), text) for rect, text in words if text]


def _new_text(text, box, words):
    """The parts of a recognised line that the page does not hold yet, each with its place in the line, from 0 to 1."""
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
            parts.append((token, at / len(text)))
            joined = True
        at += len(token) + 1
        seen += size
    return parts


def _is_upright(text, box):
    return len(text) > 2 and box.height > 1.5 * box.width


def _stamp(seconds, mark):
    whole = round(seconds * 1000)
    return f"{whole // 3600000:02d}:{whole // 60000 % 60:02d}:{whole // 1000 % 60:02d}{mark}{whole % 1000:03d}"


def _read_captions(path, s, out_dir):
    fmt, position = s.get("format", "srt"), s.get("position", "bottom")
    # The engine enlarges a wide strip by default, which is several times slower and joins words.
    engine = RapidOCR(det_limit_type="max", det_limit_side_len=captions.SIZE)
    cues, left_out, length = captions.read(engine, path, position, float(s.get("min_confidence", 0.6)))
    if not length:
        raise Stop("video.missing-picture", "this file has no picture that can be read", "choose a video, or convert it to MP4 first")
    if not cues and left_out:
        raise Stop("video.no-captions", "the only text there never changes, so it is no caption: " + ", ".join(left_out[:5]),
                   "choose another position, or read one picture of the video with image.analyze.text")
    if not cues:
        where = "in the picture" if position == "anywhere" else f"in the {position} part of the picture"
        raise Stop("video.no-captions", f"no captions in English or Chinese were found {where}",
                   "choose another position. For subtitles from the speech, use video.subtitle.generate")
    out = os.path.join(out_dir, f"captions.{fmt}")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write("WEBVTT\n\n" if fmt == "vtt" else "")
        for n, cue in enumerate(cues, 1):
            times = " --> ".join(_stamp(cue[key], "." if fmt == "vtt" else ",") for key in ("start", "end"))
            text = cue["text"].replace("&", "&amp;").replace("<", "&lt;") if fmt == "vtt" else cue["text"]
            f.write(("" if fmt == "vtt" else f"{n}\n") + f"{times}\n{text}\n\n")
    props, warnings = {"format": fmt, "captions": len(cues)}, []
    unclear = [cue for cue in cues if cue["score"] < 0.9]
    if len(unclear) > len(cues) / 2:
        warnings.append("most captions were hard to read, so many words may be wrong. Only English and Chinese can be read, not other alphabets")
    elif unclear:
        shown = ", ".join(_stamp(cue["start"], ".") for cue in unclear[:10])
        warnings.append(f"check the words at {shown}" + (f" and {len(unclear) - 10} more places" if len(unclear) > 10 else ""))
    if left_out:
        warnings.append("left out text that stays on screen, such as a logo: " + ", ".join(left_out[:5]))
    if warnings:
        props["warnings"] = warnings
    return {"subtitle": {"path": out, "format": fmt, "props": props}}


def invoke(params):
    cap = params["capability"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    if cap == "image.analyze.text@1":
        src = params["inputs"]["image"]["path"]
        fmt = str(s.get("format", "json")).lower()
        min_conf = float(s.get("min_confidence", 0.2))
        items = _run_ocr(_load(src), min_conf)
        full_text = "\n".join(item["text"] for item in items)
        if fmt == "txt":
            out = os.path.join(out_dir, "ocr.txt")
            with open(out, "w", encoding="utf-8", newline="\n") as f:
                f.write(full_text + ("\n" if full_text else ""))
            return {"outputs": {"result": {"path": out, "format": "txt",
                                           "props": {"lines": len(items), "characters": len(full_text)}}}}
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
                items = _run_ocr(arr, min_conf)
                words = _page_words(page)
                for item in items:
                    pts = item["box"]
                    xs = [p[0] for p in pts]
                    ys = [p[1] for p in pts]
                    x0 = min(xs) * scale
                    y1 = max(ys) * scale
                    box_h = max(4.0, (max(ys) - min(ys)) * scale)
                    box = fitz.Rect(x0, min(ys) * scale, max(xs) * scale, y1)
                    parts = _new_text(item["text"], box, words)
                    upright = _is_upright(item["text"], box)
                    for text, place in parts:
                        start = fitz.Point(x0, box.y0 + box.height * place) if upright else \
                            fitz.Point(x0 + box.width * place, y1)
                        # OCR boxes are in the displayed page; insert_text wants unrotated coordinates.
                        page.insert_text(
                            start * page.derotation_matrix,
                            text,
                            rotate=(page.rotation + (270 if upright else 0)) % 360,
                            # Helvetica stores anything beyond Latin-1 as dots.
                            fontname="helv" if all(ord(c) < 256 for c in text) else "china-s",
                            fontsize=max(4.0, min(72.0, (box.width if upright else box_h) * 0.85)),
                            render_mode=3,
                        )
                    total_lines += bool(parts)
            out = os.path.join(out_dir, "searchable.pdf")
            pages = len(doc)
            doc.save(out, deflate=True, garbage=3)
        finally:
            doc.close()
        return {"outputs": {"document": {"path": out, "format": "pdf",
                                         "props": {"pages": pages, "ocr_lines": total_lines}}}}

    if cap == "video.subtitle.read-from-picture@1":
        return {"outputs": _read_captions(params["inputs"]["video"]["path"], s, out_dir)}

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
                res = {"provider": 'rapidocr', "upstream_version": '1.4.4', "bindings": ['image.analyze.text@1', 'document.ocr.searchable-pdf@1', 'video.subtitle.read-from-picture@1']}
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
                   "data": {"code": getattr(exc, "code", "rapidocr.failed"), "message": str(exc), "fix": getattr(exc, "fix", "")}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
