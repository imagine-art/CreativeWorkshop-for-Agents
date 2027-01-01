"""ZXing-C++ provider: speaks provider-protocol@1 to read QR codes and barcodes in pictures."""
import json
import math
import os
import re
import sys
from array import array

import zxingcpp
from PIL import Image, ImageOps

# A phone photo can have 200 million pixels (16320 x 12240). Pillow refuses anything over 179 million as a possible
# decompression bomb, so such photos failed before any work was done; a real bomb is still refused over 420 million.
Image.MAX_IMAGE_PIXELS = 210_000_000

PROVIDER, VERSION = "zxing-cpp", "3.2.3"
SMALL = 800         # pictures up to this size are also read enlarged: their bars can be a pixel wide


def _from_32bit(image):
    """32-bit grays as 8-bit ones, darkest to lightest: files differ in range, and a code only needs contrast."""
    # The extrema skip values that are not a number; one of those spoils the sum.
    if image.mode == "F" and not math.isfinite(sum(array("f", image.tobytes()))):
        raise ValueError("this picture has a value that is not a number or is infinite. Save it as a 16-bit TIFF or PNG")
    low, high = image.getextrema()
    if low == high:
        return Image.new("L", image.size, 255)
    scale = 255 / (high - low)
    # Scaling before conversion keeps adjacent 32-bit integers distinct above 2**24.
    return image.point(lambda value: value * scale - low * scale).convert("L")


def _open(path):
    """The first picture in gray, upright and on white paper: a code on a transparent PNG is black on nothing."""
    with Image.open(path) as image:
        image.load()
        image = ImageOps.exif_transpose(image)
        if image.mode in ("I", "F"):
            image = _from_32bit(image)
        if image.mode.startswith("I;16"):
            image = image.convert("I").point(lambda value: value / 257).convert("L")
        if image.has_transparency_data:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
        return image.convert("L")


def _kind(barcode):
    """QRCode, EAN13 and Code128 as qr-code, ean-13 and code-128."""
    name = str(barcode.format).rsplit(".", 1)[-1].replace(" ", "")
    return re.sub(r"(?<=[a-z])(?=[A-Z0-9])|(?<=[A-Z])(?=[A-Z][a-z])|(?<=[A-Z])(?=[0-9])", "-", name).lower().replace("pdf-417", "pdf417")


def _same_location(first, second):
    # Compare horizontal and vertical spans independently. Stacked labels can be much wider than tall.
    for axis in (0, 1):
        a = [p[axis] for p in first]
        b = [p[axis] for p in second]
        span = max(max(a) - min(a), max(b) - min(b))
        if abs(sum(a) - sum(b)) / 4 > max(2, span / 2):
            return False
    return True


def _locations(image, barcode):
    """A linear scan can span two identical labels. Recheck bands separated by blank rows."""
    pos = barcode.position
    corners = [(p.x, p.y) for p in (pos.top_left, pos.top_right, pos.bottom_right, pos.bottom_left)]
    (left, top), (right, tr), (_, bottom), (_, bl) = corners
    if top != tr or bottom != bl or right <= left or bottom <= top:
        return [corners]
    crop = image.crop((left, top, right + 1, bottom + 1))
    rows = crop.point(lambda value: 255 if value < 128 else 0).getprojection()[1]
    bands = list(re.finditer(b"\x01{3,}", bytes(rows)))
    if not 2 <= len(bands) <= 64:
        return [corners]
    separate = []
    for band in bands:
        start, stop = top + band.start(), top + band.end()
        label = image.crop((left, start, right + 1, stop))
        matches = zxingcpp.read_barcodes(ImageOps.expand(label, 12, 255))
        if not any(item.format == barcode.format and item.text == barcode.text for item in matches):
            return [corners]
        separate.append([(left, start), (right, start), (right, stop - 1), (left, stop - 1)])
    return separate


def read_codes(path, settings, out_dir):
    image = _open(path)
    width, height = image.size
    found = []
    for scale in (1, 3) if max(image.size) <= SMALL else (1,):
        # A code that fills the picture has no quiet zone, which readers need: give it a white rim.
        rim = max(12, max(image.size) * scale // 25)
        look = ImageOps.expand(image.resize((width * scale, height * scale), Image.Resampling.BICUBIC), rim, 255)
        previous = found.copy()
        for barcode in zxingcpp.read_barcodes(look):
            kind = _kind(barcode)
            for location in _locations(look, barcode):
                corners = [[max(0, min(width, round((x - rim) / scale))),
                            max(0, min(height, round((y - rim) / scale)))] for x, y in location]
                if any(code["type"] == kind and code["text"] == barcode.text
                       and _same_location(code["corners"], corners) for code in previous):
                    continue
                found.append({"type": kind, "text": barcode.text, "corners": corners})
    found.sort(key=lambda code: (min(y for _, y in code["corners"]), min(x for x, _ in code["corners"])))
    out = os.path.join(out_dir, "codes.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"width": width, "height": height, "count": len(found), "codes": found}, f, indent=2, ensure_ascii=False)
    return {"codes": {"path": out, "format": "json", "props": {"count": len(found)}}}


HANDLERS = {"image.analyze.codes": read_codes}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise LookupError(capability)
    return {"outputs": HANDLERS[capability](params["inputs"]["image"]["path"], params.get("settings") or {},
                                            params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict) or not isinstance(request.get("method"), str):
                raise ValueError("expected a request object with a method")
            request_id = request.get("id")
            method = METHODS.get(request["method"])
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}",
                              "check the bindings in machine.yaml")
        except (OSError, SyntaxError) as exc:
            response = _error(request_id, "input.unreadable", f"the picture cannot be read: {exc}",
                              "save it as JPEG or PNG first")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the file is a valid picture")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
