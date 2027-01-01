"""rembg provider: offline AI background removal, subject mask, and crop-to-subject via u2netp ONNX."""
import io
import json
import math
import os
import re
import sys
from array import array

import numpy as np
import onnxruntime as ort
from PIL import ExifTags, Image, ImageChops, ImageCms, ImageColor, ImageFilter, ImageOps

# A phone photo can have 200 million pixels (16320 x 12240). Pillow refuses anything over 179 million as a possible
# decompression bomb, so such photos failed before any work was done; a real bomb is still refused over 420 million.
Image.MAX_IMAGE_PIXELS = 210_000_000

_SESSION = None
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _model_path():
    candidates = []
    if os.environ.get("CW_BIN_DIR"):
        candidates.append(os.path.join(os.environ["CW_BIN_DIR"], "u2netp.onnx"))
    env_root = os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))
    candidates.append(os.path.join(env_root, "bin", "u2netp.onnx"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise RuntimeError(f"u2netp.onnx not found in {candidates}")


def _session():
    global _SESSION
    if _SESSION is None:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        _SESSION = ort.InferenceSession(_model_path(), sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSION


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


def _to_8bit(image):
    """Scale 16-bit grays to 8-bit; Pillow's own convert() clips them to white."""
    if image.mode in ("I", "F"):
        image = _from_32bit(image)
    if not image.mode.startswith("I;16"):
        return image
    samples = image.convert("I")
    transparent = samples.info.pop("transparency", None)
    image = samples.point(lambda value: (value + 128) / 257).convert("L")
    if transparent is not None:
        alpha = [255] * 65536
        alpha[transparent] = 0
        image.putalpha(samples.point(alpha, "L"))
    return image


def _predict_mask(img):
    rgb = _to_8bit(img).convert("RGB")
    resized = rgb.resize((320, 320), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32)
    peak = float(arr.max())
    if peak > 0:
        arr = arr / peak
    arr = (arr - _MEAN) / _STD
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    sess = _session()
    inp_name = sess.get_inputs()[0].name
    pred = sess.run(None, {inp_name: tensor})[0][:, 0, :, :]
    lo, hi = float(pred.min()), float(pred.max())
    if hi - lo > 1e-8:
        pred = (pred - lo) / (hi - lo)
    else:
        pred = np.zeros_like(pred)
    mask_arr = (np.clip(pred[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(mask_arr, mode="L").resize(img.size, Image.Resampling.LANCZOS)


def _parse_color(color):
    """A hex code, with or without its #, or a name such as white."""
    try:
        return ImageColor.getrgb(f"#{color}" if re.fullmatch(r"[0-9a-fA-F]{3}|[0-9a-fA-F]{6}", color) else color)[:3]
    except ValueError:
        raise ValueError(f"invalid hex color {color!r}; use a code such as #ff6600 or a name such as white") from None


def _resolution(image):
    """The pixels per inch across and down of the picture as it is shown, or None when the file does not say.

    Ask before the pixels load: Pillow turns a TIFF then, and drops the tag that says so.
    """
    try:
        across, down = (float(n) for n in image.info["dpi"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (1 < across < 65536 and 1 < down < 65536):       # 0 or 1 stands for "unknown" in many files
        return None
    return (down, across) if image.getexif().get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8) else (across, down)


def _as_png_can_hold(image, colored):
    """The picture in a mode that PNG has, with a profile that describes it. Colored: the result will be RGB."""
    if image.mode in ("I", "F"):        # PNG has no 32-bit grays; their 16-bit version keeps the brightness
        image = _from_32bit(image)
    icc = image.info.get("icc_profile")
    kind = {b"CMYK": "CMYK", b"GRAY": "L", b"Lab ": "LAB"}.get(icc[16:20]) if icc else None
    gray = image.mode in ("1", "L", "LA") or image.mode.startswith("I")
    if not colored and gray and kind in (None, "L"):
        return image
    if image.mode not in ("CMYK", "LAB") and kind is None:
        return image
    alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
    try:
        # Only a profile of the same kind says something about these numbers.
        source = ImageCms.ImageCmsProfile(io.BytesIO(icc)) if kind and (kind == image.mode or kind == "L" and gray) else None
        if source is None and image.mode == "LAB":
            source, kind = ImageCms.createProfile("LAB"), "LAB"
        if source is not None:
            image = ImageCms.profileToProfile(_to_8bit(image).convert(kind) if kind == "L" else image, source,
                                              ImageCms.createProfile("sRGB"), outputMode="RGB")
    except (ImageCms.PyCMSError, OSError):
        pass                            # a damaged profile says nothing about the colours
    image = _to_8bit(image).convert("RGB")
    if alpha:
        image.putalpha(alpha)
    image.info.pop("icc_profile", None)
    return image


def _in_space(color, icc):
    """The colour as numbers in the colour space of the photo, whose profile the result keeps."""
    if not icc:
        return color
    try:
        dot = ImageCms.profileToProfile(Image.new("RGB", (1, 1), color), ImageCms.createProfile("sRGB"),
                                        ImageCms.ImageCmsProfile(io.BytesIO(icc)))
    except (ImageCms.PyCMSError, OSError):
        return color
    return dot.getpixel((0, 0))


def _parse_aspect(text):
    parts = text.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid aspect_ratio {text!r}, use W:H such as 1:1 or 16:9")
    w, h = float(parts[0]), float(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError("aspect ratio components must be positive")
    return w / h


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


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["image"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    with Image.open(src) as im:
        if _several_frames(im):
            raise ValueError("This operation requires a single-frame image to avoid losing pages, frames or views")
        resolution = _resolution(im)
        im.load()
        im = _as_png_can_hold(ImageOps.exif_transpose(im), colored=cap == "image.background.remove@1")
        details = {"dpi": resolution} if resolution else {}     # so that the result prints as large as the photo
        mask = _predict_mask(im)

        if cap == "image.background.remove@1":
            threshold = float(s.get("threshold", 0.0))
            feather = float(s.get("feather", 0.5))
            bgcolor = str(s.get("bgcolor", "")).strip()
            if threshold > 0.0:
                cutoff = int(threshold * 255)
                mask = mask.point(lambda v: 255 if v >= cutoff else 0)
            if feather > 0.0:
                mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
            rgba = _to_8bit(im).convert("RGBA")
            # Keep whatever was already transparent in the input
            rgba.putalpha(ImageChops.darker(rgba.getchannel("A"), mask))
            if bgcolor:
                icc = im.info.get("icc_profile")
                bg = Image.new("RGBA", rgba.size, _in_space(_parse_color(bgcolor), icc) + (255,))
                out_img = Image.alpha_composite(bg, rgba).convert("RGB")
                if icc:
                    details["icc_profile"] = icc
            else:
                out_img = rgba
            out = os.path.join(out_dir, "cutout.png")
            out_img.save(out, format="PNG", **details)
            return {"outputs": {"image": {"path": out, "format": "png",
                                          "props": {"width": out_img.width, "height": out_img.height, "mode": out_img.mode}}}}

        if cap == "image.segment.subject@1":
            threshold = float(s.get("threshold", 0.0))
            invert = bool(s.get("invert", False))
            if threshold > 0.0:
                cutoff = int(threshold * 255)
                mask = mask.point(lambda v: 255 if v >= cutoff else 0)
            if invert:
                mask = mask.point(lambda v: 255 - v)
            out = os.path.join(out_dir, "mask.png")
            mask.save(out, format="PNG", **details)
            return {"outputs": {"mask": {"path": out, "format": "png",
                                         "props": {"width": mask.width, "height": mask.height, "mode": mask.mode}}}}

        if cap == "image.geometry.crop-to-subject@1":
            padding = float(s.get("padding", 0.08))
            aspect = str(s.get("aspect_ratio", "")).strip()
            arr = np.asarray(mask)
            ys, xs = np.where(arr >= 25)
            w, h = im.size
            if len(xs) == 0 or len(ys) == 0:
                x0, y0, x1, y1 = 0, 0, w, h
            else:
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                pad_x = int(round((x1 - x0) * padding))
                pad_y = int(round((y1 - y0) * padding))
                x0 = max(0, x0 - pad_x)
                y0 = max(0, y0 - pad_y)
                x1 = min(w, x1 + pad_x)
                y1 = min(h, y1 + pad_y)

            if aspect:
                target = _parse_aspect(aspect)
                bw, bh = max(1, x1 - x0), max(1, y1 - y0)
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                if bw / bh < target:
                    nw = min(w, int(round(bh * target)))
                    nh = min(h, int(round(nw / target)))
                else:
                    nh = min(h, int(round(bw / target)))
                    nw = min(w, int(round(nh * target)))
                nw, nh = max(1, nw), max(1, nh)
                x0 = int(round(max(0, min(w - nw, cx - nw / 2.0))))
                y0 = int(round(max(0, min(h - nh, cy - nh / 2.0))))
                x1, y1 = min(w, x0 + nw), min(h, y0 + nh)

            cropped = im.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
            out = os.path.join(out_dir, "subject.png")
            cropped.save(out, format="PNG", **details)
            return {"outputs": {"image": {"path": out, "format": "png",
                                          "props": {"width": cropped.width, "height": cropped.height, "mode": cropped.mode}}}}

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
                res = {"provider": 'rembg', "upstream_version": 'u2netp-v0.0.0', "bindings": ['image.background.remove@1', 'image.segment.subject@1', 'image.geometry.crop-to-subject@1']}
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
                   "data": {"code": "rembg.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
