"""vtracer provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

Maps the tool-neutral contract settings (palette, curves …) to vtracer's own options.
"""
import io
import json
import math
import os
import re
import sys
from array import array
from importlib.metadata import version

import vtracer
from PIL import ExifTags, Image, ImageChops, ImageCms, ImageFilter, ImageOps, ImageStat

CURVES = {"smooth": "spline", "polygon": "polygon", "pixel": "pixel"}
LEVELS = 10
NEARLY_SOLID = 247


EXTENSIONS = {"PNG": (".png",), "JPEG": (".jpg", ".jpeg"), "WEBP": (".webp",), "BMP": (".bmp",), "GIF": (".gif",), "TIFF": (".tif", ".tiff")}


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


def _in_srgb(image):
    """The picture in the colours that viewers show, or itself when it has no colour profile that fits."""
    profile = image.info.get("icc_profile")
    if not profile:
        return image
    pixels = image
    if image.mode == "I;16" and image.has_transparency_data:
        solid = [255] * 65536           # convert() would clip the 16 bits
        solid[image.info["transparency"]] = 0
        opacity = image.convert("I").point(solid, "L")
    elif image.mode == "P" or image.has_transparency_data:
        rgba = image.convert("RGBA")
        opacity = rgba.getchannel("A")
        pixels = rgba.convert("L" if image.mode in ("L", "LA") else "RGB")      # a gray profile fits gray pixels only
    try:
        shown = ImageCms.profileToProfile(pixels, io.BytesIO(profile), ImageCms.createProfile("sRGB"), outputMode="RGB")
    except ImageCms.PyCMSError:
        return image
    if image.has_transparency_data:
        shown.putalpha(opacity)
    return shown


def _readable(path, folder):
    """The picture as vtracer can read it.

    It ignores the EXIF orientation tag phones write and the colour profile, and goes by the extension, which is often
    wrong on pictures from the web.
    It cannot read 32-bit grays at all.
    """
    try:
        with Image.open(path) as im:
            named_right = path.lower().endswith(EXTENSIONS.get(im.format, ()))
            upright = im.getexif().get(ExifTags.Base.Orientation, 1) == 1
            turned = ImageOps.exif_transpose(im)
            if turned.mode in ("I", "F"):
                turned = _from_32bit(turned)
            shown = _in_srgb(turned)
            if named_right and im.mode not in ("I", "F") and upright and shown is turned:
                return path
    except (OSError, Image.DecompressionBombError):     # leave unreadable and huge files to vtracer
        return path
    copy = os.path.join(folder, "upright.png")
    (shown.convert("RGB") if shown.mode == "CMYK" else shown).save(copy)
    return copy


def _cutout(path):
    """The picture with its transparency, or None when it has none to show."""
    try:
        with Image.open(path) as im:
            if not im.has_transparency_data:
                return None
            rgba = im.convert("RGBA")
    except (OSError, Image.DecompressionBombError):
        return None
    return rgba if rgba.getchannel("A").getextrema()[0] < 255 else None


def _trace_black_and_white(source, target, config, folder):
    """In black and white vtracer also traces the colours hidden under transparent pixels, so give it paper instead."""
    cutout = _cutout(source)
    if cutout is None:
        return vtracer.convert_file(source, target, config)
    flat = os.path.join(folder, "flat.png")
    paper = Image.new("RGBA", cutout.size, "white")
    Image.alpha_composite(paper, cutout).convert("RGB").save(flat)
    vtracer.convert_file(flat, target, config)
    with open(target, encoding="utf-8") as f:
        if "<path" in f.read():
            return
    # Light artwork, such as a white logo, cannot be seen on white: trace its shape.
    alpha = cutout.getchannel("A")
    threshold = max(1, (alpha.getextrema()[1] + 1) // 2)
    alpha.point(lambda a: 0 if a >= threshold else 255).convert("RGB").save(flat)
    vtracer.convert_file(flat, target, config)


def _layers(cutout):
    """How see-through each area is: pairs of a mask and its opacity. Empty when only edges are see-through.

    vtracer draws everything solid. Edges stay sharp, so they join the most similar area next to them.
    """
    alpha = cutout.getchannel("A").point(lambda a: 255 if a >= NEARLY_SOLID else a)
    partial = alpha.point(lambda a: 255 if 0 < a < 255 else 0)
    inside = partial.filter(ImageFilter.MinFilter(3))       # an edge is too thin for this
    counts = alpha.histogram(inside)
    thin = None
    if not any(counts):
        if not partial.getbbox():
            return []
        # A one- or two-pixel stroke has no interior. Keep its opacity
        # unless all translucent pixels belong to the edge of solid ink.
        solid = alpha.point(lambda a: 255 if a == 255 else 0)
        # Lanczos resampling can leave a faint halo four pixels wide.
        thin = ImageChops.subtract(partial, solid.filter(ImageFilter.MaxFilter(9)))
        counts = alpha.histogram(thin)
        if not any(counts):
            return []
    # A fade becomes steps. An even area keeps its value.
    step, even = 256 / LEVELS, {a for a, count in enumerate(counts) if count > sum(counts) / 10}

    def group(a):
        return a if a in even or a in (0, 255) else round((a // step + 0.5) * step)

    grouped = alpha if len(counts) - counts.count(0) <= LEVELS else alpha.filter(ImageFilter.MedianFilter(3)).point(group)
    sure = ImageChops.lighter(inside, partial.point(lambda p: 255 - p))
    owners = Image.new("L", alpha.size, 0)
    owners.paste(grouped, mask=sure)
    # Thin lines and small text have no inside and no broad area next to them: they are as strong as their strongest part.
    if thin is None:
        alone = owners.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(7)).point(lambda a: 0 if a else 255)
        thin = ImageChops.multiply(partial, alone)
    owners.paste(alpha.filter(ImageFilter.MaxFilter(3)).point(group), mask=thin)
    sure = ImageChops.lighter(sure, thin)
    levels = [a for a, count in enumerate(owners.histogram(sure)) if count]
    for _ in range(2):      # an edge is up to two pixels wide on each side
        best, chosen = Image.new("L", alpha.size, 255), owners.copy()
        reached = sure
        for level in levels:
            here = ImageChops.multiply(owners.point(lambda a, level=level: 255 if a == level else 0), sure)
            near = here.filter(ImageFilter.MaxFilter(3))
            away = alpha.point(lambda a, level=level: min(254, abs(a - level)))
            closer = ImageChops.multiply(near, ImageChops.subtract(best, away).point(lambda d: 255 if d else 0))
            best.paste(away, mask=closer)
            chosen.paste(level, mask=closer)
            reached = ImageChops.lighter(reached, near)
        chosen.paste(owners, mask=sure)
        owners, sure = chosen, reached
    counts = owners.histogram()
    return [(owners.point(lambda a, level=level: 255 if a == level else 0), level / 255) for level in levels if level and counts[level]]


def _trace_layers(cutout, layers, target, config, folder):
    """Trace each area with its opacity.

    A layer also covers the less see-through areas, in their own colours. Together the layers there add up to
    the right opacity, and no line shows between two areas.
    """
    part, groups, below = os.path.join(folder, "layer.png"), [], 0
    solid = next((mask for mask, opacity in layers if opacity == 1), None)
    for i, (own, opacity) in enumerate(layers):
        picture, mask = cutout.convert("RGB"), own
        for other, _ in layers[i + 1:]:
            mask = ImageChops.lighter(mask, other)
        if solid and opacity < 1:       # it covers this layer, so it needs no detail here
            picture.paste(tuple(round(value) for value in ImageStat.Stat(picture, own).mean), mask=solid)
        picture.putalpha(mask)
        picture.save(part, compress_level=1)
        vtracer.convert_file(part, target, config)
        with open(target, encoding="utf-8") as f:
            start, shapes = re.search(r"(.*?<svg[^>]*>)(.*)</svg>", f.read(), re.S).groups()
        groups.append(shapes if opacity == 1 else f'<g opacity="{1 - (1 - opacity) / (1 - below):.3g}">{shapes}</g>\n')
        below = opacity
    with open(target, "w", encoding="utf-8") as f:
        f.write(start + "".join(groups) + "</svg>\n")


def trace(params):
    s = params.get("settings", {})
    folder = params["output_dir"]
    source = _readable(params["inputs"]["image"]["path"], folder)
    target = os.path.join(folder, "vector.svg")
    config = vtracer.Config(
        clustering="binary" if s["palette"] == "black-and-white" else "color-cluster",
        mode=CURVES[s["curves"]],
        filter_speckle=s["ignore_specks"],
        color_precision=s["color_detail"],
    )
    if s["palette"] == "black-and-white":
        _trace_black_and_white(source, target, config, folder)
    else:
        cutout = _cutout(source)
        layers = _layers(cutout) if cutout else []
        if cutout and not cutout.getbbox():     # vtracer crashes when there is nothing to see
            with open(target, "w", encoding="utf-8") as f:
                f.write('<svg version="1.1" xmlns="http://www.w3.org/2000/svg" width="%d" height="%d"></svg>\n' % cutout.size)
        elif layers:
            _trace_layers(cutout, layers, target, config, folder)
        else:
            vtracer.convert_file(source, target, config)
    with open(target, encoding="utf-8") as f:
        svg = f.read()
    size = re.search(r'width="(\d+)" height="(\d+)"', svg)
    props = {"paths": svg.count("<path"), "bytes": len(svg.encode())}
    if size:
        props.update(width=int(size.group(1)), height=int(size.group(2)))
    return {"outputs": {"vector": {"path": target, "format": "svg", "props": props}}}


class Refused(Exception):
    """A request that cannot be met, with a code and a way out."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.message, self.fix = code, message, fix


def _own_folder():
    """Tools run isolated, so name the folder of this file. OpenCV and fontTools load only when they are needed."""
    folder = os.path.dirname(os.path.abspath(__file__))
    if folder not in sys.path:
        sys.path.insert(0, folder)


def handwriting_sheet(params):
    _own_folder()
    import handwriting_sheet as sheet
    try:
        with open(params["inputs"]["name"]["path"], encoding="utf-8") as f:
            name = sheet.clean_name(f.read(4096))
    except UnicodeDecodeError as exc:
        raise Refused("input.unreadable", "the name is not plain text", "save it as a UTF-8 text file") from exc
    return {"outputs": {"document": sheet.write(name, params.get("settings") or {}, params["output_dir"])}}


def handwriting_font(params):
    _own_folder()
    import handwriting
    settings, folder = params.get("settings") or {}, params["output_dir"]
    paths = [params["inputs"]["image"]["path"], *handwriting.split_paths(settings.get("extra_images"))]
    try:
        out, kind, report = handwriting.make(paths, settings, folder)
    except handwriting.Unreadable as exc:
        raise Refused("input.unreadable", str(exc), "check the path and the file") from exc
    except handwriting.Unsuitable as exc:
        raise Refused("input.unsuitable", str(exc),
                      "print a sheet with font.generate.handwriting-sheet, fill it in with a dark pen and take a sharp "
                      "photo from above that shows the whole page. Turn a scan saved as PDF into pictures with "
                      "document.render.pages") from exc
    listed = os.path.join(folder, "handwriting.json")
    with open(listed, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    font = {"format": kind, **{key: report[key] for key in ("name", "glyphs", "missing", "missing_accents", "touching")}}
    return {"outputs": {"font": {"path": out, "format": kind, "props": font},
                        "report": {"path": listed, "format": "json",
                                   "props": {"characters": len(report["written"] + report["added"])}}}}


CAPABILITIES = {"font.generate.handwriting": handwriting_font, "font.generate.handwriting-sheet": handwriting_sheet,
                "image.vectorize.trace": trace}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in CAPABILITIES:
        raise LookupError(capability)
    return CAPABILITIES[capability](params)


def describe(_params):
    return {"provider": "vtracer", "upstream_version": version("vtracer"),
            "bindings": [f"{name}@1" for name in CAPABILITIES]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}",
                                  "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except Refused as exc:
            response = _error(request_id, exc.code, exc.message, exc.fix)
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"vtracer does not implement {exc}",
                              "check the bindings in machine.yaml")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the input file is a valid image")
        sys.stdout.write(json.dumps(response) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
