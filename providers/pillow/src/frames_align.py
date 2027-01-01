"""Line up animation frames of different sizes on one shared canvas.

Each frame's visible content is measured from its transparency. One point of that
content, the anchor, is moved to the same place on every output frame, so a
character keeps its feet (or its center) still while the drawings change.
Pixels are only moved by whole pixels and never resampled, so edges keep their
colors and transparency exactly.
"""
import io
import json
import math
import os
import re
import tempfile
import zipfile

from PIL import Image, ImageOps

from image_inputs import _to_8bit

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".tif", ".tiff")
MAX_FRAMES = 2000
MAX_CANVAS_PIXELS = 64_000_000
MAX_TOTAL_PIXELS = 1_000_000_000
ZIP_TIME = (2020, 1, 1, 0, 0, 0)

# Where the anchor sits inside a frame's content box, as fractions across and down.
ANCHOR_FRACTIONS = {
    "bottom-center": (0.5, 1.0),
    "center": (0.5, 0.5),
    "top-center": (0.5, 0.0),
    "left-center": (0.0, 0.5),
    "right-center": (1.0, 0.5),
    "bottom-left": (0.0, 1.0),
    "bottom-right": (1.0, 1.0),
    "top-left": (0.0, 0.0),
    "top-right": (1.0, 0.0),
}


class AlignError(ValueError):
    """A problem with the frames or settings, with advice on how to fix it."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _natural_key(name):
    parts = re.split(r"([0-9]+)", name)
    return ([int(part) if i % 2 else part for i, part in enumerate(parts)], name)


def _round(value):
    """Round half away from zero's positive side consistently (half up), unlike round()."""
    return int(math.floor(value + 0.5))


def _number(value):
    """Report whole numbers as integers and keep fractions to three decimals."""
    rounded = round(float(value), 3)
    return int(rounded) if rounded == int(rounded) else rounded


def load_frames(zip_path):
    """Read the image members of a ZIP in natural name order as 8-bit RGBA pictures."""
    if not zipfile.is_zipfile(zip_path):
        raise AlignError("the frames input is not a ZIP archive",
                         "put the frames in a ZIP file, for example with frame_1.png, frame_2.png")
    frames = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        names = sorted((n for n in archive.namelist()
                        if not n.endswith("/") and n.lower().endswith(IMAGE_EXTENSIONS)
                        and not os.path.basename(n).startswith(".")
                        and not n.startswith("__MACOSX/")), key=_natural_key)
        for name in names:
            data = archive.read(name)
            if data.startswith(b"\0\5\x16\7"):  # Finder data macOS stores beside each picture
                continue
            try:
                with Image.open(io.BytesIO(data)) as image:
                    if getattr(image, "n_frames", 1) > 1 and image.format != "MPO":
                        raise AlignError(f"{name} holds more than one frame or page",
                                         "extract its frames into separate pictures and zip those")
                    profile = image.info.get("icc_profile")
                    image = ImageOps.exif_transpose(image)
                    if image.mode == "I":
                        # 32-bit integer grays are read with the same 0 to 65535 range as 16-bit grays.
                        low, high = image.getextrema()
                        if low < 0 or high > 65535:
                            raise AlignError(f"{name} has gray values outside 0 to 65535",
                                             "convert that frame to an 8-bit or 16-bit PNG")
                        info = dict(image.info)
                        image = image.convert("I;16")
                        image.info.update(info)
                    if profile and (profile[16:20] != b"RGB " or image.mode not in ("P", "RGB", "RGBA")):
                        profile = None   # the output is RGB; a gray or CMYK profile would describe it wrongly
                    if image.mode == "CMYK":
                        rgba = image.convert("RGB").convert("RGBA")
                    else:
                        # Scale 16-bit and float grays to 8-bit and keep any transparent gray value.
                        rgba = _to_8bit(image).convert("RGBA")
            except AlignError:
                raise
            except Exception as exc:
                raise AlignError(f"{name} could not be read as a picture ({type(exc).__name__})",
                                 "replace or remove that file in the ZIP") from exc
            rgba.info.clear()
            frames.append({"name": name, "image": rgba, "profile": profile})
    if not frames:
        raise AlignError("the ZIP archive contains no image frames",
                         "add PNG frames such as frame_1.png to the ZIP")
    if len(frames) > MAX_FRAMES:
        raise AlignError(f"the ZIP holds {len(frames)} frames, more than {MAX_FRAMES}",
                         "split the frames into smaller ZIP archives")
    # Folder names only matter when two frames share a file name.
    if len({os.path.basename(f["name"]) for f in frames}) == len(frames):
        for frame in frames:
            frame["name"] = os.path.basename(frame["name"])
    return frames


def content_box(image, threshold):
    """The bounding box of pixels whose opacity is above the threshold, or None when nothing is visible."""
    alpha = image.getchannel("A")
    if threshold > 0:
        alpha = alpha.point(lambda a: 255 if a > threshold else 0)
    return alpha.getbbox()


def alpha_centroid(image, box, threshold):
    """The opacity-weighted center of the visible pixels, in pixel-edge coordinates."""
    alpha = image.getchannel("A").crop(box)
    data = alpha.tobytes()
    width = box[2] - box[0]
    total = sx = sy = 0
    for index, value in enumerate(data):
        if value > threshold:
            total += value
            sx += value * (index % width)
            sy += value * (index // width)
    if not total:
        return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)
    return (box[0] + sx / total + 0.5, box[1] + sy / total + 0.5)


def feet_center(image, box, threshold, share=0.1):
    """Horizontal center of the lowest part of the content, where a standing character's feet are.

    The content box center moves sideways when an arm or a prop sticks out; the lowest rows do not.
    """
    rows = max(1, int(round((box[3] - box[1]) * share)))
    band = (box[0], box[3] - rows, box[2], box[3])
    alpha = image.getchannel("A").crop(band)
    if threshold > 0:
        alpha = alpha.point(lambda a: 255 if a > threshold else 0)
    feet = alpha.getbbox()
    if feet is None:
        return (box[0] + box[2]) / 2
    return band[0] + (feet[0] + feet[2]) / 2


def frame_anchor(image, box, anchor, fractions, threshold):
    if box is None:
        return None
    if anchor == "centroid":
        return alpha_centroid(image, box, threshold)
    if anchor == "feet":
        return (feet_center(image, box, threshold), float(box[3]))
    fx, fy = fractions
    return (box[0] + fx * (box[2] - box[0]), box[1] + fy * (box[3] - box[1]))


def _settings(settings):
    anchor = str(settings.get("anchor", "feet"))
    if anchor not in ANCHOR_FRACTIONS and anchor not in ("centroid", "custom", "feet"):
        raise AlignError(f"unknown anchor {anchor!r}", "use feet, bottom-center, center, centroid or custom")
    if anchor == "custom":
        fractions = (float(settings.get("anchor_x", 0.5)), float(settings.get("anchor_y", 1.0)))
    else:
        # feet and centroid sit on the bottom edge and in the middle for placing on a fixed canvas
        fractions = ANCHOR_FRACTIONS.get(anchor, (0.5, 1.0) if anchor == "feet" else (0.5, 0.5))
    width = int(settings.get("canvas_width", 0))
    height = int(settings.get("canvas_height", 0))
    if (width == 0) != (height == 0):
        raise AlignError("a fixed canvas needs both canvas_width and canvas_height",
                         "set both sizes, or leave both at 0 to fit the canvas to the frames")
    empty = str(settings.get("empty_frames", "keep"))
    if empty not in ("keep", "error"):
        raise AlignError(f"unknown empty_frames value {empty!r}", "use keep or error")
    return {
        "anchor": anchor,
        "fractions": fractions,
        "threshold": int(settings.get("alpha_threshold", 0)),
        "padding": int(settings.get("padding", 0)),
        "canvas": (width, height) if width else None,
        "trim": bool(settings.get("trim", False)),
        "empty": empty,
    }


def plan_alignment(frames, options):
    """Measure every frame and decide the canvas and where each frame goes."""
    anchor, threshold, pad = options["anchor"], options["threshold"], options["padding"]
    measured = []
    for frame in frames:
        image = frame["image"]
        box = content_box(image, threshold)
        point = frame_anchor(image, box, anchor, options["fractions"], threshold)
        if options["trim"] and box is not None:
            kept = box
        elif options["trim"] and box is None:
            kept = (0, 0, 1, 1)
        else:
            kept = (0, 0, image.width, image.height)
        measured.append({"box": box, "anchor": point, "kept": kept})

    visible = [m for m in measured if m["anchor"] is not None]
    empty_names = [f["name"] for f, m in zip(frames, measured) if m["anchor"] is None]
    if empty_names and options["empty"] == "error":
        raise AlignError("these frames have no visible pixels: " + ", ".join(empty_names[:10]),
                         "remove them, lower alpha_threshold, or set empty_frames to keep")

    # Extent of every kept pixel relative to its frame's anchor. Empty frames have no anchor,
    # so they only count when no frame is visible at all.
    spans = []
    for m in visible:
        ax, ay = m["anchor"]
        left, top, right, bottom = m["kept"]
        spans.append((left - ax, top - ay, right - ax, bottom - ay))
    if not spans:
        for m in measured:
            left, top, right, bottom = m["kept"]
            spans.append((left - right / 2, top - bottom / 2, (right - left) / 2, (bottom - top) / 2))
    min_x = min(s[0] for s in spans)
    min_y = min(s[1] for s in spans)
    max_x = max(s[2] for s in spans)
    max_y = max(s[3] for s in spans)

    if options["canvas"]:
        width, height = options["canvas"]
        fx, fy = options["fractions"]
        target = (pad + fx * (width - 2 * pad), pad + fy * (height - 2 * pad))
        if width - 2 * pad < 1 or height - 2 * pad < 1:
            raise AlignError(f"padding {pad} leaves no room on a {width}x{height} canvas",
                             "use a larger canvas or less padding")
    else:
        width = int(math.ceil(max_x - min_x - 1e-9)) + 2 * pad
        height = int(math.ceil(max_y - min_y - 1e-9)) + 2 * pad
        width, height = max(1, width), max(1, height)
        target = (pad - min_x, pad - min_y)
    if width * height > MAX_CANVAS_PIXELS:
        raise AlignError(f"the shared canvas would be {width}x{height} pixels, which is too large",
                         "use smaller frames or a smaller fixed canvas")

    placements = []
    for frame, m in zip(frames, measured):
        image = frame["image"]
        if m["anchor"] is not None:
            ax, ay = m["anchor"]
        else:
            # An empty frame has nothing to line up; it is centered on the canvas below.
            kept = m["kept"]
            ax, ay = ((kept[0] + kept[2]) / 2, (kept[1] + kept[3]) / 2)
        # The kept part starts at kept[0:2] inside the source, and is pasted at (dx, dy).
        dx = _round(target[0] - ax) + m["kept"][0]
        dy = _round(target[1] - ay) + m["kept"][1]
        if m["anchor"] is None:
            # Without an anchor, center the empty frame on the canvas along each axis.
            # A larger empty frame is centered too, so only its invisible border falls outside.
            kept = m["kept"]
            dx = _round((width - (kept[2] - kept[0])) / 2)
            dy = _round((height - (kept[3] - kept[1])) / 2)
        placements.append({"dx": dx, "dy": dy, **m})

    if options["canvas"]:
        clipped = []
        for frame, p in zip(frames, placements):
            kept = p["kept"]
            x0, y0 = p["dx"], p["dy"]
            x1, y1 = p["dx"] + kept[2] - kept[0], p["dy"] + kept[3] - kept[1]
            if p["box"] is None:
                if not options["trim"] and (x0 < 0 or y0 < 0 or x1 > width or y1 > height):
                    p["cut_border"] = True
                continue
            box = p["box"]
            bx0, by0 = p["dx"] + box[0] - kept[0], p["dy"] + box[1] - kept[1]
            bx1, by1 = p["dx"] + box[2] - kept[0], p["dy"] + box[3] - kept[1]
            if bx0 < 0 or by0 < 0 or bx1 > width or by1 > height:
                clipped.append(frame["name"])
            elif not options["trim"] and (x0 < 0 or y0 < 0 or x1 > width or y1 > height):
                p["cut_border"] = True
        if clipped:
            raise AlignError(
                f"the visible content of {', '.join(clipped[:10])} would be cut off on a {width}x{height} canvas",
                "leave canvas_width and canvas_height at 0 to fit automatically, or allow at least "
                f"{math.ceil(-min_x)} pixels left, {math.ceil(max_x)} right, "
                f"{math.ceil(-min_y)} above and {math.ceil(max_y)} below the anchor")
    return {"size": (width, height), "target": target, "placements": placements, "empty": empty_names}


def place(frame, placement, size, trim):
    """Copy a frame onto the shared canvas at whole-pixel offsets, without resampling."""
    image = frame["image"]
    if trim:
        image = image.crop(placement["kept"])
        if placement["box"] is None:
            image = Image.new("RGBA", image.size, (0, 0, 0, 0))
    canvas = Image.new("RGBA", size, (0, 0, 0, 0))
    # paste copies the RGBA values as they are, including colors under transparent pixels,
    # so soft edges keep exactly the colors they had.
    canvas.paste(image, (placement["dx"], placement["dy"]))
    return canvas


def _box_json(box):
    if box is None:
        return None
    return {"x": box[0], "y": box[1], "width": box[2] - box[0], "height": box[3] - box[1]}


def _write(archive, name, data):
    archive.writestr(zipfile.ZipInfo(name, date_time=ZIP_TIME), data)


def align_frames(zip_path, settings, output_dir):
    options = _settings(settings)
    frames = load_frames(zip_path)
    plan = plan_alignment(frames, options)
    width, height = plan["size"]
    if width * height * len(frames) > MAX_TOTAL_PIXELS:
        raise AlignError(f"{len(frames)} frames of {width}x{height} are too many pixels to write at once",
                         "split the frames into smaller ZIP archives or use a smaller canvas")

    profiles = {f["profile"] for f in frames if f["profile"]}
    profile = profiles.pop() if len(profiles) == 1 else None
    warnings = []
    if len({f["profile"] for f in frames if f["profile"]}) > 1:
        warnings.append("frames carry different color profiles, so the output frames have none")
    if plan["empty"]:
        warnings.append("frames without visible pixels were kept as empty frames: " + ", ".join(plan["empty"][:10]))
    cut = [f["name"] for f, p in zip(frames, plan["placements"]) if p.get("cut_border")]
    if cut:
        warnings.append("transparent borders were cut by the fixed canvas on: " + ", ".join(cut[:10]))

    report_frames = []
    out = os.path.join(output_dir, "aligned.zip")
    with tempfile.TemporaryDirectory(dir=output_dir) as work:
        staged = os.path.join(work, "aligned.zip")
        with zipfile.ZipFile(staged, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for index, (frame, p) in enumerate(zip(frames, plan["placements"])):
                canvas = place(frame, p, (width, height), options["trim"])
                if profile:
                    canvas.info["icc_profile"] = profile
                buffer = io.BytesIO()
                canvas.save(buffer, "PNG")
                name = f"frame_{index + 1:04d}.png"
                _write(archive, name, buffer.getvalue())
                kept = p["kept"]
                report_frames.append({
                    "index": index + 1,
                    "source": frame["name"],
                    "file": name,
                    "source_size": {"width": frame["image"].width, "height": frame["image"].height},
                    "content_box": _box_json(p["box"]),
                    "empty": p["box"] is None,
                    "anchor": None if p["anchor"] is None else {"x": _number(p["anchor"][0]), "y": _number(p["anchor"][1])},
                    "offset": {"x": p["dx"], "y": p["dy"]},
                    "shift": {"x": p["dx"] - kept[0], "y": p["dy"] - kept[1]},
                    "kept_box": _box_json(kept),
                    "placed_content_box": None if p["box"] is None else _box_json(
                        (p["dx"] + p["box"][0] - kept[0], p["dy"] + p["box"][1] - kept[1],
                         p["dx"] + p["box"][2] - kept[0], p["dy"] + p["box"][3] - kept[1])),
                })
            report = {
                "anchor": options["anchor"],
                "anchor_fraction": {"x": options["fractions"][0], "y": options["fractions"][1]},
                "alpha_threshold": options["threshold"],
                "padding": options["padding"],
                "trim": options["trim"],
                "canvas": {"width": width, "height": height, "fixed": options["canvas"] is not None},
                "anchor_point": {"x": _number(plan["target"][0]), "y": _number(plan["target"][1])},
                "frame_count": len(frames),
                "empty_frames": len(plan["empty"]),
                "warnings": warnings,
                "frames": report_frames,
            }
            text = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
            _write(archive, "alignment.json", text.encode("utf-8"))
        os.replace(staged, out)

    report_path = os.path.join(output_dir, "alignment.json")
    with open(report_path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    props = {"format": "zip", "frame_count": len(frames), "width": width, "height": height,
             "anchor": options["anchor"], "bytes": os.path.getsize(out)}
    if warnings:
        props["warnings"] = warnings
    return {
        "aligned": {"path": out, "format": "zip", "props": props},
        "report": {"path": report_path, "format": "json",
                   "props": {"frame_count": len(frames), "width": width, "height": height,
                             "empty_frames": len(plan["empty"])}},
    }
