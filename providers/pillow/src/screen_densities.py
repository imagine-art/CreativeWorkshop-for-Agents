"""One picture at every screen density, never larger than it is."""
import io
import json
import os
import re
import zipfile

from PIL import Image, ImageOps

from image_inputs import _open, _to_8bit

IOS = {"@1x": 1.0, "@2x": 2.0, "@3x": 3.0}
ANDROID = {"mdpi": 1.0, "hdpi": 1.5, "xhdpi": 2.0, "xxhdpi": 3.0, "xxxhdpi": 4.0}
RESERVED = {"abstract", "assert", "boolean", "break", "byte", "case", "catch", "char", "class", "const", "continue",
            "default", "do", "double", "else", "enum", "extends", "final", "finally", "float", "for", "goto", "if",
            "implements", "import", "instanceof", "int", "interface", "long", "native", "new", "package",
            "private", "protected", "public", "return", "short", "static", "strictfp", "super", "switch",
            "synchronized", "this", "throw", "throws", "transient", "try", "void", "volatile", "while"}


def resource_name(name):
    """Android refuses a build over any other kind of name."""
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    if not cleaned:
        return "picture"
    return cleaned if cleaned[0].isalpha() and cleaned not in RESERVED else f"img_{cleaned}"


def _half_up(value):
    return int(value + 0.5)


def screen_densities(path, settings, out_dir):
    picture = _open({"path": path}, require_single_frame=True)
    # RGB samples have already been reduced to eight bits, so two colours can share a key.
    if picture.mode == "RGB" and picture.info.get("depth_loss") and "transparency" in picture.info:
        raise ValueError("a 16-bit RGB transparency key can hide other colours. Export the original as RGBA first")
    profile = picture.info.get("icc_profile")
    picture = _to_8bit(ImageOps.exif_transpose(picture))
    if picture.mode == "CMYK":
        profile = None                  # a print profile does not describe the RGB picture made from it
    picture = picture.convert("RGBA" if picture.has_transparency_data else "RGB")
    width, height = picture.size
    points = int(settings.get("width", 0)) or max(1, width // 4)
    if points > width:
        raise ValueError(f"the picture is {width} pixels wide, too small for {points} points even at 1x. "
                         "Use a larger picture or a smaller width")
    name = resource_name(str(settings.get("name", "picture")))
    platform = settings.get("platform", "both")

    wanted = []
    if platform in ("both", "ios"):
        wanted += [(f"ios/{name}.imageset/{name}{'' if s == '@1x' else s}.png", scale) for s, scale in IOS.items()]
    if platform in ("both", "android"):
        wanted += [(f"android/drawable-{density}/{name}.png", scale) for density, scale in ANDROID.items()]

    made, skipped, pngs = [], [], {}
    for target, scale in wanted:
        size = (_half_up(points * scale), max(1, _half_up(points * scale * height / width)))
        if size[0] > width:             # enlarging would only blur
            skipped.append({"file": target, "width": size[0], "height": size[1]})
            continue
        if size not in pngs:
            if picture.mode == "RGBA":  # weigh colours by how opaque they are, or edges get dark fringes
                small = picture.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")
            else:
                small = picture.resize(size, Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            small.save(buffer, "PNG", optimize=True, **({"icc_profile": profile} if profile else {}))
            pngs[size] = buffer.getvalue()
        made.append({"file": target, "width": size[0], "height": size[1]})

    files = {item["file"]: pngs[(item["width"], item["height"])] for item in made}
    if platform in ("both", "ios"):
        images = [{"idiom": "universal", "scale": s[1:], **({"filename": entry} if f"ios/{name}.imageset/{entry}" in files else {})}
                  for s in IOS for entry in [f"{name}{'' if s == '@1x' else s}.png"]]
        files[f"ios/{name}.imageset/Contents.json"] = json.dumps(
            {"images": images, "info": {"author": "xcode", "version": 1}}, indent=2).encode()
    warnings = [f"{len(skipped)} sizes are larger than the picture and were left out."] if skipped else []
    files["sizes.json"] = json.dumps({"name": name, "width_1x": points, "files": made, "left_out": skipped,
                                      "warnings": warnings}, indent=2).encode()
    out = os.path.join(out_dir, "screen-densities.zip")
    with zipfile.ZipFile(out, "w") as archive:
        for target, data in files.items():
            info = zipfile.ZipInfo(target, date_time=(2020, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return {"path": out, "format": "zip", "props": {"format": "zip", "count": len(made),
                                                    "bytes": os.path.getsize(out), "warnings": warnings}}
