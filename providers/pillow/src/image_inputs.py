"""Image loading, bit depth and built-in font checks shared by the Pillow tools."""
import io
import math
import os
import sys
import unicodedata
from array import array
from contextlib import contextmanager

from PIL import ExifTags, Image, ImageCms, ImageFont

NOTO_SANS = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "NotoSans.ttf")


def _resolution(image):
    """The pixels per inch across and down of a picture as it is shown, or None when the file does not say.

    Ask before the pixels load: Pillow turns a TIFF then, and drops the tag that says so.
    """
    try:
        across, down = (float(n) for n in image.info["dpi"])
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    if not (1 < across < 65536 and 1 < down < 65536):       # 0 or 1 stands for "unknown" in many files
        return None
    return (down, across) if image.getexif().get(ExifTags.Base.Orientation, 1) in (5, 6, 7, 8) else (across, down)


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


@contextmanager
def _reading(path):
    """Image.open through an open file. Given a path, Pillow 13.0 maps an uncompressed TIFF into memory and scrambles
    one that is turned on its side (python-pillow/Pillow#10220). Fixed in Pillow 13.1."""
    with open(path, "rb") as file, Image.open(file) as image:
        yield image


def _open(ref, *, require_single_frame=False):
    with _reading(ref["path"]) as im:
        if require_single_frame and _several_frames(im):
            raise ValueError("This operation requires a single-frame image to avoid losing pages, frames or views")
        fmt = "JPEG" if im.format == "MPO" else im.format          # what is kept of it is an ordinary JPEG
        info = dict(im.info)
        # After loading, Pillow exposes 16-bit color PNGs and TIFFs as ordinary 8-bit RGB(A).
        stored = [tile.args if isinstance(tile.args, str) else tile.args[0] if tile.args else "" for tile in im.tile]
        info["depth_loss"] = fmt in ("PNG", "TIFF") and im.mode != "I" and not im.mode.startswith("I;16") and any(
            isinstance(kind, str) and ";16" in kind for kind in stored)
        info["resolution"] = _resolution(im)
        im.load()
        copied = im.copy()
        copied.format = fmt
        copied.info.update(info)
        return copied


# The range of float pictures: 0 is black and 1 is white. Resampling and sharpening overshoot a little, and highlights
# reach up to one stop above white. Both are clipped. Anything further out is in another unit, such as meters or
# 0 to 255. The file does not say which, and a guess would let a single pixel change the brightness of all others.
FLOAT_LOWEST, FLOAT_HIGHEST = -0.125, 2.0


def _float_to_16bit(image):
    """Turn 32-bit float grays, which PNG and most operations cannot handle, into 16-bit ones."""
    # Not from the extrema: they skip samples that are not a number. One of those is enough to spoil the sum.
    if not math.isfinite(sum(array("f", image.tobytes()))):
        raise ValueError("some float values in this picture are not numbers, so they have no brightness. "
                         "Replace them before editing it")
    low, high = image.getextrema()
    if low < FLOAT_LOWEST or high > FLOAT_HIGHEST:
        raise ValueError(f"this picture's float values run from {low:g} to {high:g}, but black is 0 and white is 1. "
                         "Save it with values from 0 to 1, or as a 16-bit TIFF")
    return image.point(lambda value: value * 65535 + 0.5).convert("I").convert("I;16")


def _int_to_16bit(image):
    """Turn 32-bit whole-number grays, which PNG and most operations cannot handle, into 16-bit ones."""
    low, high = image.getextrema()
    if low < 0 or high > 65535:
        raise ValueError(f"Grayscale values from {low} to {high} fall outside 0 to 65535. "
                         "Use TIFF output to keep the original integer samples.")
    return image.convert("I;16")


def _plain_16bit(image):
    """16-bit grays in the one byte order that Pillow resamples and writes as PNG. A TIFF from a scanner or a Mac
    often has the other order, and Pillow then reads each sample backwards, also in its own conversion."""
    if image.mode in ("I;16B", "I;16N"):
        plain = image.convert("I").convert("I;16")
        plain.info.update(image.info)
        plain.format = image.format
        return plain
    return image


def _to_8bit(image):
    """Scale 16-bit grays to 8-bit; Pillow's own convert() clips them to white."""
    if image.mode == "F":
        image = _float_to_16bit(image)
    elif image.mode == "I":
        image = _int_to_16bit(image)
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


def _convert_to_srgb_losslessly(img):
    """Convert embedded CMYK or wide-gamut ICC profiles to sRGB so colors stay true after stripping ICC."""
    icc_bytes = img.info.get("icc_profile")
    if icc_bytes:
        try:
            src_profile = ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))
            srgb_profile = ImageCms.createProfile("sRGB")
            return ImageCms.profileToProfile(img, src_profile, srgb_profile, outputMode="RGB")
        except Exception:
            pass
    return img


def _optimize_color_mode_losslessly(img):
    """Normalize color mode to sRGB RGB/RGBA and drop fully opaque redundant alpha channels."""
    alpha = None
    if img.mode == "I;16" and "transparency" in img.info:
        opacity = [255] * 65536
        opacity[img.info["transparency"]] = 0
        alpha = img.convert("I").point(opacity, mode="L")
        img = img.convert("L")
        img.info.pop("transparency", None)
    elif img.has_transparency_data:
        if img.mode not in ("LA", "RGBA"):
            img = img.convert("LA" if img.mode in ("1", "L") else "RGBA")
        alpha = img.getchannel("A")
        img = img.getchannel("L") if img.mode == "LA" else img.convert("RGB")
    elif img.mode == "P":
        img = img.convert("RGB")
    img = _convert_to_srgb_losslessly(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    if alpha is not None and alpha.getextrema()[0] < 255:
        img.putalpha(alpha)
    return img


def _missing(font, text):
    """The characters that this font lacks. Pillow draws a crossed box for them."""
    def drawn(char):
        mask = font.getmask(char)
        return mask.size, bytes(mask)

    box = drawn("\uffff")
    return [c for c in dict.fromkeys(text) if c != "\n" and drawn(c) == box]


def _text_font(size, text):
    """Pillow's own font, or Noto Sans for text with a letter that it lacks, such as an accent."""
    font = ImageFont.load_default(size=size)
    if _missing(font, text):
        font = ImageFont.truetype(NOTO_SANS, size)
        # It has Hindi letters too, but Pillow cannot join them here.
        missing = _missing(font, text) + [c for c in dict.fromkeys(text) if "DEVANAGARI" in unicodedata.name(c, "")]
        if missing:
            raise ValueError(f"the built-in fonts cannot draw these characters: {''.join(missing)[:20]!r}. "
                             "Use Latin, Greek or Cyrillic letters, digits and basic punctuation")
    return font
