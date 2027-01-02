"""Takes the photos out of a ZIP file, turns them upright and makes them equally large."""
import io
import os
import re
import zipfile

from PIL import Image, ImageOps

FEWEST, MOST = 5, 100
KINDS = ("JPEG", "PNG", "WEBP", "TIFF", "BMP")
DIAGONAL = 43.27        # of a 35 mm film picture, in millimetres
MOST_PIXELS = 250_000_000
MOST_BYTES = 500_000_000


class Stop(Exception):
    """These photos do not give a model; say why and what to do."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _in_order(name):
    """2.jpg comes before 10.jpg."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", name.casefold())]


def _is_heic(head):
    return head[4:8] == b"ftyp" and head[8:12] in (b"heic", b"heix", b"hevc", b"mif1", b"msf1", b"heim", b"heis")


def _lens(image):
    """The phone or camera and how far it zoomed in: photos with the same answer can share one description of the lens."""
    data = image.getexif()
    more = data.get_ifd(0x8769)

    def number(tag):
        try:
            value = float(more.get(tag) or 0)
        except (TypeError, ValueError, ZeroDivisionError):
            return 0.0
        return value if 0 < value < 10000 else 0.0

    film, real = number(0xA405), number(0x920A)
    return (str(data.get(0x010F, "")), str(data.get(0x0110, "")), film, real), film


def read(path, folder, size):
    """Writes upright JPEG files of at most this size. Returns {file name: name in the ZIP}, the groups that share a lens as
    (file names, focal length in pixels or None), and warnings."""
    try:
        archive = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError):
        raise Stop("photos.not-a-zip", "this is not a ZIP file", "put all photos into one ZIP file and give that") from None
    warnings, apple, damaged, good = [], 0, [], []
    with archive:
        for entry in archive.infolist():
            base = entry.filename.replace("\\", "/").rsplit("/", 1)[-1]
            if entry.is_dir() or base.startswith(".") or entry.filename.startswith("__MACOSX/"):
                continue
            if entry.flag_bits & 1:
                raise Stop("photos.locked", "this ZIP file is protected with a password", "make a ZIP file without a password")
            try:
                with archive.open(entry) as stream:
                    head = stream.read(32)
                if _is_heic(head):
                    apple += 1
                    continue
                with archive.open(entry) as stream, Image.open(stream, formats=KINDS) as image:
                    if image.width * image.height > MOST_PIXELS or entry.file_size > MOST_BYTES:
                        raise Stop("photos.too-large", f"{base} has {image.width} x {image.height} pixels, which is more than can be read",
                                   "make it smaller first; 12 megapixels are plenty")
                good.append(entry)
            except (OSError, ValueError, SyntaxError, zipfile.BadZipFile, NotImplementedError, RuntimeError, EOFError):
                if base.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff", ".bmp")):
                    damaged.append(base)
        if apple:
            how = "On an iPhone choose Settings, Camera, Formats, Most Compatible before taking them, or export the photos as JPEG."
            if len(good) < FEWEST:
                raise Stop("photos.heic", f"{apple} photos are HEIC files, which cannot be read here", how)
            warnings.append(f"{apple} HEIC photos were left out, because they cannot be read here. {how}")
        good.sort(key=lambda entry: _in_order(entry.filename))
        if len(good) > MOST:
            warnings.append(f"Only {MOST} of the {len(good)} photos were used, evenly picked, because more take very long and add little.")
            good = [good[round(number * (len(good) - 1) / (MOST - 1))] for number in range(MOST)]
        names, groups = {}, {}
        for entry in good:
            base = entry.filename.replace("\\", "/").rsplit("/", 1)[-1]
            try:
                with Image.open(io.BytesIO(archive.read(entry)), formats=KINDS) as image:
                    key, film = _lens(image)
                    image.draft("RGB", (size, size))        # a large JPEG can be read smaller, which is much faster
                    upright = ImageOps.exif_transpose(image)
                    upright = _opaque(upright)
            except (OSError, ValueError, SyntaxError, zipfile.BadZipFile, NotImplementedError, EOFError):
                damaged.append(base)
                continue
            if max(upright.size) > size:
                upright.thumbnail((size, size), Image.Resampling.LANCZOS)
            if min(upright.size) < 100:
                damaged.append(base)
                continue
            name = f"{len(names) + 1:04d}.jpg"
            upright.save(os.path.join(folder, name), quality=95, subsampling=0)
            names[name] = entry.filename
            across = (upright.width ** 2 + upright.height ** 2) ** 0.5
            groups.setdefault((*key, upright.size), ([], film * across / DIAGONAL if film else None))[0].append(name)
    if damaged:
        warnings.append(f"{len(damaged)} files could not be read as photos: {_some(damaged)}.")
    if len(names) < FEWEST:
        raise Stop("photos.too-few", f"there are only {len(names)} photos in this file, and at least {FEWEST} are needed",
                   "walk around the thing once and take 20 to 40 photos, so that each one shows much of what the one before shows")
    return names, list(groups.values()), warnings


def _some(names):
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def _opaque(image):
    """Colours only. See-through parts become gray, a plain colour in which nothing is found."""
    if image.mode.startswith("I;16") or image.mode == "I":
        image = image.convert("I").point(lambda value: value / 257).convert("L")
    if image.has_transparency_data:
        image = image.convert("RGBA")
        under = Image.new("RGBA", image.size, (128, 128, 128, 255))
        under.alpha_composite(image)
        image = under
    return image.convert("RGB")
