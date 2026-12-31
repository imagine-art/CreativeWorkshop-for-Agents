"""Group the photos of a ZIP that show the same thing, also after resizing, saving again or a change of format."""
import hashlib
import io
import lzma
import os
import shutil
import zipfile
import zlib

import imagehash
import numpy as np
from PIL import Image

NAMES = (".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif", ".avif")
COLORS = 24         # average difference of the small copies, out of 255: one shirt in red and in blue is two pictures


# Read raster images directly. Ignore documents such as EPS that could start an external renderer.
PHOTO_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "TIFF", "WEBP", "AVIF", "JPEG2000", "PPM", "TGA")


# What reading a file from a ZIP and opening it can fail with when it is damaged, encrypted or no picture.
UNREADABLE = (OSError, ValueError, SyntaxError, RuntimeError, EOFError, zlib.error, lzma.LZMAError, zipfile.BadZipFile,
              Image.DecompressionBombError)


def is_photo(image):
    """One still picture of a size that can be handled."""
    return image.width * image.height <= 50_000_000 and not _several_frames(image)


def _several_frames(image):
    """Whether using only the first picture would lose a frame, a page or a view.

    Many phones add previews and depth maps to a JPEG, which Pillow then calls an MPO. So it does the two views of a
    stereo photo. An extra picture only belongs to the photo if the file calls it a preview, or says nothing about it
    and it is smaller on both sides.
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
            kind = kinds[n] if n < len(kinds) else "Unknown"
            smaller = image.width < width and image.height < height
            if not (kind.startswith("Large Thumbnail") or kind == "Undefined" and smaller):
                return True
        return False
    finally:
        image.seek(0)


def entries(archive):
    files = [item for item in archive.infolist() if not item.is_dir()]
    if len(files) > 2000 or sum(item.file_size for item in files) > 2 * 1024 ** 3:
        raise ValueError("split the collection into ZIPs of at most 2,000 files and 2 GiB uncompressed")
    names = {item.filename.replace("\\", "/") for item in files}
    if len(names) != len(files):
        raise ValueError("give each photo a unique path inside the ZIP")
    return files


def _photos(archive):
    """Skip hidden system entries. Refuse unsafe paths before copying names into a new ZIP."""
    seen = set()
    for item in entries(archive):
        name = item.filename.replace("\\", "/")
        parts = name.split("/")
        if any(part in ("", ".", "..") or ":" in part for part in parts):
            raise ValueError("the ZIP contains an unsafe path. Use only relative photo names")
        if "__MACOSX" in parts or any(part.startswith(".") for part in parts):
            continue
        if name.casefold() in seen:
            raise ValueError("give each photo a unique path, including on case-insensitive systems")
        seen.add(name.casefold())
        yield item, name


def _look(data, prepare):
    """What is needed to compare a picture: its size, shape of light and dark, and colours."""
    with Image.open(io.BytesIO(data), formats=PHOTO_FORMATS) as image:
        if not is_photo(image):
            raise ValueError("expected a still image up to 50 megapixels")
        image = prepare(image)
        prints = (int(str(imagehash.phash(image)), 16) << 64) | int(str(imagehash.dhash(image)), 16)
        colors = np.asarray(image.convert("RGB").resize((8, 8), Image.Resampling.BOX), np.int16)
        return image.size, prints, colors


def find(source, settings, out_dir, prepare):
    limit = {"strict": 6, "normal": 14, "loose": 24}[str(settings.get("likeness", "normal"))]      # of 128 bits
    photos, skipped = [], []
    with zipfile.ZipFile(source) as archive:
        for item, name in _photos(archive):
            if not name.lower().endswith(NAMES):
                skipped.append({"file": name, "reason": "not a picture"})
                continue
            if item.flag_bits & 1 or item.file_size > 100 * 1024 ** 2:
                skipped.append({"file": name, "reason": "encrypted or above 100 MiB"})
                continue
            try:
                data = archive.read(item)
                size, prints, colors = _look(data, prepare)
            except UNREADABLE:
                skipped.append({"file": name, "reason": "cannot be read"})
                continue
            photos.append({"file": name, "width": size[0], "height": size[1], "bytes": len(data), "item": item,
                           "sum": hashlib.sha256(data).digest(), "prints": prints, "colors": colors})
        if not photos:
            raise ValueError("the ZIP holds no pictures that can be read")
        # The best copy leads its group: most pixels, then the biggest file, then the first name. Everything is
        # compared with the leader only, so a row of slightly different photos does not melt into one group.
        photos.sort(key=lambda p: (-p["width"] * p["height"], -p["bytes"], p["file"]))
        groups = []
        for photo in photos:
            for group in groups:
                best = group[0]
                same = photo["sum"] == best["sum"]
                shape = photo["width"] * best["height"] / (photo["height"] * best["width"])
                if same or (0.97 < shape < 1.03
                            and (photo["prints"] ^ best["prints"]).bit_count() <= limit
                            and np.abs(photo["colors"] - best["colors"]).mean() <= COLORS):
                    group.append(photo)
                    break
            else:
                groups.append([photo])
        keep = sorted((group[0] for group in groups), key=lambda p: p["file"])
        unique = os.path.join(out_dir, "unique.zip")
        with zipfile.ZipFile(unique, "w", zipfile.ZIP_STORED) as made:
            for photo in keep:
                with archive.open(photo["item"]) as source_file, made.open(zipfile.ZipInfo(photo["file"]), "w") as target:
                    shutil.copyfileobj(source_file, target)

    def entry(photo, best):
        exact = photo["sum"] == best["sum"]
        return {**{key: photo[key] for key in ("file", "width", "height", "bytes")}, "exact": exact}

    listed = [{"keep": group[0]["file"], "copies": [entry(photo, group[0]) for photo in group[1:]]}
              for group in sorted(groups, key=lambda g: g[0]["file"]) if len(group) > 1]
    copies = [photo for group in groups for photo in group[1:]]
    report = {"photos": len(photos), "unique": len(groups), "copies": len(copies),
              "bytes_saved": sum(photo["bytes"] for photo in copies), "groups": listed, "skipped": skipped}
    return report, unique
