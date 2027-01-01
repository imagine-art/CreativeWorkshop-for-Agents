"""Rename the files of a ZIP after the moment each was taken. The files themselves are copied unchanged."""
import datetime
import io
import json
import os
import re
import shutil
import zipfile
import zlib

from PIL import Image

EXIF_IFD = 0x8769
TAKEN = (0x9003, 0x9004)        # DateTimeOriginal, DateTimeDigitized. Not 0x0132, which editing changes.
MOST_FILES = 20000
MOST_BYTES = 8 * 1024 ** 3
MOST_PICTURE = 200 * 1024 ** 2  # larger files are not opened to look for a date
PICTURES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}
PACKED = PICTURES - {".tif", ".tiff"} | {".heic", ".heif", ".avif", ".gif", ".mp4", ".mov", ".m4v"}
# 20240315_101500, 2024-03-15 at 10.15.00, IMG-20240315-WA0001
IN_NAME = re.compile(r"(?<!\d)((?:19|20)\d\d)([-_.]?)(\d\d)\2(\d\d)"
                     r"(?:(?: at |[-_ T])?(\d{1,2})([-_.h:]?)(\d\d)(?:\6|m)?(\d\d)(?:\d{3})?(?: *([AaPp][Mm])\b)?)?(?!\d)")
FIXED = (2020, 1, 1, 0, 0, 0)


def date_in_name(name):
    """(moment, has a time of day) from a file name, or (None, False)."""
    for found in IN_NAME.finditer(name):
        year, _, month, day, hour, separator, minute, second, period = found.groups()
        try:
            date = datetime.datetime(int(year), int(month), int(day))
        except ValueError:
            continue
        try:
            if period:
                if not 1 <= int(hour) <= 12:
                    return date, False
                hour = int(hour) % 12 + (12 if period.lower() == "pm" else 0)
            elif hour and len(hour) == 1 and not separator:
                return date, False
            return date.replace(hour=int(hour), minute=int(minute), second=int(second)), True
        except (TypeError, ValueError):
            return date, False
    return None, False


def date_in_picture(data):
    """When the camera says the picture was taken, or None."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            details = image.getexif().get_ifd(EXIF_IFD)
    except Exception:           # not a picture Pillow can read: it simply has no camera date
        return None
    for tag in TAKEN:
        text = str(details.get(tag, "")).strip("\x00 ")
        try:
            return datetime.datetime.strptime(text[:19], "%Y:%m:%d %H:%M:%S")
        except ValueError:
            continue
    return None


def _leftover(path):
    parts = path.replace("\\", "/").split("/")
    return "__MACOSX" in parts or parts[-1] in (".DS_Store", "Thumbs.db", "desktop.ini") or parts[-1].startswith("._")


def _read_date(archive, entry, name, settings):
    if os.path.splitext(name)[1].lower() in PICTURES and entry.file_size <= MOST_PICTURE:
        taken = date_in_picture(archive.read(entry))
        if taken:
            moved = taken + datetime.timedelta(hours=float(settings.get("offset_hours", 0)))
            return moved, True, "camera"
    if settings.get("from_name", True):
        moment, timed = date_in_name(name)
        if moment:
            return moment, timed, "name"
    return None, False, None


def _new_name(name, moment, timed, settings):
    if not moment:
        return "undated", name
    stem, ext = os.path.splitext(name)
    stamp = moment.strftime("%Y-%m-%d_%H-%M-%S" if timed else "%Y-%m-%d")
    rest = stem
    if stem == stamp or stem.startswith(stamp + "_"):      # sorted before: do not add the date twice
        rest = stem[len(stamp) + 1:]
    new = f"{stamp}_{rest}{ext}" if rest and settings.get("keep_name", True) else f"{stamp}{ext}"
    pattern = {"none": "", "year": "%Y", "month": "%Y-%m", "day": "%Y-%m-%d"}[settings.get("folders", "month")]
    return moment.strftime(pattern), new


def _free(folder, name, used):
    """A path no other file has, also on computers that do not tell capitals apart."""
    stem, ext = os.path.splitext(name)
    path, number = os.path.join(folder, name).replace(os.sep, "/"), 1
    while path.casefold() in used:
        number += 1
        path = os.path.join(folder, f"{stem}-{number}{ext}").replace(os.sep, "/")
    used.add(path.casefold())
    return path


def sort_by_date(path, settings, out_dir):
    archive_out = os.path.join(out_dir, "sorted.zip")
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [e for e in archive.infolist() if not e.is_dir() and not _leftover(e.filename)]
            if not entries:
                raise ValueError("the ZIP holds no files")
            if len(entries) > MOST_FILES or sum(e.file_size for e in entries) > MOST_BYTES:
                raise ValueError(f"the ZIP holds more than {MOST_FILES} files or 8 GB. Split it up first")
            if any(e.flag_bits & 1 for e in entries):
                raise ValueError("the ZIP is protected with a password. Unpack it and zip the files again without one")
            plan = []
            for entry in entries:
                name = entry.filename.replace("\\", "/").rsplit("/", 1)[-1]    # never a path from the ZIP
                if name in ("", ".", ".."):
                    continue
                moment, timed, source = _read_date(archive, entry, name, settings)
                plan.append((moment, name.casefold(), entry.filename, entry, name, timed, source))
            plan.sort(key=lambda item: (item[0] is None, item[0] or datetime.datetime.min, item[1], item[2]))
            used, files = set(), []
            with zipfile.ZipFile(archive_out, "w") as out:
                for moment, _, original, entry, name, timed, source in plan:
                    target = _free(*_new_name(name, moment, timed, settings), used)
                    stamp = moment.timetuple()[:6] if moment and 1980 <= moment.year <= 2107 else FIXED
                    info = zipfile.ZipInfo(target, date_time=stamp)
                    packed = os.path.splitext(name)[1].lower() in PACKED
                    info.compress_type = zipfile.ZIP_STORED if packed else zipfile.ZIP_DEFLATED
                    info.external_attr = 0o644 << 16
                    with archive.open(entry) as reader, out.open(info, "w", force_zip64=True) as writer:
                        shutil.copyfileobj(reader, writer, 1 << 20)
                    written = None if not moment else moment.isoformat() if timed else moment.date().isoformat()
                    files.append({"from": original, "to": target, "date": written, "source": source})
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise ValueError(f"the ZIP is damaged and cannot be read: {exc}") from exc
    dated = sum(1 for item in files if item["date"])
    totals = {"count": len(files), "dated": dated, "undated": len(files) - dated}
    report = os.path.join(out_dir, "sorted.json")
    with open(report, "w", encoding="utf-8") as stream:
        json.dump({**totals, "files": files}, stream, indent=2, ensure_ascii=False)
    return {"archive": {"path": archive_out, "format": "zip", "props": totals},
            "report": {"path": report, "format": "json", "props": totals}}
