"""Files whose first bytes do not say what is in them: one container for sound and video, one ZIP for many documents."""
import os
import re
import zipfile

AUDIO_GUID = bytes.fromhex("409e69f84d5bcf11a8fd00805f5c442b")
VIDEO_GUID = bytes.fromhex("c0ef19bc4d5bcf11a8fd00805f5c442b")
STREAM_GUID = bytes.fromhex("9107dcb7b7a9cf118ee600c00c205365")
MATROSKA_TRACKS = 0x1654AE6B
PORTABLE = "image/x-portable-"
NETPBM = {"pbm": "bitmap", "pgm": "graymap", "ppm": "pixmap", "pam": "arbitrarymap"}
AC3_RATES = (32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640)


def _ogg(sample):
    """The first pages of an Ogg file introduce every stream in it."""
    kinds, at = set(), 0
    while sample[at:at + 4] == b"OggS" and len(sample) > at + 27 and sample[at + 5] & 2:
        segments = sample[at + 26]
        start = at + 27 + segments
        head = sample[start:start + 8]
        kinds.add("video" if head[1:7] in (b"theora", b"video\0") or head[:4] == b"BBCD" else
                  "opus" if head == b"OpusHead" else "" if head.startswith((b"fishead", b"text", b"CMML")) else "audio")
        at = start + sum(sample[at + 27:start])
    if "video" in kinds:
        return "ogv", "video/ogg", "video"
    if kinds - {""} == {"opus"}:
        return "opus", "audio/ogg", "audio"
    return None


def _ebml(f, end, unknown_ok=False):
    """Every element of a Matroska file up to this place: its name, where its content starts and where it ends."""
    while f.tell() < end:
        numbers = []
        for keep_marker in (True, False):
            first = f.read(1)
            if not first or not first[0]:
                return
            length = 9 - first[0].bit_length()
            data = first + f.read(length - 1)
            value = int.from_bytes(data, "big")
            unknown = value == (1 << 7 * length + 1) - 1
            numbers.append(value if keep_marker else value - (1 << 7 * length))
        start = f.tell()
        stop = end if unknown else min(end, start + numbers[1])
        yield numbers[0], start, stop
        if unknown and not unknown_ok:
            return
        f.seek(stop)


def _matroska(f, size, sample):
    kinds = set()
    f.seek(0)
    for name, start, stop in _ebml(f, size, unknown_ok=True):
        if name != 0x18538067:      # the segment, which holds all the rest
            continue
        f.seek(start)
        for part, tracks, tracks_end in _ebml(f, stop):
            if part != MATROSKA_TRACKS:
                continue
            f.seek(tracks)
            for entry, track, track_end in list(_ebml(f, tracks_end)):
                f.seek(track)
                for field, value, value_end in list(_ebml(f, track_end)) if entry == 0xAE else ():
                    if field == 0x83:
                        f.seek(value)
                        kinds.add(int.from_bytes(f.read(value_end - value), "big"))
            break
        break
    if 2 in kinds and 1 not in kinds:
        webm = b"webm" in sample[:64]
        return ("webm", "audio/webm", "audio") if webm else ("mka", "audio/x-matroska", "audio")
    return None


def _asf(f, size):
    f.seek(16)
    end, kinds = min(size, int.from_bytes(f.read(8), "little")), set()
    at = 30
    while at + 40 <= end:
        f.seek(at)
        head = f.read(40)
        length = int.from_bytes(head[16:24], "little")
        if length < 24:
            break
        if head[:16] == STREAM_GUID:
            kinds.add(head[24:])
        at += length
    return ("wma", "audio/x-ms-wma", "audio") if AUDIO_GUID in kinds and VIDEO_GUID not in kinds else None


def _boxes(f, start, end):
    while start + 8 <= end:
        f.seek(start)
        head = f.read(16)
        length, skip = int.from_bytes(head[:4], "big"), 8
        if length == 1:
            length, skip = int.from_bytes(head[8:16], "big"), 16
        elif not length:
            length = end - start
        if length < skip:
            return
        yield head[4:8], start + skip, min(end, start + length)
        start += length


def _inside(f, start, end, path):
    for name, first, last in _boxes(f, start, end):
        if name == path[0]:
            if len(path) == 1:
                yield first, last
            else:
                yield from _inside(f, first, last, path[1:])


def _mp4(f, size, sample, extension):
    brand = sample[8:12]
    kinds = set()
    for first, _ in _inside(f, 0, size, (b"moov", b"trak", b"mdia", b"hdlr")):
        f.seek(first + 8)
        kinds.add(f.read(4))
    sound = b"soun" in kinds and b"vide" not in kinds
    category = "audio" if sound else "video"
    # QuickTime and phone recordings keep the name of their container, also when they hold only sound.
    if brand == b"qt  " or extension == "mov":
        return "mov", "video/quicktime", category       # no other type is registered for sound alone
    if brand[:3] in (b"3gp", b"3g2"):
        return brand[:3].decode(), category + ("/3gpp" if brand[:3] == b"3gp" else "/3gpp2"), category
    if sound:
        return ("m4b" if brand == b"M4B " else "m4a"), "audio/mp4", "audio"
    if brand in (b"M4V ", b"M4VH", b"M4VP"):
        return "m4v", "video/x-m4v", "video"
    return None


def _zip(path):
    """Word, Excel and others save a ZIP whose parts can come in any order."""
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
    except (zipfile.BadZipFile, OSError, ValueError, NotImplementedError):
        return None
    office = "application/vnd.openxmlformats-officedocument."
    for part, extension, mime, category in (
            ("word/document.xml", "docx", office + "wordprocessingml.document", "application"),
            ("xl/workbook.xml", "xlsx", office + "spreadsheetml.sheet", "application"),
            ("ppt/presentation.xml", "pptx", office + "presentationml.presentation", "application"),
            ("3D/3dmodel.model", "3mf", "model/3mf", "model")):
        if "[Content_Types].xml" in names and part in names:
            return extension, mime, category
    return None


def _tiff(f, sample):
    """Raw photos in the DNG format are TIFF files that name their DNG version."""
    order = "little" if sample[:2] == b"II" else "big"
    if int.from_bytes(sample[2:4], order) != 42:
        return None
    f.seek(int.from_bytes(sample[4:8], order))
    entries = f.read(2 + 12 * int.from_bytes(f.read(2), order))
    tags = {int.from_bytes(entries[at:at + 2], order) for at in range(0, len(entries) - 11, 12)}
    return ("dng", "image/x-adobe-dng", "image") if 50706 in tags else None


def look_inside(path, extension, sample):
    """What a container really holds, or nothing when its name already says it."""
    size = os.path.getsize(path)
    try:
        with open(path, "rb") as f:
            if extension == "ogg":
                return _ogg(sample)
            if extension in ("mkv", "webm"):
                return _matroska(f, size, sample)
            if extension == "wmv":
                return _asf(f, size)
            if extension in ("mp4", "mov", "m4v", "3gp"):
                return _mp4(f, size, sample, extension)
            if extension == "zip":
                return _zip(path)
            if extension == "tif":
                return _tiff(f, sample)
    except (IndexError, OverflowError, OSError, ValueError):
        pass        # a damaged file is still named by its first bytes
    return None


def _ac3(sample):
    """Two frames in a row. The start of one frame alone is only two bytes."""
    if sample[:2] != b"\x0b\x77" or len(sample) < 6 or sample[5] >> 3 > 8:
        return False
    rate, code = sample[4] >> 6, sample[4] & 63
    if rate > 2 or code >> 1 >= len(AC3_RATES):
        return False
    kilobits = AC3_RATES[code >> 1]
    words = (2 * kilobits, 96000 * kilobits // 44100 + (code & 1), 3 * kilobits)[rate]
    return sample[2 * words:2 * words + 2] in (b"\x0b\x77", b"")


def plain_picture(sample, size):
    """The Netpbm pictures that are written out as numbers, which makes them text. Ordinary text can start with P1 to
    P3 as well, so everything after that has to be a number, and there must be enough of them for the picture."""
    kind = re.match(rb"P([123])\s", sample)
    if not kind:
        return None
    numbers = re.sub(rb"#[^\r\n]*", b" ", sample[2:]).split()
    if not all(map(bytes.isdigit, numbers)):
        return None
    head = 2 if kind[1] == b"1" else 3
    if len(numbers) < head or not all(0 < int(number[:20]) for number in numbers[:head]):
        return None
    count = int(numbers[0][:20]) * int(numbers[1][:20]) * (3 if kind[1] == b"3" else 1)
    # The dots of a bitmap need no space between them.
    there = sum(map(len, numbers[head:])) if kind[1] == b"1" else len(numbers) - head
    if kind[1] == b"1" and set(b"".join(numbers[head:])) - set(b"01") or there < count and size <= len(sample):
        return None
    if kind[1] != b"1":
        most = int(numbers[2][:20])
        if most > 65535 or any(int(number[:20]) > most for number in numbers[head:head + count]):
            return None
    extension = {b"1": "pbm", b"2": "pgm", b"3": "ppm"}[kind[1]]
    return extension, PORTABLE + NETPBM[extension], "image"


def other_signature(path, sample):
    """Common files the signature library does not know."""
    if sample[:4] == b"v/1\x01":
        return "exr", "image/x-exr", "image"
    if re.match(rb"#\?(RADIANCE|RGBE)\r?\n", sample):
        return "hdr", "image/vnd.radiance", "image"
    if sample[:4] == b"qoif":
        return "qoi", "image/qoi", "image"
    kind = re.match(rb"P([4-7])\s(?:\s|#[^\n]*\n)*(?:\d+\s+\d+\s|WIDTH\s)", sample)
    if kind:
        extension = {b"4": "pbm", b"5": "pgm", b"7": "pam"}.get(kind[1], "ppm")
        return extension, PORTABLE + NETPBM[extension], "image"
    if sample[:4] == b".snd":
        return "au", "audio/basic", "audio"
    if sample[:4] == b"caff":
        return "caf", "audio/x-caf", "audio"
    if _ac3(sample):
        return "ac3", "audio/ac3", "audio"
    for start, step in ((0, 188), (4, 192)):        # broadcasts, and the same with a clock before every packet
        packets = sample[start:start + step * 5:step]
        if len(packets) > 2 and set(packets) == {0x47}:
            return ("ts" if step == 188 else "m2ts"), "video/mp2t", "video"
    if b"\x06\x0e\x2b\x34\x02\x05\x01\x01\x0d\x01\x02\x01\x01\x02" in sample:
        return "mxf", "application/mxf", "video"
    if sample[36:40] == b"acsp":
        return "icc", "application/vnd.iccprofile", "data"
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - 18))
        if f.read() == b"TRUEVISION-XFILE.\0":
            return "tga", "image/x-tga", "image"
    return None
