"""Read image, audio, video and PDF metadata, and edit supported tags."""
import base64
import csv
import heapq
import json
import os
import re
import shutil
import struct
import sys
import tempfile
import zlib
import zipfile

import av
import fitz
import mutagen
import mutagen.apev2
import piexif
from mutagen._vorbis import VComment
from mutagen.aiff import AIFF, AIFFFile
from mutagen.easyid3 import EasyID3
from mutagen.flac import FLAC
from mutagen.id3 import COMM, TALB, TCON, TCOP, TDRC, TENC, TIT2, TPE1, TRCK, TSSE, TXXX
from mutagen.ogg import OggPage
from mutagen.wave import WAVE, RiffFile
from PIL import ExifTags, Image, ImageOps, JpegImagePlugin, PngImagePlugin

EasyID3.RegisterTXXXKey("description", "Description")

_IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp", "gif"}
_AUDIO_EXTS = {"mp3", "flac", "ogg", "m4a", "mp4", "opus", "wav", "aiff"}
_VIDEO_EXTS = {"mp4", "mov", "mkv", "webm", "avi", "m4v", "flv", "ts"}
_METADATA_WRITE_FIELDS = ("title", "author", "copyright", "description")
_METADATA_MANIFEST_FIELDS = {"file", "path", *_METADATA_WRITE_FIELDS}


def _json_safe(val):
    if isinstance(val, bytes):
        try:
            return val.decode("utf-8").rstrip("\x00")
        except Exception:
            return val.hex()[:128]
    if isinstance(val, (tuple, list)):
        return [_json_safe(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (int, float, bool, str)) or val is None:
        return val
    return str(val)


def _container_properties(src):
    # Read local stream headers only. A cover image is not a video track.
    # Keep protocol restrictions on the container. Passing them to codecs too
    # can crash PyAV when the demuxer discovers streams during probing (FLV).
    with open(src, "rb") as f, av.open(f, container_options={"protocol_whitelist": ""}) as media:
        video = next((s for s in media.streams.video if not s.disposition & av.stream.Disposition.attached_pic), None)
        audio = next(iter(media.streams.audio), None)
        if video is None and audio is None:
            raise ValueError("no audio or video track found")
        props = {"kind": "video" if video is not None else "audio", "tags": dict(media.metadata)}
        if media.duration is not None:
            props["duration_sec"] = round(media.duration / av.time_base, 3)
        if video is not None:
            props.update(width=video.width, height=video.height, video_codec=video.codec_context.codec.canonical_name)
            if video.average_rate:
                props["fps"] = float(video.average_rate)
        if audio is not None:
            props.update(sample_rate=audio.sample_rate, audio_codec=audio.codec_context.codec.canonical_name)
        return props


def _media_metadata(src, ext):
    tagged = None
    if ext in _AUDIO_EXTS:
        try:
            tagged = mutagen.File(src, easy=True) or mutagen.File(src)
        except mutagen.MutagenError:
            pass  # Some containers have no tags that Mutagen can read.
    try:
        props = _container_properties(src)
    except av.FFmpegError:
        # An invalid optional chunk can leave the audio header perfectly readable.
        if ext in _VIDEO_EXTS or tagged is None or not tagged.info:
            raise
        props = {"kind": "audio", "tags": {}, "duration_sec": round(tagged.info.length, 3)}
        if hasattr(tagged.info, "sample_rate"):
            props["sample_rate"] = tagged.info.sample_rate
    if tagged is not None and tagged.tags:
        # Keep existing tag keys without returning a second copy under different names.
        props["tags"] = {str(k): _json_safe(v) for k, v in tagged.tags.items()}
    return props


def _read_metadata(src):
    ext = os.path.splitext(src)[1].lower().lstrip(".")
    info = {"format": ext, "size_bytes": os.path.getsize(src), "tags": {}}

    if ext in _IMAGE_EXTS:
        with Image.open(src) as im:
            info["kind"] = "image"
            info["width"], info["height"] = im.size
            info["mode"] = im.mode
            info["has_icc_profile"] = bool(im.info.get("icc_profile"))
            tags = {}
            for k, v in im.info.items():
                if k in ("icc_profile", "exif"):
                    continue
                tags[str(k)] = _json_safe(v)
            exif_bytes = im.info.get("exif")
            # TIFF keeps these tags in the file's own header, not in an EXIF block
            exif_source = exif_bytes or (src if im.format == "TIFF" else None)
            if exif_source:
                try:
                    raw = piexif.load(exif_source)
                    exif_out = {}
                    for ifd in ("0th", "Exif", "GPS", "1st"):
                        table = piexif.TAGS.get(ifd, {})
                        for tag_id, val in raw.get(ifd, {}).items():
                            name = table.get(tag_id, {}).get("name", str(tag_id))
                            if name in ("StripOffsets", "StripByteCounts", "TileOffsets", "TileByteCounts", "ColorMap"):
                                continue  # pixel layout tables, not metadata
                            exif_out[f"{ifd}.{name}"] = _json_safe(val)
                    if exif_out:
                        tags["exif"] = exif_out
                except Exception:
                    raw_exif = im.getexif()
                    if raw_exif:
                        tags["exif"] = {ExifTags.TAGS.get(k, str(k)): _json_safe(v) for k, v in raw_exif.items()}
            info["tags"] = tags
        return info

    if ext == "pdf":
        doc = fitz.open(src)
        try:
            info["kind"] = "document"
            info["pages"] = len(doc)
            info["tags"] = {k: v for k, v in (doc.metadata or {}).items() if v}
        finally:
            doc.close()
        return info

    if ext in _VIDEO_EXTS or ext in _AUDIO_EXTS or ext in ("aac", "wma"):
        info.update(_media_metadata(src, ext))
        return info

    info["kind"] = "file"
    return info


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


def _require_single_frame(im):
    if _several_frames(im):
        raise ValueError("metadata edits require a single-frame image to avoid losing frames")


def _boxes(f, start, end):
    """Yield the kind, header, payload and end of each box in this container."""
    while start < end:
        if end - start < 8:
            raise ValueError("truncated video box")
        f.seek(start)
        size, kind = struct.unpack(">I4s", f.read(8))
        body = start + 8
        if size == 1:
            if end - body < 8:
                raise ValueError("truncated extended video box")
            size, = struct.unpack(">Q", f.read(8))
            body += 8
        stop = end if size == 0 else start + size
        if stop < body or stop > end:
            raise ValueError("this video's structure is damaged, so its metadata cannot be removed safely")
        yield kind, start, body, stop
        start = stop


def _blank(f, start, end):
    f.seek(start)
    while start < end:
        start += f.write(bytes(min(1 << 20, end - start)))


def _table(f, bounds, code, sizes=False):
    """Check a sample table's declared count and read a bounded number of rows at once."""
    start, end = bounds
    start += 4  # version and flags
    header = 8 if sizes else 4
    if end - start < header:
        raise ValueError("incomplete video sample table")
    f.seek(start)
    fixed = struct.unpack(">I", f.read(4))[0] if sizes else 0
    count, = struct.unpack(">I", f.read(4))
    start += header
    row = struct.Struct(">" + code)
    if end - start != (0 if fixed else count * row.size):
        raise ValueError("incorrect video sample table length")

    def rows():
        for i in range(0, count, 4096):
            f.seek(start + i * row.size)
            yield from row.iter_unpack(f.read(min(count - i, 4096) * row.size))

    return fixed, count, rows()


def _chunks(f, tables):
    """Map each track's samples to byte ranges without building per-sample lists."""
    if not {b"stsc", b"stsz"} <= tables.keys() or (b"stco" in tables) == (b"co64" in tables):
        raise ValueError("missing or ambiguous video sample tables")
    key = b"co64" if b"co64" in tables else b"stco"
    _, chunks, offsets = _table(f, tables[key], "Q" if key == b"co64" else "I")
    fixed, count, sizes = _table(f, tables[b"stsz"], "I", sizes=True)
    _, _, runs = _table(f, tables[b"stsc"], "III")
    run = next(runs, None)
    if not run or run[0] != 1 or not chunks:
        raise ValueError("missing first video chunk")
    previous = 0
    for number, (offset,) in enumerate(offsets, start=1):
        if run and run[0] == number:
            _, per_chunk, description = run
            run = next(runs, None)
            if not per_chunk or not description or (run and not number < run[0] <= chunks):
                raise ValueError("invalid video chunk mapping")
        if per_chunk > count or offset < previous:
            raise ValueError("inconsistent video samples")
        count -= per_chunk
        length = fixed * per_chunk if fixed else sum(next(sizes)[0] for _ in range(per_chunk))
        previous = offset + length
        if length:
            yield offset, previous
    if count:
        raise ValueError("incomplete video chunk mapping")


def _check_tracks(f, tracks, media):
    """Before blanking a timed track, make sure no other track uses those bytes."""
    previous = i = 0
    for start, end in heapq.merge(*(_chunks(f, track) for track in tracks)):
        while i < len(media) and start >= media[i][1]:
            i += 1
        if start < previous or i == len(media) or start < media[i][0] or end > media[i][1]:
            raise ValueError("video tracks overlap or point outside the media data")
        previous = end


def _strip_mp4(path):
    """Blank metadata in place. Offsets to the picture and sound stay valid."""
    with open(path, "r+b") as f:
        found, tracks, media = set(), [], []
        containers = {b"moov": b"", b"trak": b"moov", b"mdia": b"trak", b"minf": b"mdia", b"stbl": b"minf"}

        def visit(start, end, parent, track):
            for kind, at, body, stop in _boxes(f, start, end):
                found.add(kind)
                if kind == b"mdat" and not parent:
                    media.append((body, stop))
                elif kind in (b"udta", b"meta") or (kind == b"uuid" and parent in (b"", b"moov", b"trak")):
                    f.seek(at + 4)
                    f.write(b"free")
                    _blank(f, body, stop)
                elif kind in containers:
                    if parent != containers[kind]:
                        raise ValueError("invalid video container structure")
                    if kind == b"trak":
                        tracks.append({})
                        visit(body, stop, kind, tracks[-1])
                    else:
                        visit(body, stop, kind, track)
                elif kind in (b"mvhd", b"tkhd", b"mdhd"):
                    f.seek(body)
                    version = f.read(1)
                    minimum = {b"mvhd": 100, b"tkhd": 84, b"mdhd": 24}[kind]
                    if version not in (b"\0", b"\1") or stop - body < minimum + (12 if version == b"\1" else 0):
                        raise ValueError("incomplete video time header")
                    _blank(f, body + 4, body + (20 if version == b"\1" else 12))
                elif kind == b"hdlr" and parent == b"mdia":
                    if stop - body < 24 or "handler" in track:
                        raise ValueError("invalid video track header")
                    f.seek(body + 8)
                    track["handler"] = f.read(4)
                    _blank(f, body + 24, stop)
                elif kind in (b"stsz", b"stsc", b"stco", b"co64") and parent == b"stbl":
                    if kind in track:
                        raise ValueError("duplicate video sample table")
                    track[kind] = body, stop

        visit(0, f.seek(0, os.SEEK_END), b"", {})
        if b"mvhd" not in found or not tracks or any("handler" not in t for t in tracks):
            raise ValueError("this is not a readable video or audio file")
        data_tracks = [t for t in tracks if t["handler"] in (b"meta", b"mdta")]
        if data_tracks:
            if b"moof" in found or b"mvex" in found:
                raise ValueError("this video records data such as its location in fragments, which cannot be removed; convert it first")
            _check_tracks(f, tracks, media)
            for track in data_tracks:
                for start, end in _chunks(f, track):
                    _blank(f, start, end)


def _bare_jpeg(data):
    """Remove APP1, APP13 and comments, including those between progressive scans."""
    if not data.startswith(b"\xff\xd8"):
        raise ValueError("invalid embedded JPEG")
    out, pos, keep = bytearray(), 2, 0
    while pos < len(data):
        pos = data.find(b"\xff", pos)
        if pos < 0 or pos + 1 == len(data):
            break
        marker = data[pos + 1]
        if marker == 0xff:  # fill
            pos += 1
            continue
        if marker == 0xd9:
            out += data[keep:pos + 2]
            return bytes(out)
        if marker in (0, 1) or 0xd0 <= marker <= 0xd7:  # stuffed data and restart markers
            pos += 2
            continue
        length = int.from_bytes(data[pos + 2:pos + 4], "big")
        end = pos + 2 + length
        if length < 2 or end > len(data):
            break
        if marker in (0xe1, 0xed, 0xfe):
            out += data[keep:pos]
            keep = end
        pos = end
    raise ValueError("incomplete embedded JPEG")


def _clean_pdf_image(image, names):
    """Undo only the wrappers around a JPEG, then restore them and their decode parameters."""
    if not any(n in ("DCTDecode", "DCT") for n in names):
        return
    if names[-1] not in ("DCTDecode", "DCT"):
        raise ValueError("unsupported embedded JPEG filter order")
    data = image.read_raw_bytes()
    wrappers = []
    for name in names[:-1]:
        if name in ("ASCII85Decode", "A85"):
            data = base64.a85decode(data.strip(), adobe=True)
            wrappers.append(lambda b: base64.a85encode(b) + b"~>")
        elif name in ("ASCIIHexDecode", "AHx"):
            data = bytes.fromhex(data.rstrip().removesuffix(b">").decode("ascii"))
            wrappers.append(lambda b: b.hex().encode("ascii") + b">")
        elif name in ("FlateDecode", "Fl"):
            decoder = zlib.decompressobj()
            data = decoder.decompress(data, 128 << 20)
            if not decoder.eof:
                raise ValueError("incomplete or oversized embedded JPEG")
            wrappers.append(zlib.compress)
        else:
            raise ValueError("unsupported embedded JPEG wrapper")
    bare = _bare_jpeg(data)
    if bare != data:
        for wrap in reversed(wrappers):
            bare = wrap(bare)
        image.write(bare, filter=image.Filter, decode_parms=image.get("/DecodeParms"))


def _strip_pdf(src, out):
    """Clear identifying data and keep pictures, annotations and form fields intact."""
    import pikepdf

    def remove(obj, *keys):
        for key in keys:
            if key in obj:
                del obj[key]

    with pikepdf.open(src) as doc:
        remove(doc.trailer, "/Info", "/ID")
        for page in doc.pages:
            # Give inline photos their own stream, including those inside nested forms.
            page.externalize_inline_images(min_size=0, shallow=False)
            for annot in page.obj.get("/Annots", []):
                if annot.get("/Subtype") != "/Widget":  # /T names a form field
                    remove(annot, "/T", "/M", "/CreationDate")
        for obj in doc.objects:
            if isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
                remove(obj, "/Metadata", "/PieceInfo")
                if isinstance(obj, pikepdf.Stream) and obj.get("/Subtype") == "/Image":
                    filters = obj.get("/Filter")
                    if filters is not None:
                        names = list(filters) if isinstance(filters, pikepdf.Array) else [filters]
                        _clean_pdf_image(obj, [str(name).lstrip("/") for name in names])
        doc.save(out, deterministic_id=True)
        return len(doc.pages)


def _strip_metadata(src, out_dir, keep_icc, keep_orientation):
    ext = os.path.splitext(src)[1].lower().lstrip(".") or "bin"
    out = os.path.join(out_dir, f"stripped.{ext}")

    if ext in _IMAGE_EXTS:
        with Image.open(src) as im:
            _require_single_frame(im)
            icc = im.info.get("icc_profile") if keep_icc else None
            # Read this first: Pillow turns a TIFF, and drops its tag, as soon as the pixels load.
            turned = im.getexif().get(ExifTags.Base.Orientation, 1) >= 5 and (keep_orientation or im.format == "TIFF")
            clean = ImageOps.exif_transpose(im) if keep_orientation else im.copy()
            clean.info = {k: v for k, v in clean.info.items() if k == "transparency"}
            save_kwargs = {}
            if icc:
                save_kwargs["icc_profile"] = icc
            if "dpi" in im.info:  # the print size, which identifies nobody
                save_kwargs["dpi"] = im.info["dpi"][::-1] if turned else im.info["dpi"]
            if im.format == "TIFF" and im.info.get("compression") in ("tiff_lzw", "tiff_adobe_deflate", "packbits", "group3", "group4"):
                save_kwargs["compression"] = im.info["compression"]
            # Without these, Pillow re-encodes at its default quality and visibly degrades the image.
            if im.format in ("JPEG", "MPO"):
                save_kwargs["qtables"] = im.quantization
                save_kwargs["subsampling"] = JpegImagePlugin.get_sampling(im)
            elif im.format == "WEBP":
                with open(src, "rb") as f:
                    lossless = b"VP8L" in f.read()
                save_kwargs.update({"lossless": True, "exact": True} if lossless else {"quality": 95})
            fmt = "JPEG" if ext in ("jpg", "jpeg") else (im.format or "PNG")
            if fmt == "JPEG" and clean.mode not in ("RGB", "L", "CMYK"):
                clean = clean.convert("RGB")
            clean.save(out, format=fmt, **save_kwargs)
            return out, ext, {"width": clean.width, "height": clean.height, "mode": clean.mode}

    if ext == "pdf":
        pages = _strip_pdf(src, out)
        return out, "pdf", {"pages": pages}

    if ext in ("mp4", "m4a", "m4v", "mov"):
        with tempfile.TemporaryDirectory(dir=out_dir) as work:
            copy = shutil.copyfile(src, os.path.join(work, "video"))
            _strip_mp4(copy)
            os.replace(copy, out)
        return out, ext, {"bytes": os.path.getsize(out)}

    if ext in _AUDIO_EXTS:
        shutil.copyfile(src, out)
        if ext == "mp3":  # an APE tag can hide an older ID3 tag
            mutagen.apev2.delete(out)
        audio = mutagen.File(out)
        if audio is None:
            raise ValueError("unrecognized audio file")
        audio.delete()
        if getattr(audio, "pictures", None):  # FLAC keeps artwork outside its tags
            audio.clear_pictures()
            audio.save()
        if ext in ("wav", "aiff"):      # besides ID3: who and what recorded it, comments, XMP
            with open(out, "r+b") as f:
                for chunk in reversed((RiffFile if ext == "wav" else AIFFFile)(f).root.subchunks()):
                    if (chunk.id.strip().lower() == "id3"
                            or chunk.id.strip() in ("bext", "iXML", "aXML", "axml", "cart", "_PMX", "NAME", "AUTH", "(c)", "ANNO", "COMT", "APPL")
                            or (chunk.id == "LIST" and chunk.name == "INFO")):
                        chunk.delete()
        return out, ext, {"bytes": os.path.getsize(out)}

    raise ValueError(f"cannot strip metadata from .{ext} files")


def _clear_replaced_text(data, order, first, changed):
    """Erase only the old text. Other tags, thumbnails and pixel strips can share its storage."""
    sizes = {3: 2, 4: 4, 5: 8, 8: 2, 9: 4, 10: 8, 11: 4, 12: 8, 13: 4}
    pending, seen = [first], set()
    protected, replaced = [(0, 8)], []
    while pending:
        start = pending.pop()
        if not start or start in seen:
            continue
        seen.add(start)
        count, = struct.unpack_from(order + "H", data, start)
        end = start + 2 + 12 * count
        pending.append(struct.unpack_from(order + "I", data, end)[0])
        protected.append((start, end + 4))
        image = {}
        for pos in range(start + 2, end, 12):
            tag, kind, items, offset = struct.unpack_from(order + "HHII", data, pos)
            length = items * sizes.get(kind, 1)
            at = offset if length > 4 else pos + 8
            if start == first and tag in changed and kind in (2, 129):
                if length <= 4:
                    data[at:at + 4] = bytes(4)
                elif at < 8 or at + length > len(data) or (at < end + 4 and at + length > first):
                    raise ValueError("invalid EXIF text offset")
                else:
                    replaced.append((at, at + length))
            elif length > 4:
                protected.append((at, at + length))
            # SubIFDs, Exif, GPS, Interoperability and the offset/count pairs below.
            if tag in (330, 34665, 34853, 40965, 273, 279, 324, 325, 513, 514) and kind in (3, 4, 13):
                values = struct.unpack_from(order + str(items) + ("H" if kind == 3 else "I"), data, at)
                if tag in (330, 34665, 34853, 40965):
                    pending.extend(values)
                else:
                    image[tag] = values
        for offsets, lengths in ((273, 279), (324, 325), (513, 514)):
            for at, length in zip(image.get(offsets, ()), image.get(lengths, ())):
                protected.append((at, at + length))
    for start, end in replaced:
        if not any(start < stop and end > begin for begin, stop in protected):
            data[start:end] = bytes(end - start)


def _exif_with_tags(exif, tags):
    """Set text tags in an EXIF block, or in a whole TIFF file, which has the same layout, and keep everything else in it.

    The main tag list is copied to the end with the new tags in it. Nothing else moves or is decoded, so unusual
    value types, unknown tags and camera maker notes stay as they were. Replaced text is blanked.
    """
    if not exif:
        exif = b"II*\0\x08\0\0\0" + bytes(6)
    data = bytearray(exif.removeprefix(b"Exif\0\0"))
    try:
        order = {b"II*\0": "<", b"MM\0*": ">"}[bytes(data[:4])]
        start, = struct.unpack_from(order + "I", data, 4)
        if start < 8:
            raise ValueError("invalid EXIF directory offset")
        count, = struct.unpack_from(order + "H", data, start)
        end = start + 2 + 12 * count
        following = struct.unpack_from(order + "4s", data, end)[0]
        entries = {struct.unpack_from(order + "H", data, pos)[0]: bytes(data[pos:pos + 12])
                   for pos in range(start + 2, end, 12)}
        if len(entries) != count:
            raise ValueError("duplicate EXIF tags")
        if tags.keys() & entries.keys():
            _clear_replaced_text(data, order, start, tags)
    except (KeyError, struct.error) as exc:
        raise ValueError("cannot safely edit this photo's unreadable EXIF data") from exc
    data += bytes(len(data) % 2)
    for tag, text in tags.items():
        value = text.encode("utf-8") + b"\0"
        field = value.ljust(4, b"\0")
        if len(value) > 4:
            field = struct.pack(order + "I", len(data))
            data += value + bytes(len(value) % 2)
        entries[tag] = struct.pack(order + "HHI", tag, 2, len(value)) + field
    listing = struct.pack(order + "H", len(entries)) + b"".join(entries[tag] for tag in sorted(entries)) + following
    if len(entries) == count:
        data[start:end + 4] = listing
        return b"Exif\0\0" + bytes(data)
    struct.pack_into(order + "I", data, 4, len(data))
    return b"Exif\0\0" + bytes(data) + listing


def _jpeg_segments(data):
    """(start, end, marker) of each segment before the compressed pixels of the first picture."""
    at = 2
    while at + 4 <= len(data) and data[at] == 0xFF:
        if data[at + 1] == 0xFF:            # a byte of filling
            at += 1
            continue
        if data[at + 1] == 0xDA:
            return
        end = at + 2 + int.from_bytes(data[at + 2:at + 4], "big")
        yield at, end, data[at + 1]
        at = end


def _keep_later_pictures(data, grown, table_moved):
    """Correct the table of a JPEG that holds several pictures, after its first one became longer or shorter.

    The table (Multi-Picture Format) lists the length of each picture, and where it starts, counted from the table.
    """
    for start, _, marker in _jpeg_segments(data):
        table = start + 8
        if marker != 0xE2 or data[start + 4:table] != b"MPF\0":
            continue
        try:
            order = {b"II*\0": "<", b"MM\0*": ">"}[bytes(data[table:table + 4])]
            listing = table + struct.unpack_from(order + "I", data, table + 4)[0]
            for field in range(struct.unpack_from(order + "H", data, listing)[0]):
                tag, _, length, at = struct.unpack_from(order + "HHII", data, listing + 2 + 12 * field)
                if tag != 0xB002:
                    continue
                for entry in range(table + at, table + at + length, 16):
                    size, offset = struct.unpack_from(order + "II", data, entry + 4)
                    if offset:
                        offset += grown - table_moved
                    else:                   # the first picture is where the file starts
                        size += grown
                    struct.pack_into(order + "II", data, entry + 4, size, offset)
        except (KeyError, struct.error):    # damaged before we came: leave it as it is
            pass
        return


def _write_jpeg_exif(src, out, exif):
    if len(exif) > 65533:
        raise ValueError("this photo's metadata already fills the space a JPEG allows, so nothing can be added to it")
    with open(src, "rb") as f:
        data = f.read()
    segments = list(_jpeg_segments(data))
    # Only in the first picture: another one in the same file can have the very same block.
    old = [(start, end) for start, end, marker in segments if marker == 0xE1 and data[start + 4:start + 10] == b"Exif\0\0"]
    offset = segments[0][1] if segments and segments[0][2] == 0xE0 else 2
    made = bytearray(data[:offset] + b"\xff\xe1" + (len(exif) + 2).to_bytes(2, "big") + exif)
    kept = offset
    for start, end in old:
        made += data[kept:start]
        kept = end
    made += data[kept:]
    table = next((start for start, _, marker in segments if marker == 0xE2 and data[start + 4:start + 8] == b"MPF\0"), None)
    if table is not None:
        moved = len(exif) + 4 - sum(end - start for start, end in old if start < table)
        _keep_later_pictures(made, len(made) - len(data), moved)
    with open(out, "wb") as f:
        f.write(made)


# The tags that WAV and AIFF files have of their own, next to ID3
_OWN_TAGS = {"INAM": TIT2, "IART": TPE1, "ICOP": TCOP, "ICMT": COMM, "IPRD": TALB, "ICRD": TDRC, "IGNR": TCON, "IPRT": TRCK,
             "ITRK": TRCK, "ISFT": TSSE, "ITCH": TENC, "NAME": TIT2, "AUTH": TPE1, "(c)": TCOP, "ANNO": COMM}
_ID3_DATE = re.compile(r"\d{4}(-\d\d(-\d\d([T ]\d\d(:\d\d(:\d\d)?)?)?)?)?", re.ASCII)
_OTHER_NAMES = {"IENG": "engineer", "IKEY": "keywords", "ILNG": "language", "ISBJ": "subject", "ISRC": "source"}


def _info_items(data):
    """The (id, value) pairs of a LIST INFO chunk of a WAV, or None if it is damaged."""
    items, at = [], 4
    while at + 8 <= len(data):
        size = int.from_bytes(data[at + 4:at + 8], "little")
        if at + 8 + size > len(data):
            return None
        items.append((data[at:at + 4], data[at + 8:at + 8 + size]))
        at += 8 + size + size % 2
    return items


def _own_tags(path, wav, new):
    """Put new values in the tags a WAV or AIFF has of its own, so they do not contradict the ID3 tag. Returns all of them."""
    found, left = [], dict(new)
    with open(path, "r+b") as f:
        for chunk in (RiffFile if wav else AIFFFile)(f).root.subchunks():
            if not (chunk.id == "LIST" and chunk.name == "INFO" if wav else chunk.id in _OWN_TAGS):
                continue
            data = chunk.read()
            items = _info_items(data) if wav else [(chunk.id.encode(), data)]
            if not items or len(data) < chunk.data_size:        # damaged, so there is no safe place to write
                continue
            data, changed = b"INFO" if wav else b"", False
            for key, value in items:
                name = key.decode("latin-1").strip()
                frame = _OWN_TAGS.get(name)
                if left.get(frame):
                    value, changed = left[frame].encode() + b"\0" * wav, True
                    if not wav:
                        del left[frame]         # an AIFF can have more notes, which are not this one
                data += value if not wav else key + struct.pack("<I", len(value)) + value + b"\0" * (len(value) % 2)
                text = value.split(b"\0")[0]
                try:
                    text = text.decode("utf-8")
                except UnicodeDecodeError:
                    text = text.decode("cp1252" if wav else "mac_roman", "replace")
                if text.strip():
                    found.append((name, text.strip()))
            if changed:
                chunk.resize(len(data))
                chunk.write(data)
    return found


def _add_own_tags(tags, own, description):
    """Fill missing ID3 fields from native tags without overwriting existing values."""
    # An existing ID3 comment wins unless the caller is replacing it. Keep whole
    # native notes together because a single AIFF annotation can span several lines.
    keep_comment = "COMM::XXX" in tags and not description
    notes = [description] if description else []
    for name, text in own:
        frame = _OWN_TAGS.get(name)
        if frame is COMM:
            if not keep_comment and text not in notes:
                notes.append(text)
            continue
        if frame and (frame is not TDRC or _ID3_DATE.fullmatch(text)):
            made = frame(encoding=3, text=text)
        else:                                   # ID3 would make year 5 of a date such as 05/01/2020
            made = TXXX(encoding=3, desc="date" if frame else _OTHER_NAMES.get(name, name), text=text)
        if made.HashKey not in tags:
            tags.add(made)
    if notes:
        tags.add(COMM(encoding=3, text="\n".join(notes)))


# What comes before the tags, for each kind of sound in an Ogg file
_OGG_START = {"OggVorbis": 7, "OggOpus": 8, "OggTheora": 7, "OggFLAC": 4, "OggSpeex": 0}


class _Kept(str):
    """Text that is written back with the bytes it was read from."""

    def encode(self, *_):
        return self.raw


def _keep_old_text(path, audio):
    """Mutagen replaces the letters of a FLAC, Ogg or Opus tag that are not UTF-8. Keep the tag as it is in the file."""
    if not isinstance(audio.tags, VComment) or not any("\ufffd" in value for _, value in audio.tags):
        return
    data = b""
    with open(path, "rb") as f:
        if isinstance(audio, FLAC):
            head = f.read(10)
            if head[:3] == b"ID3":
                f.seek(10 + sum(byte << shift for byte, shift in zip(head[6:], (21, 14, 7, 0))))
            else:
                f.seek(0)
            f.seek(4, os.SEEK_CUR)
            last = False
            while not last and not data:
                head = f.read(4)
                last, block = head[0] & 128 or len(head) < 4, f.read(int.from_bytes(head[1:], "big"))
                data = block if head[0] & 127 == 4 else b""
        else:
            pages, whole = [], 0
            while whole < 2:                    # the tags are the second packet, often over many pages
                page = OggPage(f)
                if page.serial == audio.info.serial:
                    pages.append(page)
                    whole += len(page.packets) - (not page.complete)
            data = OggPage.to_packets(pages)[1][_OGG_START.get(type(audio).__name__, 0):]
    kept, at = {}, 4 + int.from_bytes(data[:4], "little")
    for _ in range(int.from_bytes(data[at:at + 4], "little")):
        size = int.from_bytes(data[at + 4:at + 8], "little")
        key, _, value = data[at + 8:at + 8 + size].partition(b"=")
        kept.setdefault((key.decode("ascii", "replace").lower(), value.decode("utf-8", "replace")), []).append(value)
        at += 4 + size
    for n, (key, value) in enumerate(audio.tags):
        raw = kept.get((key.lower(), value))
        if raw:
            text = _Kept(value)
            text.raw = raw.pop(0)
            list.__setitem__(audio.tags, n, (key, text))


def _write_metadata(src, out_dir, s):
    ext = os.path.splitext(src)[1].lower().lstrip(".") or "bin"
    out = os.path.join(out_dir, f"tagged.{ext}")
    title = str(s.get("title", "")).strip()
    author = str(s.get("author", "")).strip()
    copyright_str = str(s.get("copyright", "")).strip()
    description = str(s.get("description", "")).strip()

    if ext == "pdf":
        doc = fitz.open(src)
        try:
            meta = dict(doc.metadata or {})
            if title:
                meta["title"] = title
            if author:
                meta["author"] = author
            if description:
                meta["subject"] = description
            known = meta.get("keywords") or ""
            if copyright_str and f", {copyright_str}, " not in f", {known}, ":
                # A PDF has no field for it. The keywords show it, after the ones that are there already.
                meta["keywords"] = f"{known}, {copyright_str}" if known else copyright_str
            doc.set_metadata(meta)
            pages = len(doc)
            doc.save(out, deflate=True)
        finally:
            doc.close()
        return out, "pdf", {"pages": pages}

    if ext in ("jpg", "jpeg", "webp", "tif", "tiff"):
        with Image.open(src) as im:
            if im.format != "MPO":          # all the pictures of such a JPEG are kept
                _require_single_frame(im)
            tags = {piexif.ImageIFD.Artist: author, piexif.ImageIFD.Copyright: copyright_str,
                    piexif.ImageIFD.ImageDescription: description, piexif.ImageIFD.DocumentName: title}
            tags = {k: v for k, v in tags.items() if v}
            with open(src, "rb") as f:
                if im.format == "TIFF" and f.read(4) in (b"II*\0", b"MM\0*"):
                    f.seek(0)
                    data = _exif_with_tags(f.read(), tags).removeprefix(b"Exif\0\0")
                    with open(out, "wb") as dst:
                        dst.write(data)
                    return out, ext, {"width": im.width, "height": im.height, "mode": im.mode}
            exif_bytes = _exif_with_tags(im.info.get("exif", b""), tags)
            if ext in ("jpg", "jpeg"):
                _write_jpeg_exif(src, out, exif_bytes)
            elif ext == "webp":
                piexif.insert(exif_bytes, os.fspath(src), out)
            else:
                # Pillow writes str tags as ASCII with "?" for the rest, so pass UTF-8 bytes
                exif = Image.Exif()
                exif.load(exif_bytes)
                # Some TIFF text tags (e.g. PageName) are absent from the EXIF table.
                if im.format == "TIFF":
                    for tag, value in im.tag_v2.items():
                        if isinstance(value, str) and tag not in exif:
                            exif[tag] = value
                for tag, value in list(exif.items()):
                    if isinstance(value, str):
                        exif[tag] = value.encode("latin-1")
                im.save(out, format="TIFF", exif=exif)
            return out, ext, {"width": im.width, "height": im.height, "mode": im.mode}

    if ext == "png":
        with Image.open(src) as im:
            _require_single_frame(im)
            im.load()
            pnginfo = PngImagePlugin.PngInfo()
            tags = {"Title": title, "Author": author, "Copyright": copyright_str, "Description": description}
            for key, value in (im.text | {k: v for k, v in tags.items() if v}).items():
                pnginfo.add_text(key, value)
            kept = {k: im.info[k] for k in ("exif", "dpi") if k in im.info}  # Pillow does not carry these over
            im.save(out, format="PNG", pnginfo=pnginfo, **kept)
            return out, "png", {"width": im.width, "height": im.height, "mode": im.mode}

    if ext in _AUDIO_EXTS:
        shutil.copyfile(src, out)
        audio = mutagen.File(out, easy=True)
        if audio is None:
            raise ValueError("unrecognized audio file")
        if ext in ("wav", "aiff"):
            new = {TIT2: title, TPE1: author, TCOP: copyright_str, COMM: description}
            own = _own_tags(out, isinstance(audio, WAVE), new) if isinstance(audio, (WAVE, AIFF)) else []
            if audio.tags is None:
                audio.add_tags()
            for frame, value in new.items():
                if value and frame is not COMM:
                    audio.tags.add(frame(encoding=3, text=value))
            _add_own_tags(audio.tags, own, description)
        else:
            _keep_old_text(out, audio)
            for key, value in (("title", title), ("artist", author), ("copyright", copyright_str), ("description", description)):
                if value:
                    audio[key] = [value]
        audio.save()
        return out, ext, {"bytes": os.path.getsize(out)}

    raise ValueError(f"cannot write metadata to .{ext} files")


def _read_metadata_manifest(src):
    ext = os.path.splitext(src)[1].lower()
    if ext == ".json":
        try:
            with open(src, encoding="utf-8-sig") as stream:
                entries = json.load(stream)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON manifest: {exc}") from exc
        if not isinstance(entries, list) or not entries:
            raise ValueError("JSON manifest must be a non-empty array of entries")
        return entries

    if ext == ".csv":
        try:
            with open(src, encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream, strict=True)
                headings = reader.fieldnames
                if not headings:
                    raise ValueError("CSV manifest needs a header row")
                headings = [heading.strip() if heading else "" for heading in headings]
                if any(not heading for heading in headings):
                    raise ValueError("CSV manifest headers cannot be empty")
                if len(set(headings)) != len(headings):
                    raise ValueError("CSV manifest headers must be unique")
                unknown = sorted(set(headings) - _METADATA_MANIFEST_FIELDS)
                if unknown:
                    raise ValueError(f"CSV manifest has unsupported columns: {', '.join(unknown)}")
                if not {"file", "path"} & set(headings):
                    raise ValueError('CSV manifest needs a "file" or "path" column')
                reader.fieldnames = headings
                entries = []
                for row in reader:
                    if row is None:
                        continue
                    if not any(
                            any(cell.strip() for cell in value) if isinstance(value, list)
                            else bool(value and value.strip()) if isinstance(value, str)
                            else False for value in row.values()):
                        continue
                    entries.append({key: value for key, value in row.items() if key is None or value is not None})
        except csv.Error as exc:
            raise ValueError(f"invalid CSV manifest: {exc}") from exc
        if not entries:
            raise ValueError("CSV manifest needs at least one entry")
        return entries

    raise ValueError("manifest must be a .csv or .json file")


def _metadata_manifest_entry(entry, manifest_dir):
    if not isinstance(entry, dict):
        raise ValueError("entry must be an object")
    if None in entry:
        raise ValueError("CSV row has more values than its header")
    unknown = sorted(str(key) for key in entry if key not in _METADATA_MANIFEST_FIELDS)
    if unknown:
        raise ValueError(f"entry has unsupported fields: {', '.join(unknown)}")

    paths = [(key, entry[key]) for key in ("file", "path")
             if key in entry and entry[key] not in (None, "")]
    if len(paths) != 1:
        raise ValueError('entry must contain exactly one non-empty "file" or "path"')
    _, original_path = paths[0]
    if not isinstance(original_path, str) or not original_path.strip():
        raise ValueError('"file" or "path" must be a non-empty string')
    if "\x00" in original_path:
        raise ValueError("file path cannot contain a null character")

    settings = {}
    for field in _METADATA_WRITE_FIELDS:
        if field not in entry:
            continue
        value = entry[field]
        if not isinstance(value, str):
            raise ValueError(f"{field} must be a string")
        if "\x00" in value:
            raise ValueError(f"{field} cannot contain a null character")
        settings[field] = value

    path = os.path.abspath(os.path.join(manifest_dir, original_path))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"file does not exist: {original_path}")
    return original_path, path, settings


def _metadata_original_path(entry):
    if not isinstance(entry, dict):
        return None
    return next((entry[key] for key in ("file", "path")
                 if key in entry and entry[key] not in (None, "")), None)


def _write_metadata_batch(src, out_dir, manifest_path=None):
    entries = _read_metadata_manifest(src)
    manifest_dir = os.path.dirname(os.path.abspath(manifest_path or src))
    archive_path = os.path.join(out_dir, "metadata-updated.zip")
    report_path = os.path.join(out_dir, "metadata-report.json")
    written = []
    results = []

    with tempfile.TemporaryDirectory(dir=out_dir, prefix="metadata-batch-") as work:
        for number, entry in enumerate(entries, 1):
            original_path = _metadata_original_path(entry)
            try:
                original_path, source, settings = _metadata_manifest_entry(entry, manifest_dir)
                entry_dir = os.path.join(work, str(number))
                os.mkdir(entry_dir)
                output, fmt, _ = _write_metadata(source, entry_dir, settings)
                stem = os.path.splitext(os.path.basename(source))[0] or f"asset-{number}"
                member = f"files/{number:04d}-{stem}.{fmt}"
                written.append((member, output))
                results.append({"index": number, "file": original_path, "status": "success",
                                "output_path": member})
            except Exception as exc:
                message = str(exc).strip() or type(exc).__name__
                results.append({"index": number, "file": original_path, "status": "error",
                                "error": message})

        staged_archive = os.path.join(work, "metadata-updated.zip")
        with zipfile.ZipFile(staged_archive, "w") as archive:
            for member, output in written:
                info = zipfile.ZipInfo(member, (2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                with open(output, "rb") as source, archive.open(info, "w") as target:
                    shutil.copyfileobj(source, target)

        succeeded = len(written)
        failed = len(results) - succeeded
        report = {"archive": os.path.basename(archive_path),
                  "summary": {"total": len(results), "succeeded": succeeded, "failed": failed},
                  "entries": results}
        staged_report = os.path.join(work, "metadata-report.json")
        with open(staged_report, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(staged_archive, archive_path)
        os.replace(staged_report, report_path)

    return {"outputs": {
        "archive": {"path": archive_path, "format": "zip",
                    "props": {"files": succeeded, "failed": failed}},
        "report": {"path": report_path, "format": "json",
                   "props": {"total": len(results), "succeeded": succeeded, "failed": failed}},
    }}


def invoke(params):
    cap = params["capability"]
    out_dir = params["output_dir"]

    if cap == "media.metadata.write-batch@1":
        manifest = params["inputs"]["manifest"]
        return _write_metadata_batch(manifest["path"], out_dir, manifest.get("source_path"))

    src = params["inputs"]["file"]["path"]
    s = params.get("settings") or {}

    if cap == "media.metadata.read@1":
        payload = _read_metadata(src)
        out = os.path.join(out_dir, "metadata.json")
        with open(out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        return {"outputs": {"metadata": {"path": out, "format": "json", "props": {"kind": payload.get("kind", "file")}}}}

    if cap == "media.metadata.strip@1":
        out, fmt, props = _strip_metadata(src, out_dir, bool(s.get("keep_icc", True)), bool(s.get("keep_orientation", True)))
        return {"outputs": {"file": {"path": out, "format": fmt, "props": props}}}

    if cap == "media.metadata.write@1":
        out, fmt, props = _write_metadata(src, out_dir, s)
        return {"outputs": {"file": {"path": out, "format": fmt, "props": props}}}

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
                res = {"provider": 'piexif', "upstream_version": '1.1.3', "bindings": ['media.metadata.read@1', 'media.metadata.strip@1', 'media.metadata.write@1', 'media.metadata.write-batch@1']}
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
                   "data": {"code": "piexif.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
