"""piexif provider: read, strip, and write metadata on images, audio files, and PDFs."""
import json
import os
import shutil
import sys

import fitz
import mutagen
import piexif
from mutagen.easyid3 import EasyID3
from mutagen.id3 import COMM, TCOP, TIT2, TPE1
from mutagen.wave import RiffFile
from PIL import ExifTags, Image, ImageOps, PngImagePlugin

EasyID3.RegisterTXXXKey("description", "Description")

_IMAGE_EXTS = {"png", "jpg", "jpeg", "webp", "tif", "tiff", "bmp", "gif"}
_AUDIO_EXTS = {"mp3", "flac", "ogg", "m4a", "mp4", "opus", "wav", "aiff"}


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
            if exif_bytes:
                try:
                    raw = piexif.load(exif_bytes)
                    exif_out = {}
                    for ifd in ("0th", "Exif", "GPS", "1st"):
                        table = piexif.TAGS.get(ifd, {})
                        for tag_id, val in raw.get(ifd, {}).items():
                            name = table.get(tag_id, {}).get("name", str(tag_id))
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

    if ext in _AUDIO_EXTS:
        audio = mutagen.File(src, easy=True) or mutagen.File(src)
        info["kind"] = "audio"
        if audio is not None:
            if getattr(audio, "info", None):
                info["duration_sec"] = round(float(getattr(audio.info, "length", 0.0)), 3)
                if hasattr(audio.info, "sample_rate"):
                    info["sample_rate"] = int(audio.info.sample_rate)
            if audio.tags:
                info["tags"] = {str(k): _json_safe(v) for k, v in audio.tags.items()}
        return info

    info["kind"] = "file"
    return info


def _require_single_frame(im):
    if getattr(im, "n_frames", 1) > 1:
        raise ValueError("metadata edits require a single-frame image to avoid losing frames")


def _strip_metadata(src, out_dir, keep_icc, keep_orientation):
    ext = os.path.splitext(src)[1].lower().lstrip(".") or "bin"
    out = os.path.join(out_dir, f"stripped.{ext}")

    if ext in _IMAGE_EXTS:
        with Image.open(src) as im:
            _require_single_frame(im)
            icc = im.info.get("icc_profile") if keep_icc else None
            clean = ImageOps.exif_transpose(im) if keep_orientation else im.copy()
            clean.info = {k: v for k, v in clean.info.items() if k == "transparency"}
            save_kwargs = {}
            if icc:
                save_kwargs["icc_profile"] = icc
            fmt = "JPEG" if ext in ("jpg", "jpeg") else (im.format or "PNG")
            if fmt == "JPEG" and clean.mode not in ("RGB", "L", "CMYK"):
                clean = clean.convert("RGB")
            clean.save(out, format=fmt, **save_kwargs)
            return out, ext, {"width": clean.width, "height": clean.height, "mode": clean.mode}

    if ext == "pdf":
        doc = fitz.open(src)
        try:
            doc.set_metadata({})
            doc.del_xml_metadata()
            pages = len(doc)
            doc.save(out, garbage=3, deflate=True)
        finally:
            doc.close()
        return out, "pdf", {"pages": pages}

    if ext in _AUDIO_EXTS:
        shutil.copyfile(src, out)
        audio = mutagen.File(out)
        if audio is None:
            raise ValueError("unrecognized audio file")
        audio.delete()
        if ext == "wav":
            with open(out, "r+b") as f:
                for chunk in reversed(RiffFile(f).root.subchunks()):
                    if chunk.id == "LIST" and chunk.name == "INFO":
                        chunk.delete()
        return out, ext, {"bytes": os.path.getsize(out)}

    raise ValueError(f"cannot strip metadata from .{ext} files")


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
            if copyright_str:
                meta["keywords"] = copyright_str
            doc.set_metadata(meta)
            pages = len(doc)
            doc.save(out, deflate=True)
        finally:
            doc.close()
        return out, "pdf", {"pages": pages}

    if ext in ("jpg", "jpeg", "webp", "tif", "tiff"):
        with Image.open(src) as im:
            _require_single_frame(im)
            im.load()
            try:
                exif_dict = piexif.load(im.info.get("exif", b"")) if im.info.get("exif") else {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}}
            except Exception:
                exif_dict = {"0th": {}, "Exif": {}, "GPS": {}, "1st": {}}
            if author:
                exif_dict["0th"][piexif.ImageIFD.Artist] = author.encode("utf-8")
            if copyright_str:
                exif_dict["0th"][piexif.ImageIFD.Copyright] = copyright_str.encode("utf-8")
            if description:
                exif_dict["0th"][piexif.ImageIFD.ImageDescription] = description.encode("utf-8")
            if title:
                exif_dict["0th"][piexif.ImageIFD.DocumentName] = title.encode("utf-8")
            exif_bytes = piexif.dump(exif_dict)
            fmt = "JPEG" if ext in ("jpg", "jpeg") else (im.format or "WEBP")
            work = im.convert("RGB") if fmt == "JPEG" and im.mode not in ("RGB", "L") else im
            work.save(out, format=fmt, exif=exif_bytes)
            return out, ext, {"width": work.width, "height": work.height, "mode": work.mode}

    if ext == "png":
        with Image.open(src) as im:
            _require_single_frame(im)
            im.load()
            pnginfo = PngImagePlugin.PngInfo()
            tags = {"Title": title, "Author": author, "Copyright": copyright_str, "Description": description}
            for key, value in (im.text | {k: v for k, v in tags.items() if v}).items():
                pnginfo.add_text(key, value)
            im.save(out, format="PNG", pnginfo=pnginfo)
            return out, "png", {"width": im.width, "height": im.height, "mode": im.mode}

    if ext in _AUDIO_EXTS:
        shutil.copyfile(src, out)
        audio = mutagen.File(out, easy=True)
        if audio is None:
            raise ValueError("unrecognized audio file")
        if ext in ("wav", "aiff"):
            if audio.tags is None:
                audio.add_tags()
            for frame, value in ((TIT2, title), (TPE1, author), (TCOP, copyright_str), (COMM, description)):
                if value:
                    audio.tags.add(frame(encoding=3, text=value))
        else:
            for key, value in (("title", title), ("artist", author), ("copyright", copyright_str), ("description", description)):
                if value:
                    audio[key] = [value]
        audio.save()
        return out, ext, {"bytes": os.path.getsize(out)}

    raise ValueError(f"cannot write metadata to .{ext} files")


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["file"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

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
                res = {"provider": 'piexif', "upstream_version": '1.1.3', "bindings": ['media.metadata.read@1', 'media.metadata.strip@1', 'media.metadata.write@1']}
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
