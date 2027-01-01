"""store@1: content-addressed files on local disk, and the step cache."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
from contextlib import contextmanager

# Endings that name the same format as another one, matching the interface and registry spellings.
FORMAT_ALIASES = {"jpg": "jpeg", "tif": "tiff", "apng": "png", "m4v": "mp4", "aif": "aiff",
                  "htm": "html", "markdown": "md", "ssa": "ass", "icm": "icc"}

# Recorded format names accepted for each content signature we can identify from the header.
# Container families keep legitimate formats together where the header cannot reliably tell
# them apart: TIFF raw camera formats, ISO BMFF media, Ogg/Opus, and Matroska/WebM. ZIP-based
# formats are refined by their entry names where standard conventions identify them.
FORMAT_FAMILIES = {
    "png": {"png"},
    "jpeg": {"jpeg"},
    "gif": {"gif"},
    "webp": {"webp"},
    "bmp": {"bmp"},
    "tiff": {"tiff", "dng", "cr2", "cr3", "crw", "nef", "nrw", "arw", "sr2", "raf", "orf",
             "rw2", "rwl", "pef", "srw", "dcr", "kdc"},
    "ico": {"ico"},
    "psd": {"psd"},
    "pdf": {"pdf", "ai"},
    "zip": {"zip"},
    "docx": {"docx", "zip"},
    "xlsx": {"xlsx", "zip"},
    "pptx": {"pptx", "zip"},
    "odt": {"odt", "zip"},
    "epub": {"epub", "zip"},
    "3mf": {"3mf", "zip"},
    "rig": {"rig", "zip"},
    "glb": {"glb"},
    "flac": {"flac"},
    "ogg": {"ogg", "opus"},
    "matroska": {"mkv", "webm"},
    "aiff": {"aiff"},
    "flv": {"flv"},
    "wma": {"wma"},
    "wav": {"wav"},
    "avi": {"avi"},
    "isobmff": {"mp4", "mov", "m4a", "m4v", "avif", "heic", "cr3", "3gp"},
    "mp3": {"mp3"},
    "aac": {"aac"},
    "ttf": {"ttf"},
    "otf": {"otf"},
    "woff": {"woff"},
    "woff2": {"woff2"},
    "ttc": {"ttc"},
    "icc": {"icc"},
    "svg": {"svg"},
    "html": {"html"},
    "json": {"json", "gltf", "palette", "lottie"},
}

SAMPLE_BYTES = 65536
CACHE_FIX = ("remove the damaged cache entry, or restore the object in the store. "
             "It was not regenerated automatically because that could run a provider again.")


class Store:
    def __init__(self, state_dir):
        self.objects = os.path.join(state_dir, "store", "objects")
        self.cache = os.path.join(state_dir, "store", "cache")
        self.work = os.path.join(state_dir, "work")
        for path in (self.objects, self.cache, self.work):
            os.makedirs(path, exist_ok=True)

    def put(self, path, type, props=None):
        digest = _sha256(path)
        fmt = os.path.splitext(path)[1].lstrip(".").lower() or "bin"
        fmt = "jpeg" if fmt == "jpg" else fmt
        folder = os.path.join(self.objects, digest[:2])
        target = os.path.join(folder, f"{digest}.{fmt}")
        if os.path.exists(target):
            # Dedup hit: verify the existing object's digest before reusing it, so a corrupted
            # object is never silently served in place of the requested content.
            actual = _sha256_file(target)
            if actual == digest:
                return {"hash": f"sha256:{digest}", "type": type, "format": fmt, "path": target,
                        "props": props or {}}
            # The existing object is corrupted or unreadable: rewrite it from source.
            # _staged replaces atomically, so readers never see a partial object.
        os.makedirs(folder, exist_ok=True)
        with _staged(target) as tmp:
            shutil.copyfile(path, tmp)
            # Verify the exact bytes being published match the expected digest,
            # so put never publishes bytes different from the ones it hashed.
            actual = _sha256_file(tmp)
            if actual != digest:
                raise _corrupt(f"source {path} changed during copy", "check the source file and try again")
        return {"hash": f"sha256:{digest}", "type": type, "format": fmt, "path": target, "props": props or {}}

    def export(self, ref, dest):
        # Verify the object's contents against its recorded digest and format before copying,
        # so corrupted objects are never silently exported.
        expected = _expected_digest(ref)
        if expected is None:
            raise _corrupt("ref has an invalid recorded digest", CACHE_FIX)
        fmt = _recorded_format(ref)
        path_str = ref.get("path") if isinstance(ref, dict) else None
        if not isinstance(path_str, str) or not path_str:
            raise _corrupt("ref has a missing object path", CACHE_FIX)
        if Path(path_str).stem != expected:
            raise _corrupt(f"object path {path_str} does not match its recorded digest", CACHE_FIX)

        if os.path.isdir(dest):
            dest = os.path.join(dest, f"{expected}.{fmt}")
        target_path = _resolve_output_target(dest)
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)

        # Stream-verify and copy in a single pass: the source is read once, its
        # SHA-256 and header are taken from the same read. This eliminates the
        # verify-then-copy TOCTOU window where the source could be modified
        # between the hash check and the copy. If the digest or format does not
        # match, the staged temp directory is cleaned up and the existing
        # destination is left untouched.
        with _staged(target_path) as tmp:
            try:
                actual, head = _hash_and_copy(path_str, tmp)
            except OSError as exc:
                raise _corrupt(f"object {path_str} cannot be read: {exc}", CACHE_FIX) from None
            if actual != expected:
                raise _corrupt(f"object {path_str} does not match its recorded digest", CACHE_FIX)
            detected = _detect_format(head, tmp)
            if not _format_matches(fmt, detected):
                raise _corrupt(f"object {path_str} is {detected}, not the recorded format {fmt}",
                               CACHE_FIX)
            if os.path.exists(target_path):
                try:
                    shutil.copymode(target_path, tmp)
                except OSError:
                    pass
        return dest

    def workspace(self):
        return tempfile.mkdtemp(dir=self.work)

    def cache_get(self, key):
        cache_path = self._cache_path(key)
        try:
            with open(cache_path, encoding="utf-8") as f:
                outputs = json.load(f)
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise _corrupt(f"cache entry {key!r} is not valid JSON: {exc}", CACHE_FIX) from None
        except OSError as exc:
            raise _corrupt(f"cache entry {key!r} cannot be read: {exc}", CACHE_FIX) from None
        if not isinstance(outputs, dict):
            raise _corrupt(f"cache entry {key!r} is not an object", CACHE_FIX)
        # A cache entry is only valid while every object it points to still exists inside our store,
        # its contents match the recorded SHA-256 digest, and its recorded format matches the
        # stored bytes. A damaged entry raises a clear corruption error instead of a cache miss,
        # so the executor never starts a potentially billable provider again without the user's choice.
        objects = Path(self.objects).resolve()
        # Per-call dedup of verification work: if several refs point to the same
        # object, hash it once. The value is (expected_hex, detected_format).
        _verified = {}
        for ref in outputs.values():
            if not isinstance(ref, dict):
                raise _corrupt(f"cache entry {key!r} has an invalid output reference", CACHE_FIX)
            if not isinstance(ref.get("type"), str) or not ref["type"]:
                raise _corrupt(f"cache entry {key!r} has a missing output type", CACHE_FIX)
            path_str = ref.get("path")
            if not isinstance(path_str, str) or not path_str:
                raise _corrupt(f"cache entry {key!r} has a missing object path", CACHE_FIX)
            fmt = _recorded_format(ref)
            try:
                path = Path(path_str).resolve()
                inside = path.is_relative_to(objects)
                present = path.is_file() if inside else False
            except (OSError, ValueError, RuntimeError) as exc:
                raise _corrupt(f"cached object {path_str} cannot be read: {exc}", CACHE_FIX) from None
            if not inside or not present:
                raise _corrupt(f"cached object {path_str} is missing or outside the store", CACHE_FIX)
            expected = _expected_digest(ref)
            if expected is None:
                raise _corrupt(f"cached object {path_str} has an invalid recorded digest", CACHE_FIX)
            # The object path must be named after its digest: {digest}.{fmt}.
            if path.stem != expected:
                raise _corrupt(f"object path {path_str} does not match its recorded digest", CACHE_FIX)
            prev = _verified.get(path_str)
            if prev is not None:
                prev_expected, detected = prev
                if prev_expected != expected:
                    raise _corrupt(f"cache entry {key!r} records conflicting digests for {path_str}", CACHE_FIX)
                if not _format_matches(fmt, detected):
                    raise _corrupt(f"object {path_str} is {detected}, not the recorded format {fmt}", CACHE_FIX)
                continue
            actual, head = _digest_and_head(path)
            if actual is None or actual != expected:
                raise _corrupt(f"cached object {path_str} does not match its recorded digest", CACHE_FIX)
            detected = _detect_format(head, path)
            if not _format_matches(fmt, detected):
                raise _corrupt(f"object {path_str} is {detected}, not the recorded format {fmt}", CACHE_FIX)
            _verified[path_str] = (expected, detected)
        return outputs

    def cache_put(self, key, outputs):
        with _staged(self._cache_path(key)) as tmp, open(tmp, "w", encoding="utf-8") as f:
            json.dump(outputs, f)

    def _cache_path(self, key):
        return os.path.join(self.cache, f"{key}.json")


def _resolve_output_target(path):
    if os.path.islink(path):
        try:
            os.stat(path)
        except FileNotFoundError:
            pass
        return os.path.realpath(path)
    return path


@contextmanager
def _staged(path):
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(path)), prefix=".cw-tmp-") as folder:
        tmp = os.path.join(folder, "data")
        yield tmp
        os.replace(tmp, path)


def _digest_and_head(path):
    """Return (SHA-256 hex digest, first SAMPLE_BYTES bytes) from one bounded read, or (None, b'')."""
    try:
        h = hashlib.sha256()
        head = bytearray()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
                if len(head) < SAMPLE_BYTES:
                    head.extend(chunk[:SAMPLE_BYTES - len(head)])
        return h.hexdigest(), bytes(head)
    except OSError:
        return None, b""


def _sha256(path):
    digest, _ = _digest_and_head(path)
    if digest is None:
        raise OSError(f"cannot read {path}")
    return digest


def _sha256_file(path):
    """Return the SHA-256 hex digest of a file using bounded 1 MiB reads, or None if unreadable."""
    return _digest_and_head(path)[0]


def _hash_and_copy(src, dst):
    """Read src once, computing SHA-256 and writing every byte to dst.

    Returns the computed hex digest and the file header. The exported bytes are
    therefore guaranteed to match the returned digest and format because both
    are derived from the same read.
    """
    h = hashlib.sha256()
    head = bytearray()
    with open(src, "rb") as fsrc, open(dst, "wb") as fdst:
        for chunk in iter(lambda: fsrc.read(1 << 20), b""):
            h.update(chunk)
            fdst.write(chunk)
            if len(head) < SAMPLE_BYTES:
                head.extend(chunk[:SAMPLE_BYTES - len(head)])
    return h.hexdigest(), bytes(head)


def _zip_format(path):
    """Identify common ZIP-based formats from their standard entry names, or return plain zip."""
    if path is None:
        return "zip"
    try:
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            if "word/document.xml" in names:
                return "docx"
            if "xl/workbook.xml" in names:
                return "xlsx"
            if "ppt/presentation.xml" in names:
                return "pptx"
            if "rig.json" in names:
                return "rig"
            if "mimetype" in names:
                try:
                    mimetype = archive.read("mimetype").decode("utf-8", "ignore").strip()
                except (KeyError, OSError, RuntimeError, ValueError, NotImplementedError):
                    mimetype = ""
                if mimetype == "application/epub+zip":
                    return "epub"
                if mimetype.startswith("application/vnd.oasis.opendocument.text"):
                    return "odt"
            if any(name.startswith("3D/") for name in names):
                return "3mf"
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile):
        pass
    return "zip"


def _detect_format(head, path=None):
    """Identify a supported file format from the first bytes of its content, or None."""
    if not head:
        return None
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head[:4] == b"RIFF" and len(head) >= 12:
        kind = head[8:12]
        if kind == b"WEBP":
            return "webp"
        if kind == b"WAVE":
            return "wav"
        if kind == b"AVI ":
            return "avi"
    if (head[:2] == b"BM" and len(head) >= 18 and head[6:10] == b"\0\0\0\0"
            and int.from_bytes(head[14:18], "little") in (12, 40, 52, 56, 108, 124)):
        return "bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"):
        return "tiff"
    if head.startswith(b"\x00\x00\x01\x00"):
        return "ico"
    if head.startswith(b"8BPS"):
        return "psd"
    if head.startswith(b"%PDF"):
        return "pdf"
    if head[:4] in (b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08"):
        return _zip_format(path)
    if head.startswith(b"glTF"):
        return "glb"
    if head.startswith(b"fLaC"):
        return "flac"
    if head.startswith(b"OggS"):
        return "ogg"
    if head.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska"
    if head[:4] == b"FORM" and head[8:12] == b"AIFF":
        return "aiff"
    if head.startswith(b"FLV\x01"):
        return "flv"
    if head.startswith(b"\x30\x26\xb2\x75\x8e\x66\xcf\x11\xa6\xd9\x00\xaa\x00\x62\xce\x6c"):
        return "wma"
    if head[:4] in (b"\x00\x01\x00\x00", b"true", b"typ1"):
        return "ttf"
    if head[:4] == b"OTTO":
        return "otf"
    if head[:4] == b"wOFF":
        return "woff"
    if head[:4] == b"wOF2":
        return "woff2"
    if head[:4] == b"ttcf":
        return "ttc"
    if len(head) >= 40 and head[36:40] == b"acsp":
        return "icc"
    if len(head) >= 12 and head[4:8] == b"ftyp":
        return "isobmff"
    if head[0] == 0xFF and head[1] & 0xF6 == 0xF0:
        return "aac"
    if head.startswith(b"ID3") or (head[0] == 0xFF and head[1] & 0xE6 == 0xE2):
        return "mp3"
    stripped = head.lstrip(b"\xef\xbb\xbf \t\r\n")
    if stripped[:1] in (b"{", b"["):
        if len(head) >= SAMPLE_BYTES:
            return "json"
        try:
            json.loads(stripped.decode("utf-8"))
            return "json"
        except (UnicodeDecodeError, ValueError):
            pass
    low = stripped[:4096].lower()
    if b"<svg" in low and low.startswith((b"<svg", b"<?xml", b"<!--", b"<!doctype")):
        return "svg"
    if low.startswith((b"<html", b"<!doctype html")):
        return "html"
    return None


def _canonical_format(fmt):
    fmt = fmt.lower() if isinstance(fmt, str) else fmt
    return FORMAT_ALIASES.get(fmt, fmt)


def _format_matches(recorded, detected):
    if detected is None:
        return True
    recorded = _canonical_format(recorded)
    if recorded in ("", "bin", "any"):
        return True
    detected = _canonical_format(detected)
    return recorded == detected or recorded in FORMAT_FAMILIES.get(detected, set())


def _recorded_format(ref):
    fmt = ref.get("format")
    if not isinstance(fmt, str) or not fmt.strip():
        raise _corrupt("ref has a missing recorded format", CACHE_FIX)
    return _canonical_format(fmt.strip())


def _valid_digest(hash_str):
    """True if hash_str is a 'sha256:<64 lowercase hex>' digest."""
    if not isinstance(hash_str, str) or not hash_str.startswith("sha256:"):
        return False
    hex_part = hash_str[7:]
    return len(hex_part) == 64 and all(c in "0123456789abcdef" for c in hex_part)


def _expected_digest(ref):
    """Return the expected hex digest from a ref, or None if the recorded digest is invalid."""
    if not isinstance(ref, dict):
        return None
    recorded = ref.get("hash")
    if not _valid_digest(recorded):
        return None
    return recorded.split(":", 1)[1]


def _corrupt(message, fix):
    exc = RuntimeError(message)
    exc.error = {"code": "store.corrupt", "message": message, "where": "", "fix": fix}
    return exc


def create(config, deps):
    return Store(config["state_dir"])
