"""Checksums of every file in a ZIP, and what differs from an earlier list."""
import csv
import hashlib
import io
import json
import unicodedata
import zipfile
import zlib

ALGORITHMS = ("sha256", "sha512", "blake2b", "sha1", "md5")
MOST_FILES = 20000
MOST_BYTES = 8 * 1024 ** 3


def _path(name):
    """The same file gets the same name from a Mac, Windows and Linux ZIP."""
    return unicodedata.normalize("NFC", name.replace("\\", "/")).removeprefix("./")


def _left_over(path):
    """What a computer adds by itself, which is not one of the files."""
    parts = path.split("/")
    return "__MACOSX" in parts or parts[-1] in (".DS_Store", "Thumbs.db", "desktop.ini")


def read_archive(path, algorithm):
    """{path: (bytes, digest)} of the files in the ZIP, read in pieces so that large ones fit."""
    files = {}
    try:
        with zipfile.ZipFile(path) as archive:
            entries = [entry for entry in archive.infolist()
                       if not entry.is_dir() and not _left_over(_path(entry.filename))]
            if len(entries) > MOST_FILES or sum(entry.file_size for entry in entries) > MOST_BYTES:
                raise ValueError(f"the ZIP holds more than {MOST_FILES} files or 8 GB. Split it up first")
            for entry in entries:
                name = _path(entry.filename)
                if name in files:
                    raise ValueError(f"the ZIP holds two files named {name!r}, so a list could not tell them apart")
                if entry.flag_bits & 1:
                    raise ValueError("the ZIP is protected with a password. Unpack it and zip the files again without one")
                digest, size = hashlib.new(algorithm), 0
                with archive.open(entry) as stream:
                    while chunk := stream.read(1 << 20):
                        digest.update(chunk)
                        size += len(chunk)
                files[name] = (size, digest.hexdigest())
    except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
        raise ValueError(f"the ZIP is damaged and cannot be read: {exc}") from exc
    if not files:
        raise ValueError("the ZIP holds no files")
    return files


def read_manifest(path):
    """(algorithm, {path: digest}) from an earlier report or a CSV."""
    with open(path, "rb") as stream:
        raw = stream.read()
    try:
        text = raw.decode("utf-16" if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError("the manifest is not UTF-8 text") from exc
    if text.lstrip().startswith("{"):
        try:
            data = json.loads(text)
            algorithm = data["algorithm"]
            rows = [(entry["path"], entry["digest"]) for entry in data["files"]]
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError("the manifest is not a report of this tool: it needs algorithm and files") from exc
    else:
        table = list(csv.reader(io.StringIO(text)))
        heading = [cell.strip().lower() for cell in table[0]] if table else []
        algorithm = next((name for name in ALGORITHMS if name in heading), None)
        if "path" not in heading or not algorithm:
            raise ValueError(f"a CSV manifest needs the columns path and one of {', '.join(ALGORITHMS)}")
        where, which = heading.index("path"), heading.index(algorithm)
        # A space after the delimiter in the path heading signals a padded CSV column.
        if table[0][where].startswith(" ") and where:
            table = list(csv.reader(io.StringIO(text), skipinitialspace=True))
        try:
            rows = [(row[where], row[which]) for row in table[1:] if any(cell.strip() for cell in row)]
        except IndexError as exc:
            raise ValueError("a line of the CSV manifest is shorter than its headings") from exc
    if algorithm not in ALGORITHMS:
        raise ValueError(f"the manifest uses {algorithm!r}; known are {', '.join(ALGORITHMS)}")
    listed = {}
    for name, digest in rows:
        name, digest = _path(str(name)), str(digest).strip().lower()
        if listed.setdefault(name, digest) != digest:
            raise ValueError(f"the manifest lists {name!r} twice with different checksums")
    return algorithm, listed


def compare(files, listed):
    found = {name: digest for name, (_, digest) in files.items()}
    changed = sorted(name for name in found.keys() & listed.keys() if found[name] != listed[name])
    missing, added = sorted(listed.keys() - found.keys()), sorted(found.keys() - listed.keys())
    renamed = []
    for old in list(missing):                       # the same bytes under another name
        new = next((name for name in added if found[name] == listed[old]), None)
        if new:
            renamed.append({"from": old, "to": new})
            missing.remove(old)
            added.remove(new)
    return {"ok": not (changed or missing or added or renamed),
            "unchanged": sum(found.get(name) == digest for name, digest in listed.items()),
            "changed": changed, "missing": missing, "added": added, "renamed": renamed}


def report(archive_path, manifest_path, settings):
    algorithm, listed = str(settings.get("algorithm", "sha256")), None
    if manifest_path:
        algorithm, listed = read_manifest(manifest_path)
    files = read_archive(archive_path, algorithm)
    same = {}
    for name, (_, digest) in files.items():
        same.setdefault(digest, []).append(name)
    result = {"algorithm": algorithm, "count": len(files), "total_bytes": sum(size for size, _ in files.values()),
              "files": [{"path": name, "bytes": files[name][0], "digest": files[name][1]} for name in sorted(files)],
              "duplicates": sorted(sorted(names) for names in same.values() if len(names) > 1)}
    if listed is not None:
        result.update(compare(files, listed))
        if not result["ok"] and settings.get("on_fail", "report") == "stop":
            told = "; ".join(f"{len(result[key])} {key}" for key in ("changed", "missing", "added", "renamed") if result[key])
            raise ValueError(f"the files differ from the manifest: {told}")
    return result
