"""Create a byte-stable HostBundle with streamed source media."""

from fractions import Fraction as F
import json
from pathlib import Path
import shutil
import tempfile
import unicodedata
from zipfile import ZipFile, ZipInfo, ZIP_STORED

import opentimelineio as otio

from edit_inputs import json_file, pick_rate, read_edit, source_map
from edit_media import SOUND_JOIN, inspect_media, safe_name, stage_media
from edit_time import EditError, timecode
from edit_writer import media_url, verify, write_checked


FIXED_DATE = (1980, 1, 1, 0, 0, 0)
EDITOR_TEST = "not opened in Resolve or Premiere; checked by writing and reading back"


def write_zip(path, entries):
    with ZipFile(path, "w", allowZip64=True, compression=ZIP_STORED) as archive:
        for member, source in sorted(entries.items()):
            item = ZipInfo(member, FIXED_DATE)
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            if isinstance(source, bytes):
                archive.writestr(item, source)
            else:
                item.file_size = source.stat().st_size
                with source.open("rb") as src, archive.open(item, "w", force_zip64=item.file_size >= 2**31) as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)


def copied_paths(paths):
    by_path, used = {}, set()
    for _, path in sorted(paths.items()):
        if path in by_path:
            continue
        basename = safe_name(path.name)
        member = f"media/{basename}"
        suffix = 1
        while unicodedata.normalize("NFC", member).casefold() in used:
            member = f"media/{suffix:04d}-{basename}"
            suffix += 1
        used.add(unicodedata.normalize("NFC", member).casefold())
        by_path[path] = member
    return {key: by_path[path] for key, path in paths.items()}, {member: path for path, member in by_path.items()}


def cut_report(edit, media):
    tracks = []
    for track in edit.tracks:
        cuts = []
        for span in track.clips:
            item = media[span.media]
            first, last = item.picture if track.kind == "video" else item.sound
            source_end = span.start + span.speed * span.duration
            if track.kind == "audio":
                first, last = next((a, b) for a, b in item.audio_parts if a <= span.start < source_end <= b)
            cuts.append({"media": span.media, "timeline_in_seconds": str(span.at),
                         "timeline_out_seconds": str(span.at + span.duration),
                         "source_in_seconds": str(span.start), "source_out_seconds": str(source_end),
                         "speed": str(span.speed), "free_before_seconds": str(span.start - first),
                         "free_after_seconds": str(last - source_end)})
        tracks.append({"name": track.name, "kind": track.kind, "cuts": cuts})
    return tracks


def export(inputs, settings, output_dir):
    document = json_file(inputs["cut_list"]["path"])
    mapping = json_file(inputs["media_map"]["path"]) if "media_map" in inputs else None
    source_paths = source_map(document, mapping)
    output = Path(output_dir)
    target, mode = settings["for"], settings["media"]
    copies = 2 if target == "resolve" else 1
    with tempfile.TemporaryDirectory(dir=output, prefix="edit-export-") as scratch:
        work = Path(scratch)
        archive = inputs.get("media_archive", {}).get("path")
        if mode == "auto":
            mode = "copy" if archive else "link"
        paths = stage_media(source_paths, archive, mode, work, copies)
        by_path, media = {}, {}
        for key, path in sorted(paths.items()):
            if path not in by_path:
                by_path[path] = inspect_media(key, path)
            media[key] = by_path[path]
        rate = pick_rate(document, media, settings["frame_rate"])
        start_label = settings["timecode_start"]
        tc_frame, drop = timecode(start_label, rate)
        edit = read_edit(document, media, rate)
        archive_media = {}
        if mode == "copy":
            names, archive_media = copied_paths(paths)
            size = sum(path.stat().st_size for path in archive_media.values())
            if shutil.disk_usage(work).free < size * copies + 64 * 1024 * 1024:
                raise EditError("Not enough free disk space to write the project bundle")
        else:
            names = paths
        urls = {key: media_url(target, path, mode == "copy") for key, path in names.items()}
        plain = work / "timeline.otio"
        write_checked(plain, edit, media, urls, rate, start_label)
        if target == "resolve" and mode == "copy":
            native = work / "timeline.otioz"
            write_zip(native, {"content.otio": plain, "version.txt": b"1.0.0", **archive_media})
            checked = otio.adapters.read_from_file(str(native), adapter_name="otioz")
            verify(checked, edit, media, urls, rate, start_label)
            entries = {"timeline.otioz": native}
            instructions = "Unpack this ZIP, then import timeline.otioz in DaVinci Resolve using File > Import > Timeline."
        else:
            entries = {"timeline.otio": plain, **archive_media}
            menu = "File > Import > Timeline" if target == "resolve" else "File > Import"
            instructions = f"Unpack this ZIP, then import timeline.otio using {menu}."
        if mode == "link":
            privacy = "Link mode puts full local paths in the project. Use copy mode when sharing."
        else:
            privacy = "Copy mode puts the original media in the project and uses bundle-relative references."
        warnings = list(edit.warnings)
        for key, item in sorted(media.items()):
            if item.stray > F(2, 1000):
                warnings.append(f"The frames of {key!r} are unevenly timed, by up to {float(item.stray * 1000):.1f} ms.")
            if item.start:
                warnings.append(f"{key!r} has recorded timecode. Its source times in the timeline start there.")
            late = item.sound[0] - item.picture[0]
            if document.get("kind") == "edit-cut-list" and item.fps and item.sample_rate and abs(late) > SOUND_JOIN:
                warnings.append(f"The sound of {key!r} starts {abs(float(late)):.3f} s {'after' if late > 0 else 'before'} its "
                                "picture. Sample 0 is its first sound, so allow for that when placing it.")
        instructions += "".join(f"\n\nCheck: {line}" for line in warnings)
        instructions += ("\n\nIf the editor cannot find media, use its relink dialog and choose the unpacked media "
                         "folder or original media location.\n\n" + privacy + "\n\nEditor test: " + EDITOR_TEST + ".\n")
        report = {"editor": target, "media_mode": mode, "privacy": privacy, "editor_test": EDITOR_TEST,
                  "frame_rate": str(rate), "timecode_start": start_label, "start_frame": tc_frame, "drop_frame": drop,
                  "largest_picture_error_ms": float(edit.picture_error * 1000),
                  "largest_audio_error_ms": float(edit.audio_error * 1000), "warnings": warnings, "tracks": cut_report(edit, media)}
        entries.update({"IMPORT.txt": instructions.encode("utf-8"),
                        "export-report.json": (json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2)
                                               + "\n").encode("utf-8")})
        packaged = work / "project.zip"
        write_zip(packaged, entries)
        result = output / "project.zip"
        packaged.replace(result)
    return {"project": {"path": str(result), "format": "zip",
                         "props": {"host": target, "run": "Unpack the ZIP and follow IMPORT.txt"}}}
