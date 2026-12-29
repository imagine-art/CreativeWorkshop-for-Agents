import io
import json
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import unicodedata
from zipfile import ZipFile, ZipInfo

import opentimelineio as otio

from edit_bundle import export
from edit_media import FFMPEG, stage_media
from edit_time import EditError
from edit_writer import media_url


def footage(path, rate="24000/1001", seconds="4"):
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=blue:s=64x48:r={rate}", "-t", seconds, "-c:v", "libx264",
                    "-threads", "1", str(path)], check=True, capture_output=True)


class BundleTests(unittest.TestCase):
    def test_mixed_rate_media_requires_a_chosen_rate(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()      # Windows may hand out a shortened folder name
            a, b = root / "Wide angle.mov", root / "نمای نزدیک.mov"
            footage(a, "24", "2")
            footage(b, "30", "2")
            doc = {"version": 1, "kind": "edit-cut-list", "frame_rate": "auto",
                   "media": {"wide": {"path": str(a)}, "close": {"path": str(b)}},
                   "tracks": [{"kind": "video", "name": "Picture", "clips": [
                       {"media": "wide", "at": 0, "in": 6, "out": 30},
                       {"media": "close", "at": 30, "in": 3, "out": 33}]}]}
            cut_list = root / "edit.json"
            cut_list.write_text(json.dumps(doc), encoding="utf-8")
            inputs = {"cut_list": {"path": cut_list}}
            settings = {"for": "resolve", "media": "link", "frame_rate": "auto",
                        "timecode_start": "00:00:00:00"}
            with self.assertRaisesRegex(EditError, "Mixed source frame rates"):
                export(inputs, settings, root)
            result = export(inputs, dict(settings, frame_rate="30"), root)
            with ZipFile(result["project"]["path"]) as archive:
                report = json.loads(archive.read("export-report.json"))
                clips = report["tracks"][0]["cuts"]
                self.assertEqual([(clip["timeline_in_seconds"], clip["timeline_out_seconds"]) for clip in clips],
                                 [("0", "1"), ("1", "2")])
                self.assertEqual([clip["source_in_seconds"] for clip in clips], ["1/4", "1/10"])

    def test_twenty_local_media_cases_in_both_editors(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()      # Windows may hand out a shortened folder name
            output = root / "output"
            output.mkdir()
            cut_list = root / "edit.json"
            rates = ["24", "24000/1001", "25", "30000/1001", "30"]
            colors = ["red", "blue", "green", "white"]
            passed = refused = 0
            for i in range(20):
                with self.subTest(case=i + 1):
                    rate = rates[i % len(rates)]
                    path = root / f"دوربین {i + 1} {colors[i // 5]}.mov"
                    footage(path, rate, "2")
                    missing = i in (5, 16)
                    actual_path = path.with_suffix(".mp4") if missing else path
                    doc = {"version": 1, "kind": "edit-cut-list", "frame_rate": rate,
                           "media": {"shot": {"path": str(actual_path)}},
                           "tracks": [{"kind": "video", "name": "Picture", "clips": [
                               {"media": "shot", "at": 0, "in": i + 1, "out": i + 9}]}],
                           "markers": [{"frame": 3, "name": f"Review {i + 1}"}]}
                    cut_list.write_text(json.dumps(doc), encoding="utf-8")
                    editor = "resolve" if i % 2 else "premiere"
                    settings = {"for": editor, "media": "link", "frame_rate": "auto",
                                "timecode_start": "01:00:00;00" if rate == "30000/1001" else "00:00:00:00"}
                    inputs = {"cut_list": {"path": cut_list}}
                    if missing:
                        with self.assertRaisesRegex(EditError, "does not exist"):
                            export(inputs, settings, output)
                        refused += 1
                        continue
                    result = export(inputs, settings, output)
                    with ZipFile(result["project"]["path"]) as archive:
                        report = json.loads(archive.read("export-report.json"))
                        self.assertIn("full local paths", report["privacy"])
                        self.assertNotIn("media/", "\n".join(archive.namelist()))
                        timeline = otio.adapters.read_from_string(archive.read("timeline.otio").decode(),
                                                                 adapter_name="otio_json")
                        clip = timeline.tracks[0][0]
                        self.assertEqual(clip.media_reference.target_url, media_url(editor, path, False))
                        self.assertEqual(clip.source_range.start_time.value, i + 1)
                        self.assertEqual(clip.source_range.duration.value, 8)
                    passed += 1
            self.assertEqual((passed, refused), (18, 2))
            print(f"Media cases: {passed} passed and {refused} expected refusals out of 20")

    def test_protocol_byte_stability_mac_zip_and_both_editors(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()      # Windows may hand out a shortened folder name
            video = root / "گفت‌وگو.mov"
            footage(video)
            recorder = root / "Room mic.wav"
            subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", "sine=sample_rate=48000",
                            "-t", "5", str(recorder)], check=True, capture_output=True)
            archive = root / "mac camera.zip"
            with ZipFile(archive, "w") as z:
                apple = ZipInfo("__MACOSX/Cafe\u0301 A/._گفت‌وگو.mov")
                apple.create_system = 3
                apple.external_attr = (stat.S_IFREG | 0o644) << 16
                z.writestr(apple, b"AppleDouble")
                z.writestr(".DS_Store", b"Finder data")
                z.write(video, unicodedata.normalize("NFD", "Café A/گفت‌وگو.mov"))
                z.write(recorder, "Sound/Room mic.wav")
            doc = {"version": 1, "kind": "edit-cut-list", "frame_rate": "24000/1001",
                   "media": {"camera": {"path": "Café A/گفت‌وگو.mov"},
                             "mic": {"path": "Sound/Room mic.wav"}},
                   "tracks": [{"kind": "video", "name": "Picture",
                               "clips": [{"media": "camera", "at": 0, "in": 12, "out": 60}]},
                              {"kind": "audio", "name": "Sound",
                               "clips": [{"media": "mic", "at": 0, "in_sample": 12012, "out_sample": 108108}]}]}
            source = root / "edit.json"
            source.write_text(json.dumps(doc), encoding="utf-8")
            inputs = {"cut_list": {"path": str(source)}, "media_archive": {"path": str(archive)}}
            adapter = Path(__file__).resolve().parents[1] / "src" / "adapter.py"
            for editor in ("premiere", "resolve"):
                output = root / editor
                output.mkdir()
                settings = {"for": editor, "media": "copy", "frame_rate": "auto", "timecode_start": "00:00:00:00"}
                request = {"jsonrpc": "2.0", "id": 1, "method": "invoke",
                           "params": {"capability": "video.timeline.export-edit@1", "inputs": inputs,
                                      "settings": settings, "output_dir": str(output)}}
                result = subprocess.run([sys.executable, "-I", str(adapter)], input=json.dumps(request) + "\n",
                                        encoding="utf-8", capture_output=True, check=True)
                reply = json.loads(result.stdout)
                self.assertIn("result", reply, reply)
                first = (output / "project.zip").read_bytes()
                export(inputs, settings, output)
                self.assertEqual(first, (output / "project.zip").read_bytes())
                with ZipFile(io.BytesIO(first)) as zipped:
                    infos = zipped.infolist()
                    self.assertEqual(zipped.namelist(), sorted(zipped.namelist()))
                    self.assertTrue(all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in infos))
                    self.assertNotIn(str(root), zipped.read("export-report.json").decode())
                    report = json.loads(zipped.read("export-report.json"))
                    self.assertEqual(report["tracks"][0]["cuts"][0]["free_before_seconds"], "1001/2000")
                    if editor == "resolve":
                        with ZipFile(io.BytesIO(zipped.read("timeline.otioz"))) as native:
                            self.assertEqual(native.read("media/گفت‌وگو.mov"), video.read_bytes())
                            self.assertEqual(native.read("media/Room mic.wav"), recorder.read_bytes())
                            self.assertIn("content.otio", native.namelist())
                    else:
                        self.assertIn("timeline.otio", zipped.namelist())
                        self.assertEqual(zipped.read("media/گفت‌وگو.mov"), video.read_bytes())
                        self.assertIn("media/گفت", zipped.read("timeline.otio").decode())

    def test_missing_or_relative_link_and_malicious_zip(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root).resolve()      # Windows may hand out a shortened folder name
            source = root / "cut.json"
            settings = {"for": "resolve", "media": "link", "frame_rate": "auto", "timecode_start": "00:00:00:00"}
            for path, expected in (("clip.mov", "absolute path"), (str(root / "missing.mov"), "does not exist")):
                source.write_text(json.dumps({"version": 1, "kind": "edit-cut-list", "frame_rate": "24",
                                             "media": {"x": {"path": path}}, "tracks": []}), encoding="utf-8")
                with self.assertRaisesRegex(EditError, expected):
                    export({"cut_list": {"path": source}}, settings, root)
            for filenames, expected in ((["../a.mov"], "Unsafe"), (["A.mov", "a.mov"], "Duplicate")):
                data = io.BytesIO()
                with ZipFile(data, "w") as archive:
                    for filename in filenames:
                        archive.writestr(filename, b"x")
                with self.assertRaisesRegex(EditError, expected):
                    stage_media({"x": filenames[0]}, data, "copy", root, 1)
            data = io.BytesIO()
            with ZipFile(data, "w") as archive:
                link = ZipInfo("link.mov")
                link.external_attr = (stat.S_IFLNK | 0o777) << 16
                archive.writestr(link, b"target")
            with self.assertRaisesRegex(EditError, "Unsupported"):
                stage_media({"x": "link.mov"}, data, "copy", root, 1)
