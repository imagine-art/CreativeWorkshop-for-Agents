"""Files the way cameras, phones and Macs really write them."""

from fractions import Fraction as F
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from zipfile import ZipFile, ZipInfo

import opentimelineio as otio

from edit_bundle import export
from edit_media import FFMPEG, inspect_media
from edit_time import EditError

PICTURE = ["-f", "lavfi", "-i", "testsrc2=s=64x48:r=24:d=4"]
SOUND = ["-f", "lavfi", "-i", "sine=440:r=48000:d=3.9"]
SETTINGS = {"for": "resolve", "media": "auto", "frame_rate": "auto", "timecode_start": "00:00:00:00"}


def make(path, *args):
    subprocess.run([FFMPEG, "-v", "error", "-y", *map(str, args), str(path)], check=True, capture_output=True)
    return path


class MacName(ZipInfo):
    """Finder stores UTF-8 names without setting the UTF-8 flag."""

    def _encodeFilenameFlags(self):
        return self.filename.encode("utf-8"), self.flag_bits & ~0x800


class MediaTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def export(self, document, archive=None, files=None):
        inputs = {}
        for name, value in (("cut_list", document), ("media_map", files and {"version": 1, "files": files})):
            if value:
                path = self.root / f"{name}.json"
                path.write_text(json.dumps(value), encoding="utf-8")
                inputs[name] = {"path": str(path)}
        if archive:
            inputs["media_archive"] = {"path": str(archive)}
        result = export(inputs, SETTINGS, self.root)
        with ZipFile(result["project"]["path"]) as bundle:
            text = None if archive else bundle.read("timeline.otio").decode("utf-8")
            return json.loads(bundle.read("export-report.json")), text

    def one_clip(self, path, first=0, last=24):
        return {"version": 1, "kind": "edit-cut-list", "frame_rate": "auto", "media": {"camera": {"path": str(path)}},
                "tracks": [{"kind": "video", "name": "Picture",
                            "clips": [{"media": "camera", "at": 0, "in": first, "out": last}]}]}

    def test_camera_sound_is_one_unbroken_part(self):
        for name in ("camera.mp4", "camera.mkv"):
            with self.subTest(name=name):
                item = inspect_media("camera", make(self.root / name, *PICTURE, *SOUND, "-c:v", "libx264", "-c:a", "aac"))
                self.assertEqual((item.fps, item.picture), (24, (0, 4)))
                self.assertEqual(len(item.audio_parts), 1)
                self.assertAlmostEqual(float(item.sound[1]), 3.9, delta=0.03)

    def test_whole_file_reports_work_when_sound_ends_first(self):
        path = make(self.root / "camera.mp4", *PICTURE, *SOUND, "-c:v", "libx264", "-c:a", "aac")
        blueprint = {"version": 1, "duration_seconds": 4.02, "cuts_seconds": [2],
                     "video": {"fps": {"numerator": 24, "denominator": 1}}}
        report, _ = self.export(blueprint, files={"source": str(path)})
        picture, sound = (track["cuts"] for track in report["tracks"])
        self.assertEqual([cut["timeline_out_seconds"] for cut in picture], ["2", "4"])
        self.assertLess(F(sound[-1]["timeline_out_seconds"]), 4)

    def test_frame_zero_is_the_first_picture_even_when_it_starts_late(self):
        path = make(self.root / "late.mp4", "-itsoffset", "0.05", *PICTURE, *SOUND, "-c:v", "libx264", "-c:a", "aac")
        report, _ = self.export(self.one_clip(path))
        self.assertEqual(report["tracks"][0]["cuts"][0]["free_before_seconds"], "0")

    def test_sample_zero_is_the_first_sound_even_when_it_starts_late(self):
        path = make(self.root / "late.mp4", *PICTURE, "-itsoffset", "0.25", *SOUND, "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-c:a", "aac")
        # The decoder says where the first sample is, independently of the packet times read by the exporter.
        decoded = subprocess.run([FFMPEG, "-hide_banner", "-i", str(path), "-map", "0:a", "-af", "ashowinfo", "-f", "null", "-"],
                                 capture_output=True, text=True, check=True).stderr
        origin = int(re.search(r"\bn:0 pts:(\d+)", decoded)[1])
        self.assertGreater(origin, 10_000)
        document = self.one_clip(path)
        document["tracks"].append({"kind": "audio", "name": "Sound", "clips": [
            {"media": "camera", "at": 6, "in_sample": 0, "out_sample": 48000}]})
        report, text = self.export(document)
        cut = report["tracks"][1]["cuts"][0]
        self.assertEqual((F(cut["source_in_seconds"]), F(cut["source_out_seconds"])),
                         (F(origin, 48000), F(origin + 48000, 48000)))
        self.assertEqual((cut["timeline_in_seconds"], cut["free_before_seconds"]), ("1/4", "0"))
        self.assertTrue(any("after its picture" in line for line in report["warnings"]))
        timeline = otio.adapters.read_from_string(text, adapter_name="otio_json")
        clip = timeline.tracks[1][1]
        self.assertEqual(clip.source_range.start_time, otio.opentime.RationalTime(origin, 48000))
        self.assertEqual(clip.source_range.duration, otio.opentime.RationalTime(48000, 48000))
        self.assertEqual(clip.media_reference.available_range.start_time, clip.source_range.start_time)
        self.assertEqual(clip.range_in_parent().start_time.to_seconds(), 0.25)
        document["tracks"][1]["clips"][0]["out_sample"] = 48000 * 5
        with self.assertRaisesRegex(EditError, "outside available"):
            self.export(document)

    def test_recorded_timecode_is_the_start_of_the_source(self):
        path = make(self.root / "card.mov", *PICTURE, "-c:v", "libx264", "-timecode", "10:15:22:00")
        report, text = self.export(self.one_clip(path, 12, 36))
        clip = otio.adapters.read_from_string(text, adapter_name="otio_json").tracks[0][0]
        start = (10 * 3600 + 15 * 60 + 22) * 24
        self.assertEqual(clip.media_reference.available_range.start_time.value, start)
        self.assertEqual(clip.source_range.start_time.value, start + 12)
        self.assertIn("timecode", report["warnings"][0])

    def test_uneven_phone_frames_are_reported_and_variable_rate_is_refused(self):
        uneven = make(self.root / "phone.mp4", *PICTURE, "-vf", "settb=1/90000,setpts='N*3750+600*mod(N,2)'",
                      "-fps_mode", "passthrough", "-enc_time_base", "1/90000", "-c:v", "libx264",
                      "-video_track_timescale", "90000")
        report, _ = self.export(self.one_clip(uneven))
        self.assertIn("unevenly timed", report["warnings"][0])
        variable = make(self.root / "screen.mp4", *PICTURE, "-vf", "select='lt(n,30)+not(mod(n,5))'",
                        "-fps_mode", "vfr", "-c:v", "libx264")
        with self.assertRaisesRegex(EditError, "variable frame rate"):
            self.export(self.one_clip(variable))

    def test_mac_zip_names_and_unrelated_files(self):
        path = make(self.root / "a.mp4", *PICTURE, "-c:v", "libx264")
        name, archive = "دوربین یک.mp4", self.root / "mac.zip"
        with ZipFile(archive, "w") as bundle:
            bundle.writestr(MacName(name), path.read_bytes())
            bundle.writestr(MacName("__MACOSX/._" + name), b"AppleDouble")
            bundle.writestr("Shot list 10:30?.txt", b"notes")
        report, _ = self.export(self.one_clip(name), archive)
        self.assertEqual(report["media_mode"], "copy")
