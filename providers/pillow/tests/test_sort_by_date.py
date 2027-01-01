"""Photos with known camera dates and names, sorted by the tool.

    .cw/envs/pillow/bin/python -I providers/pillow/tests/test_sort_by_date.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile

from PIL import Image

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def photo(taken=None, edited=None, colour=(0, 0, 0)):
    exif, buffer = Image.Exif(), io.BytesIO()
    if taken:
        exif[0x8769] = {0x9003: taken}
    if edited:
        exif[0x0132] = edited
    Image.new("RGB", (4, 4), colour).save(buffer, "JPEG", exif=exif)
    return buffer.getvalue()


class SortByDateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def zip(self, files):
        path = os.path.join(tempfile.mkdtemp(dir=self.folder), "in.zip")
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in files:
                archive.writestr(name, data)
        return path

    def call(self, path, **settings):
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "image.organize.sort-by-date@1", "settings": settings,
            "inputs": {"photos": {"path": path}}, "output_dir": tempfile.mkdtemp(dir=self.folder)}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def sort(self, files, **settings):
        outputs = self.call(self.zip(files), **settings)["result"]["outputs"]
        with open(outputs["report"]["path"], encoding="utf-8") as stream:
            report = json.load(stream)
        with zipfile.ZipFile(outputs["archive"]["path"]) as archive:
            return report, {name: archive.read(name) for name in archive.namelist()}

    def test_order_folders_and_unchanged_files(self):
        later, earlier = photo("2024:04:01 09:00:00"), photo("2024:03:15 10:15:00")
        report, out = self.sort([("b.jpg", later), ("trip/a.jpg", earlier)])
        self.assertEqual(list(out), ["2024-03/2024-03-15_10-15-00_a.jpg", "2024-04/2024-04-01_09-00-00_b.jpg"])
        self.assertEqual(out["2024-03/2024-03-15_10-15-00_a.jpg"], earlier)
        self.assertEqual((report["dated"], report["files"][0]["source"]), (2, "camera"))

    def test_twelve_hour_times_in_picture_names(self):
        for moment, expected in (("10.15.00 PM", "22-15-00"), ("3.15.00 pm", "15-15-00"),
                                 ("12.05.12 AM", "00-05-12"), ("12.05.12 PM", "12-05-12")):
            with self.subTest(moment=moment):
                name = "WhatsApp Image 2024-03-15 at " + moment + ".jpeg"
                _, out = self.sort([(name, photo())], folders="none")
                self.assertEqual(list(out), [f"2024-03-15_{expected}_" + name])

    def test_dates_written_in_names(self):
        report, out = self.sort([("IMG-20240315-WA0001.jpg", photo()), ("VID_20240316_181502.mp4", b"video"),
                                 ("Screenshot 2024-03-17 at 08.05.09.png", b"x")], folders="none")
        self.assertEqual(list(out), ["2024-03-15_IMG-20240315-WA0001.jpg", "2024-03-16_18-15-02_VID_20240316_181502.mp4",
                                     "2024-03-17_08-05-09_Screenshot 2024-03-17 at 08.05.09.png"])
        self.assertEqual({item["source"] for item in report["files"]}, {"name"})

    def test_no_date_is_not_made_up(self):
        edited = photo(edited="2024:01:01 00:00:00")
        report, out = self.sort([("cat.jpg", edited), ("order-20241350.txt", b"x"), ("serial-123456789012.jpg", photo())])
        self.assertEqual(sorted(out), ["undated/cat.jpg", "undated/order-20241350.txt", "undated/serial-123456789012.jpg"])
        self.assertEqual((report["dated"], report["undated"]), (0, 3))

    def test_a_wrong_camera_clock_and_names_given_up(self):
        _, out = self.sort([("a.jpg", photo("2024:03:15 23:30:00")), ("20240101_120000.mp4", b"v")],
                           offset_hours=1, keep_name=False, folders="day")
        self.assertEqual(list(out), ["2024-01-01/2024-01-01_12-00-00.mp4", "2024-03-16/2024-03-16_00-30-00.jpg"])

    def test_same_moment_and_running_twice(self):
        same = "2024:03:15 10:15:00"
        _, out = self.sort([("x/a.jpg", photo(same)), ("y/A.jpg", photo(same, colour=(200, 0, 0)))], folders="none")
        self.assertEqual(sorted(name.casefold() for name in out),
                         ["2024-03-15_10-15-00_a-2.jpg", "2024-03-15_10-15-00_a.jpg"])
        _, again = self.sort(list(out.items()), folders="none")
        self.assertEqual(sorted(again), sorted(out))

    def test_computer_leftovers_paths_and_refusals(self):
        _, out = self.sort([("__MACOSX/._a.jpg", b"x"), (".DS_Store", b"x"), ("../../evil.txt", b"x")])
        self.assertEqual(list(out), ["undated/evil.txt"])
        self.assertIn("no files", self.call(self.zip([]))["error"]["message"])
        broken = os.path.join(self.folder, "broken.zip")
        with open(broken, "wb") as stream:
            stream.write(b"not a zip")
        self.assertIn("damaged", self.call(broken)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
