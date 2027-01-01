"""Manifests of ZIPs made here, with checksums computed independently.

    .cw/envs/filetype-py/bin/python -I providers/filetype-py/tests/test_manifest.py
"""
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unicodedata
import unittest
import zipfile

ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


class ManifestTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name

    def zip(self, files, name="in.zip"):
        path = os.path.join(self.folder, name)
        with zipfile.ZipFile(path, "w") as archive:
            for member, data in files:
                archive.writestr(member, data)
        return path

    def text(self, content, name):
        path = os.path.join(self.folder, name)
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(content)
        return path

    def call(self, archive, manifest=None, **settings):
        inputs = {"files": {"path": archive}}
        if manifest:
            inputs["manifest"] = {"path": manifest}
        out = tempfile.mkdtemp(dir=self.folder)
        request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
            "capability": "media.hash.manifest@1", "settings": settings, "inputs": inputs, "output_dir": out}}
        done = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                              capture_output=True, text=True, encoding="utf-8")
        return json.loads(done.stdout)

    def report(self, archive, manifest=None, **settings):
        output = self.call(archive, manifest, **settings)["result"]["outputs"]["report"]
        with open(output["path"], encoding="utf-8") as stream:
            return json.load(stream), output["path"]

    def test_names_in_csv_respect_spaces_and_column_padding(self):
        digest = hashlib.sha256(b"image").hexdigest()
        for member, header, row in [
            ("title.png", "sha256, path", f"{digest}, title.png"),
            (" title.png", "path,sha256", f" title.png,{digest}"),
            ("end ", "path,sha256", f"end ,{digest}"),
            (" title.png", "sha256, path", f'{digest}, " title.png"'),
        ]:
            with self.subTest(member=member, header=header):
                archive = self.zip([(member, b"image")])
                listed = self.text(f"{header}\n{row}\n", "manifest.csv")
                self.assertTrue(self.report(archive, listed)[0]["ok"])

    def test_a_report_round_trips_spaces_in_file_names(self):
        archive = self.zip([(" title.png", b"left"), ("title.png", b"right"), ("end ", b"tail")])
        _, listed = self.report(archive)
        result, _ = self.report(archive, listed)
        self.assertTrue(result["ok"])
        self.assertEqual(result["unchanged"], 3)

    def test_every_file_with_its_checksum_and_duplicates(self):
        found, _ = self.report(self.zip([("b/two.txt", b"same"), ("one.txt", b"same"), ("three.bin", b"\0\1")]))
        self.assertEqual([entry["path"] for entry in found["files"]], ["b/two.txt", "one.txt", "three.bin"])
        self.assertEqual(found["files"][2]["digest"], hashlib.sha256(b"\0\1").hexdigest())
        self.assertEqual((found["count"], found["total_bytes"]), (3, 10))
        self.assertEqual(found["duplicates"], [["b/two.txt", "one.txt"]])
        self.assertNotIn("ok", found)

    def test_what_changed_since_the_earlier_list(self):
        before = self.zip([("keep", b"1"), ("edit", b"2"), ("gone", b"3"), ("old-name", b"4")])
        _, listed = self.report(before, algorithm="sha512")
        after = self.zip([("keep", b"1"), ("edit", b"two"), ("new", b"5"), ("new-name", b"4")], "after.zip")
        found, _ = self.report(after, listed)
        self.assertEqual(found["algorithm"], "sha512")
        self.assertEqual((found["ok"], found["unchanged"]), (False, 1))
        self.assertEqual((found["changed"], found["missing"], found["added"]), (["edit"], ["gone"], ["new"]))
        self.assertEqual(found["renamed"], [{"from": "old-name", "to": "new-name"}])
        same, _ = self.report(before, listed)
        self.assertTrue(same["ok"])

    def test_names_and_leftovers_of_other_computers_do_not_matter(self):
        _, listed = self.report(self.zip([("café/a.txt", b"a")]))
        mac = self.zip([(unicodedata.normalize("NFD", "café") + "/a.txt", b"a"), ("__MACOSX/x", b"x"),
                        ("café/.DS_Store", b"x")], "mac.zip")
        self.assertTrue(self.report(mac, listed)[0]["ok"])

    def test_a_csv_list(self):
        listed = self.text(f"path,md5\na.txt,{hashlib.md5(b'a').hexdigest().upper()}\n", "list.csv")
        found, _ = self.report(self.zip([("a.txt", b"a")]), listed)
        self.assertEqual((found["algorithm"], found["ok"]), ("md5", True))

    def test_stop_and_refusals(self):
        archive = self.zip([("a", b"a")])
        listed = self.text("path,sha256\nb,00\n", "list.csv")
        self.assertIn("1 missing", self.call(archive, listed, on_fail="stop")["error"]["message"])
        broken = self.text("not a zip", "broken.zip")
        for target, manifest, words in (
                (broken, None, "damaged"),
                (self.zip([], "empty.zip"), None, "no files"),
                (self.zip([("x", b"1"), ("x", b"2")], "twice.zip"), None, "two files named"),
                (archive, self.text("name,hash\n", "bad.csv"), "columns path"),
                (archive, self.text('{"files": []}', "bad.json"), "needs algorithm")):
            with self.subTest(words=words):
                self.assertIn(words, self.call(target, manifest)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
