"""With keep-going, one bad file in a batch costs only itself.

    .venv/bin/python -m unittest tests.test_keep_going -v
"""
import contextlib
import importlib.util
import io
import os
import shutil
import tempfile
import unittest

from tests.test_architecture import FIXTURE, ROOT, system_with

BLOCK = "image.adjust.invert"


class KeepGoing(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = os.path.realpath(folder.name)
        self.good = [self.path("first.png"), self.path("third.png")]
        for path in self.good:
            shutil.copy(FIXTURE, path)
        self.bad = self.path("second.png")
        with open(self.bad, "wb") as f:
            f.write(b"not a picture")
        self.files = [self.good[0], self.bad, self.good[1]]
        self.system = system_with(state_dir=self.path("state"))

    def path(self, name):
        return os.path.join(self.folder, name)

    def cli(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = self.system["interface"].main(["run", BLOCK, *args])
        return code, out.getvalue(), err.getvalue()

    def made(self, folder="out"):
        return sorted(os.listdir(self.path(folder))) if os.path.isdir(self.path(folder)) else []

    def test_the_run_stops_at_the_first_failure_without_it(self):
        code, _, err = self.cli(*self.files, "-o", self.path("out") + os.sep)
        self.assertEqual(code, 1)
        self.assertEqual(self.made(), [])
        self.assertIn("second.png", err)
        self.assertNotIn("objects", err)          # the person's file, not the copy in the store
        self.assertIn("--keep-going", err)

    def test_the_other_files_are_saved(self):
        code, _, err = self.cli(*self.files, "--keep-going", "-o", self.path("out") + os.sep)
        self.assertEqual(code, 1)
        self.assertEqual(self.made(), ["first.invert.png", "third.invert.png"])
        self.assertIn("1 of 3 files failed: second.png", err)

    def test_missing_and_wrong_kind_of_files_are_skipped_too(self):
        notes = self.path("notes.txt")
        with open(notes, "w", encoding="utf-8") as f:
            f.write("hello")
        code, _, err = self.cli(self.path("gone.png"), notes, self.good[0], "--keep-going",
                                "-o", self.path("out") + os.sep)
        self.assertEqual(code, 1)
        self.assertEqual(self.made(), ["first.invert.png"])
        self.assertIn("2 of 3 files failed: gone.png, notes.txt", err)

    def test_a_folder_stays_a_folder_when_only_one_file_works(self):
        code, _, _ = self.cli(self.good[0], self.bad, "--keep-going", "-o", self.path("results"))
        self.assertEqual(code, 1)
        self.assertEqual(self.made("results"), ["first.invert.png"])

    def test_success_exits_zero(self):
        code, _, err = self.cli(*self.good, "--keep-going", "-o", self.path("out") + os.sep)
        self.assertEqual((code, err), (0, ""))

    def test_a_mistake_in_the_request_still_stops_everything(self):
        code, _, err = self.cli(*self.good, "--keep-going", "--nonsense", "1")
        self.assertEqual(code, 1)
        self.assertEqual(err.count("setting.unknown"), 1)

    def test_no_files_is_still_an_error(self):
        code, _, err = self.cli("--keep-going")
        self.assertEqual(code, 1)
        self.assertIn("input.missing", err)

    def mcp(self, files, **arguments):
        spec = importlib.util.spec_from_file_location(
            "keep_going_mcp", os.path.join(ROOT, "interfaces", "interface-mcp", "src", "machine.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        server = module.MCP(self.system["pipeline"], self.system["registry"], self.system["runtime"], self.folder)
        return server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
            "name": "run", "arguments": {"target": BLOCK, "files": files, **arguments}}})["result"]

    def test_mcp_lists_results_and_failures(self):
        reply = self.mcp(["first.png", "second.png", "gone.png", "third.png"], keep_going=True)
        self.assertFalse(reply["isError"])
        data = reply["structuredContent"]
        self.assertEqual([os.path.basename(r["input"]) for r in data["results"]], ["first.png", "third.png"])
        self.assertEqual([os.path.basename(f["input"]) for f in data["failed"]], ["second.png", "gone.png"])
        self.assertTrue(all(f["code"] and f["message"] for f in data["failed"]))

    def test_mcp_is_an_error_when_nothing_works(self):
        for files in (["gone.png", "lost.png"], ["lost.png", "gone.png"]):
            with self.subTest(files=files):
                reply = self.mcp(files, keep_going=True)
                self.assertTrue(reply["isError"])
                data = reply["structuredContent"]
                self.assertEqual([os.path.basename(f["input"]) for f in data["failed"]], files)
                self.assertEqual(data["code"], data["failed"][0]["code"])
                for name in files:                       # a client that reads only the text sees each one
                    self.assertIn(name, reply["content"][0]["text"])

    def test_mcp_writes_nothing_on_failure_without_it(self):
        reply = self.mcp(["first.png", "second.png"])
        self.assertTrue(reply["isError"])
        self.assertEqual(self.made("cw-out"), [])


if __name__ == "__main__":
    unittest.main()
