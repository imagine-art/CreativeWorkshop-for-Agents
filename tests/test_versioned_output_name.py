import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assembly"))
from compose import compose  # noqa: E402

FIXTURE = str(ROOT / "conformance" / "fixtures" / "image" / "landscape.png")


class VersionedOutputNameTest(unittest.TestCase):
    def test_cli_and_mcp_drop_version_suffix_from_output_names(self):
        with tempfile.TemporaryDirectory() as folder:
            shutil.copyfile(FIXTURE, os.path.join(folder, "photo.png"))

            cli = compose(str(ROOT / "assembly" / "default.yaml"))["interface"]
            with contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(cli.main(["run", "image.adjust.invert@1", os.path.join(folder, "photo.png")]), 0)
            self.assertIn(os.path.join(folder, "photo.invert.png"), out.getvalue())
            self.assertFalse(os.path.exists(os.path.join(folder, "photo.invert@1.png")))

            mcp = compose(str(ROOT / "assembly" / "mcp.yaml"))["interface"]
            mcp.workspace = os.path.realpath(folder)
            reply = mcp.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {
                "name": "run", "arguments": {"target": "image.adjust.invert@1", "files": ["photo.png"],
                                             "output_dir": "out"}}})
            data = reply["result"]["structuredContent"]
            self.assertFalse(reply["result"].get("isError"), data)
            self.assertEqual(os.path.basename(data["results"][0]["output"]), "photo.invert.png")

    def test_mcp_distinguishes_a_raw_string_from_a_missing_versioned_target(self):
        mcp = compose(str(ROOT / "assembly" / "mcp.yaml"))["interface"]
        with tempfile.TemporaryDirectory() as folder:
            mcp.workspace = os.path.realpath(folder)
            shutil.copyfile(FIXTURE, os.path.join(folder, "photo.png"))
            args = {"target": "image.does_not_exist@1", "files": ["photo.png"], "output_dir": "out"}
            line = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                               "params": {"name": "run", "arguments": args}})

            # handle expects a decoded object. Only handle_line reads the wire format.
            invalid = mcp.handle(line)
            self.assertIsNone(invalid["id"])
            self.assertEqual(invalid["error"]["code"], -32600)

            reply = mcp.handle_line(line)
            self.assertEqual(reply["id"], 2)
            self.assertTrue(reply["result"]["isError"])
            self.assertEqual(reply["result"]["structuredContent"]["code"], "block.unknown")
            self.assertEqual(os.listdir(folder), ["photo.png"])


if __name__ == "__main__":
    unittest.main()
