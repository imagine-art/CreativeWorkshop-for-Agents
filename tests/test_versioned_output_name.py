import contextlib
import io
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


    def test_mcp_handles_missing_target_gracefully(self):
        mcp = compose(str(ROOT / "assembly" / "mcp.yaml"))["interface"]
        with tempfile.TemporaryDirectory() as folder:
            mcp.workspace = os.path.realpath(folder)
            reply = mcp.handle(
                '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"run","arguments":{"target":"image.does_not_exist@1","files":[],"output_dir":"out"}}}'
            )
            self.assertIn("error", reply)
            self.assertEqual(reply["error"]["code"], -32600)

if __name__ == "__main__":
    unittest.main()
