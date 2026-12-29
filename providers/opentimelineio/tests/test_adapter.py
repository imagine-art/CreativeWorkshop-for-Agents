"""Provider CI entry point."""

import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]

from test_time import TimeTests
from test_inputs import InputTests
from test_writer import WriterTests
from test_bundle import BundleTests
from test_media import MediaTests


class ProtocolTests(unittest.TestCase):
    def test_malformed_requests_get_an_error_and_the_provider_keeps_answering(self):
        invoke = {"capability": "video.timeline.export-edit@1"}
        bad = [{"id": 1, "method": "invoke", "params": params} for params in (
            [], [1], "text", 7, False, {}, invoke, {**invoke, "inputs": None, "settings": None, "output_dir": None},
            {**invoke, "inputs": [], "settings": {}, "output_dir": "."})]
        bad += [{"id": 1}, {"id": 1, "method": ["describe"]}, {"id": 1, "method": "describe", "params": []}]
        lines = [json.dumps(request) for request in bad] + ["[]", "null", "3", "{"]
        lines.append(json.dumps({"id": "last", "method": "describe"}))
        done = subprocess.run([sys.executable, "-I", str(ROOT / "src" / "adapter.py")], input="\n".join(lines) + "\n",
                              capture_output=True, text=True, encoding="utf-8", timeout=60)
        replies = [json.loads(line) for line in done.stdout.splitlines()]
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(len(replies), len(lines))
        for reply in replies[:-1]:
            self.assertIn("error", reply)
        self.assertEqual([reply["id"] for reply in replies[:len(bad)]], [1] * len(bad))
        self.assertEqual((replies[-1]["id"], replies[-1]["result"]["provider"]), ("last", "opentimelineio"))


if __name__ == "__main__":
    unittest.main()
