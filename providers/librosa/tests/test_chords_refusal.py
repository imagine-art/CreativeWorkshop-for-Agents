"""A recording without chords is a fine file, so the advice must not call it invalid."""
import json
import os
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile

ADAPTER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "adapter.py")


class ChordsRefusal(unittest.TestCase):
    def test_the_advice_is_to_choose_music_with_chords(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tone.wav")
            soundfile.write(path, 0.5 * np.sin(2 * np.pi * 440 * np.arange(22050 * 3) / 22050), 22050)
            request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
                "capability": "audio.analyze.chords@1", "settings": {},
                "inputs": {"audio": {"path": path, "format": "wav"}}, "output_dir": tmp}}
            reply = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                   capture_output=True, text=True, encoding="utf-8").stdout
            error = json.dumps(json.loads(reply)["error"])
            self.assertIn("audio.no-chords", error)
            self.assertNotIn("valid audio file", error)


if __name__ == "__main__":
    unittest.main()
