from fractions import Fraction as F
from pathlib import Path
import tempfile
import unittest

from edit_inputs import Edit, Span, Track
from edit_writer import media_url, write_checked
from test_inputs import media


class WriterTests(unittest.TestCase):
    def test_windows_and_bundle_path_text(self):
        raw = r"C:\Camera A\گفت‌وگو.mov"
        self.assertEqual(media_url("resolve", raw, False), "C:/Camera A/گفت‌وگو.mov")
        self.assertEqual(media_url("premiere", raw, False),
                         "file:///C:/Camera%20A/%DA%AF%D9%81%D8%AA%E2%80%8C%D9%88%DA%AF%D9%88.mov")
        for target in ("resolve", "premiere"):
            self.assertEqual(media_url(target, "media/Camera A/گفت‌وگو.mov", True), "media/Camera A/گفت‌وگو.mov")

    def test_exact_roundtrip_two_tracks_marker_gap_and_linear_speed(self):
        with tempfile.TemporaryDirectory() as root:
            for rate, start in ((F(24000, 1001), "01:00:00:00"), (F(30000, 1001), "01:00:00;00")):
                with self.subTest(rate=rate):
                    edit = Edit("گفت‌وگو", [
                        Track("video", "Picture", [Span("camera", F(12, rate), F(30, rate), F(48, rate), F(2))]),
                        Track("audio", "Sound", [Span("mic", F(0), F(48048, 48000), F(96096, 48000))]),
                    ], [(F(24, rate), "Review")])
                    sources = {"camera": media(fps=rate), "mic": media(fps=None)}
                    urls = {"camera": "media/Camera A/گفت‌وگو.mov", "mic": "media/Room mic.wav"}
                    a, b = Path(root) / "a.otio", Path(root) / "b.otio"
                    write_checked(a, edit, sources, urls, rate, start)
                    write_checked(b, edit, sources, urls, rate, start)
                    self.assertEqual(a.read_bytes(), b.read_bytes())
