import json
import os
import struct
import sys
import tempfile
import unittest
import zlib

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import adapter  # noqa: E402


def _make_png(path):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", 16, 16, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\x40\x80\xc0" * 16 for _ in range(16))
    data = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    with open(path, "wb") as f:
        f.write(data)


class TestC2paAdapter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.png = os.path.join(self.tmp.name, "art.png")
        _make_png(self.png)

    def tearDown(self):
        self.tmp.cleanup()

    def test_partial_credentials_never_select_a_test_signer(self):
        for key in ("cert_path", "key_path"):
            with self.assertRaisesRegex(ValueError, "cert_path and key_path"):
                adapter.invoke({
                    "capability": "media.provenance.sign@1",
                    "inputs": {"file": {"path": self.png}},
                    "settings": {key: "provided.pem"},
                    "output_dir": self.tmp.name,
                })

    def test_unreadable_input_is_not_an_unsigned_asset(self):
        with self.assertRaises(FileNotFoundError):
            adapter.invoke({
                "capability": "media.provenance.verify@1",
                "inputs": {"file": {"path": self.png + ".missing"}},
                "output_dir": self.tmp.name,
            })

    def test_verify_unsigned_then_sign_and_verify(self):
        out_dir = os.path.join(self.tmp.name, "out")
        os.makedirs(out_dir)

        r0 = adapter.invoke({
            "capability": "media.provenance.verify@1",
            "inputs": {"file": {"path": self.png, "format": "png"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(r0["outputs"]["report"]["path"], encoding="utf-8") as f:
            rep0 = json.load(f)
        self.assertFalse(rep0["has_manifest"])

        rs = adapter.invoke({
            "capability": "media.provenance.sign@1",
            "inputs": {"file": {"path": self.png, "format": "png"}},
            "settings": {"title": "Studio Render", "claim_by": "CreativeWorkshop"},
            "output_dir": out_dir,
        })
        signed = rs["outputs"]["file"]["path"]
        self.assertTrue(os.path.isfile(signed))

        r1 = adapter.invoke({
            "capability": "media.provenance.verify@1",
            "inputs": {"file": {"path": signed, "format": "png"}},
            "settings": {},
            "output_dir": out_dir,
        })
        with open(r1["outputs"]["report"]["path"], encoding="utf-8") as f:
            rep1 = json.load(f)
        self.assertTrue(rep1["has_manifest"])
        self.assertEqual(rep1["title"], "Studio Render")


if __name__ == "__main__":
    unittest.main()
