import json
import os
import shutil
import struct
import sys
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer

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

    def _png_with_remote_manifest(self, url):
        """A picture without credentials of its own. Its XMP says that they are at a web address."""
        xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
               '<rdf:Description rdf:about="" xmlns:dcterms="http://purl.org/dc/terms/" '
               f'dcterms:provenance="{url}"/></rdf:RDF></x:xmpmeta>')
        data = b"XML:com.adobe.xmp" + bytes(5) + xmp.encode("utf-8")
        chunk = struct.pack(">I", len(data)) + b"iTXt" + data + struct.pack(">I", zlib.crc32(b"iTXt" + data))
        with open(self.png, "rb") as f:
            png = f.read()
        path = os.path.join(self.tmp.name, "remote.png")
        with open(path, "wb") as f:
            f.write(png[:33] + chunk + png[33:])      # after the signature and the header chunk
        return path

    def test_a_file_cannot_make_the_tool_open_a_web_address(self):
        asked = []

        class Recorder(BaseHTTPRequestHandler):
            def do_GET(self):
                asked.append(self.path)
                self.send_error(404)

            def log_message(self, *args):
                pass

        server = HTTPServer(("127.0.0.1", 0), Recorder)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/manifest"
        source = self._png_with_remote_manifest(url)

        def run(capability, **settings):
            return adapter.invoke({"capability": capability, "inputs": {"file": {"path": source}},
                                   "settings": settings, "output_dir": self.tmp.name})["outputs"]

        report = run("media.provenance.verify@1")["report"]
        self.assertEqual(asked, [])
        with open(report["path"], encoding="utf-8") as f:
            payload = json.load(f)
        self.assertEqual((payload["has_manifest"], payload["status"]), (False, "remote_manifest"))
        self.assertEqual(payload["remote_manifest_url"], url)
        self.assertFalse(report["props"]["has_manifest"])

        for action in ("c2pa.created", "c2pa.opened", "c2pa.edited"):
            with self.subTest(action=action):
                signed = run("media.provenance.sign@1", action=action)["file"]["path"]
                self.assertEqual(asked, [])
                with adapter.c2pa.Reader(signed) as reader:
                    self.assertTrue(json.loads(reader.json())["active_manifest"])

    def test_opened_action_signs_with_the_source_as_parent(self):
        signed = adapter.invoke({
            "capability": "media.provenance.sign@1",
            "inputs": {"file": {"path": self.png}},
            "settings": {"action": "c2pa.opened"},
            "output_dir": self.tmp.name,
        })["outputs"]["file"]["path"]
        with adapter.c2pa.Reader(signed) as reader:
            raw = json.loads(reader.json())
        parent = raw["manifests"][raw["active_manifest"]]["ingredients"][0]
        self.assertEqual((parent["relationship"], parent["title"]), ("parentOf", "art.png"))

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

    def test_sign_follows_the_content_not_the_extension(self):
        mislabeled = os.path.join(self.tmp.name, "photo.jpg")
        shutil.copyfile(self.png, mislabeled)
        signed = adapter.invoke({
            "capability": "media.provenance.sign@1",
            "inputs": {"file": {"path": mislabeled}},
            "settings": {},
            "output_dir": self.tmp.name,
        })["outputs"]["file"]
        self.assertEqual((signed["format"], signed["props"]["width"]), ("png", 16))


if __name__ == "__main__":
    unittest.main()
