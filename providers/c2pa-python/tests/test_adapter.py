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

    def _credentials(self, key, *, form=None, password=None):
        """A certificate chain for a key, in files as a certificate authority hands them over."""
        from unittest.mock import patch
        from cryptography.hazmat.primitives import serialization
        real, made = adapter.ec.generate_private_key, []

        def generate(curve):
            made.append(real(curve) if not made else key)
            return made[-1]

        with patch.object(adapter.ec, "generate_private_key", generate):
            chain, _ = adapter._ephemeral_cert_and_key()
        lock = serialization.BestAvailableEncryption(password) if password else serialization.NoEncryption()
        paths = {"cert_path": os.path.join(self.tmp.name, "chain.pem"), "key_path": os.path.join(self.tmp.name, "key.pem")}
        for path, data in ((paths["cert_path"], chain), (paths["key_path"], key.private_bytes(
                serialization.Encoding.PEM, form or serialization.PrivateFormat.PKCS8, lock))):
            with open(path, "wb") as f:
                f.write(data)
        return paths

    def _sign(self, settings):
        return adapter.invoke({"capability": "media.provenance.sign@1", "inputs": {"file": {"path": self.png}},
                               "settings": settings, "output_dir": self.tmp.name})["outputs"]["file"]["path"]

    def test_signs_with_every_kind_of_certificate_that_the_standard_allows(self):
        from cryptography.hazmat.primitives.asymmetric import ec, ed25519, rsa
        from cryptography.hazmat.primitives.serialization import PrivateFormat
        old = PrivateFormat.TraditionalOpenSSL
        for name, key, form in (("Es256", ec.generate_private_key(ec.SECP256R1()), None),
                                ("Es256", ec.generate_private_key(ec.SECP256R1()), old),
                                ("Es384", ec.generate_private_key(ec.SECP384R1()), None),
                                ("Es512", ec.generate_private_key(ec.SECP521R1()), None),
                                ("Ed25519", ed25519.Ed25519PrivateKey.generate(), None),
                                ("Ps256", rsa.generate_private_key(65537, 2048), None),
                                ("Ps256", rsa.generate_private_key(65537, 3072), old)):
            with self.subTest(name=name, form=form):
                with adapter.c2pa.Reader(self._sign(self._credentials(key, form=form))) as reader:
                    raw = json.loads(reader.json())
                self.assertEqual(raw["validation_state"], "Valid", raw.get("validation_status"))
                self.assertEqual(raw["manifests"][raw["active_manifest"]]["signature_info"]["alg"], name)

    def test_credentials_that_cannot_sign_say_why(self):
        from cryptography.hazmat.primitives.asymmetric import ec
        key = ec.generate_private_key(ec.SECP256R1())
        with self.assertRaisesRegex(ValueError, "has a password"):
            self._sign(self._credentials(key, password=b"secret"))
        with self.assertRaisesRegex(ValueError, "P-256, P-384 or P-521"):
            self._sign(self._credentials(ec.generate_private_key(ec.SECP256K1())))
        paths = self._credentials(key)
        with open(paths["key_path"], "wb") as f:
            f.write(adapter._ephemeral_cert_and_key()[1])
        with self.assertRaisesRegex(ValueError, "does not belong"):
            self._sign(paths)
        with self.assertRaisesRegex(ValueError, "private key in PEM form"):
            self._sign({**paths, "key_path": paths["cert_path"]})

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

    def _run(self, capability, path, **settings):
        return adapter.invoke({"capability": capability, "inputs": {"file": {"path": path}},
                               "settings": settings, "output_dir": self.tmp.name})["outputs"]

    def _verify(self, path):
        report = self._run("media.provenance.verify@1", path)["report"]
        with open(report["path"], encoding="utf-8") as f:
            return json.load(f), report["props"]

    def _change_a_pixel(self, path):
        """Edit the picture and keep the credentials. The PNG itself stays correct."""
        with open(path, "rb") as f:
            data = f.read()
        start = data.index(b"IDAT")
        size, = struct.unpack(">I", data[start - 4:start])
        pixels = bytearray(zlib.decompress(data[start + 4:start + 4 + size]))
        pixels[1] ^= 0xFF
        body = b"IDAT" + zlib.compress(bytes(pixels))
        changed = os.path.join(self.tmp.name, "changed.png")
        with open(changed, "wb") as f:
            f.write(data[:start - 4] + struct.pack(">I", len(body) - 4) + body + struct.pack(">I", zlib.crc32(body))
                    + data[start + 8 + size:])
        return changed

    def test_a_file_changed_after_signing_is_invalid(self):
        signed = self._run("media.provenance.sign@1", self.png)["file"]["path"]
        intact, props = self._verify(signed)
        self.assertEqual((intact["status"], intact["valid"], intact["problems"]), ("present", True, []))
        self.assertEqual((props["valid"], props.get("warnings")), (True, None))

        changed, props = self._verify(self._change_a_pixel(signed))
        self.assertTrue(changed["has_manifest"])
        self.assertEqual((changed["status"], changed["valid"]), ("invalid", False))
        self.assertEqual(changed["problems"], ["the file was changed after it was signed"])
        self.assertEqual((props["status"], props["valid"]), ("invalid", False))
        self.assertIn("changed after it was signed", props["warnings"][0])

    def test_a_valid_signature_does_not_make_the_signer_trusted(self):
        signed = self._run("media.provenance.sign@1", self.png)["file"]["path"]
        report, props = self._verify(signed)
        self.assertEqual((report["valid"], report["trusted"], props["trusted"]), (True, False, False))
        self.assertEqual((report["signer_name"], report["organization"]),
                         ("CreativeWorkshop Local Signer", "CreativeWorkshop"))

    def test_an_unsigned_file_is_not_valid(self):
        report, props = self._verify(self.png)
        self.assertEqual((report["status"], report["valid"], report["trusted"]), ("no_manifest", False, False))
        self.assertNotIn("warnings", props)

    def test_claim_by_is_recorded_and_reported(self):
        for given, recorded in (("Studio North", "Studio North"), ("  ", "CreativeWorkshop"), (None, "CreativeWorkshop")):
            with self.subTest(claim_by=given):
                settings = {} if given is None else {"claim_by": given}
                signed = self._run("media.provenance.sign@1", self.png, **settings)["file"]["path"]
                self.assertEqual(self._verify(signed)[0]["claim_generator"], recorded)

    def test_the_older_way_to_name_the_claim_generator_is_still_read(self):
        self.assertEqual(adapter._made_with({"claim_generator": "Camera/1.0"}), "Camera/1.0")
        self.assertIsNone(adapter._made_with({}))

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
