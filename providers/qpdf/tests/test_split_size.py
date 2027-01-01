"""Tests for document.pdf.split-size in the qpdf provider."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile

import pikepdf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")


def _make_heavy_pdf(path, page_count=6, payload_bytes=22000):
    """Create a multi-page PDF with incompressible random-looking stream payloads per page."""
    pdf = pikepdf.Pdf.new()
    for i in range(page_count):
        # Deterministic pseudo-random bytes so Flate compression cannot shrink them away.
        state = (i + 1) * 0x9E3779B9
        buf = bytearray(payload_bytes)
        for j in range(payload_bytes):
            state = (1664525 * state + 1013904223) & 0xFFFFFFFF
            buf[j] = (state >> 16) & 0xFF
        page = pdf.add_blank_page(page_size=(612, 792))
        stream = pikepdf.Stream(pdf, bytes(buf))
        stream.Type, stream.Subtype = pikepdf.Name.XObject, pikepdf.Name.Image
        stream.Width, stream.Height = payload_bytes, 1
        stream.ColorSpace, stream.BitsPerComponent = pikepdf.Name.DeviceGray, 8
        page.Contents = pdf.make_stream(f"q 612 0 0 792 0 0 cm /Blob{i} Do Q".encode())
        page.obj["/Resources"] = pikepdf.Dictionary({
            "/XObject": pikepdf.Dictionary({f"/Blob{i}": stream})
        })
    pdf.save(path, deterministic_id=True)
    pdf.close()


class SplitSizeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def invoke(self, pdf_path, settings):
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "document.pdf.split-size@1",
                "settings": settings,
                "inputs": {"document": {"path": pdf_path, "format": "pdf"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            },
        }
        env = {**os.environ, "PYTHONUTF8": "1"}
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_splits_into_parts_under_budget(self):
        src = os.path.join(self.tmp, "heavy.pdf")
        _make_heavy_pdf(src, page_count=6, payload_bytes=20000)

        resp = self.invoke(src, {"max_size_kb": 50, "prefix": "chunk"})
        out = resp["result"]["outputs"]["archive"]
        self.assertGreaterEqual(out["props"]["parts"], 3)
        self.assertEqual(out["props"]["pages"], 6)
        self.assertEqual(out["props"]["oversized_parts"], 0)

        total_pages = 0
        with zipfile.ZipFile(out["path"], "r") as zf:
            names = zf.namelist()
            self.assertIn("manifest.json", names)
            manifest = json.loads(zf.read("manifest.json"))
            self.assertEqual(manifest["total_pages"], 6)
            for entry in manifest["parts"]:
                self.assertTrue(entry["filename"].startswith("chunk_"))
                data = zf.read(entry["filename"])
                self.assertLessEqual(len(data), 50 * 1024)
                with pikepdf.open(io.BytesIO(data)) as part_pdf:
                    total_pages += len(part_pdf.pages)
                    self.assertEqual(len(part_pdf.pages), entry["page_count"])
        self.assertEqual(total_pages, 6)

    def test_only_drawn_images_count_toward_the_budget(self):
        src = os.path.join(self.tmp, "scans.pdf")
        shared = os.path.join(self.tmp, "shared.pdf")
        _make_heavy_pdf(src, page_count=3, payload_bytes=20000)
        with pikepdf.open(src) as pdf:
            images = {k: v for page in pdf.pages for k, v in page.Resources.XObject.items()}
            resources = pdf.make_indirect(pikepdf.Dictionary(XObject=pikepdf.Dictionary(images)))
            for page in pdf.pages:
                page.Resources = resources
            pdf.save(shared)
        for budget, count in ((32, 3), (48, 2)):
            out = self.invoke(shared, {"max_size_kb": budget, "strict": True})["result"]["outputs"]["archive"]
            self.assertEqual(out["props"]["parts"], count)
            with zipfile.ZipFile(out["path"]) as parts:
                number = 0
                for name in sorted(n for n in parts.namelist() if n.endswith(".pdf")):
                    data = parts.read(name)
                    self.assertLessEqual(len(data), budget * 1024)
                    with pikepdf.open(io.BytesIO(data)) as part:
                        for page in part.pages:
                            key = f"/Blob{number}"
                            self.assertIn(key, page.Resources.XObject)
                            self.assertIn(f"{key} Do".encode(), page.Contents.read_bytes())
                            number += 1
                self.assertEqual(number, 3)

    def test_documents_that_fit_are_kept_byte_for_byte(self):
        for fixture in ("form.pdf", "attachments.pdf"):
            with self.subTest(fixture=fixture):
                path = os.path.join(ROOT, "conformance", "fixtures", "document", fixture)
                out = self.invoke(path, {})["result"]["outputs"]["archive"]
                with open(path, "rb") as src, zipfile.ZipFile(out["path"]) as parts:
                    self.assertEqual(parts.read("part_001.pdf"), src.read())

    def test_a_split_keeps_the_fields_on_their_page(self):
        path = os.path.join(self.tmp, "long-form.pdf")
        heavy = os.path.join(self.tmp, "heavy.pdf")
        _make_heavy_pdf(heavy, page_count=1, payload_bytes=30000)
        fixture = os.path.join(ROOT, "conformance", "fixtures", "document", "form.pdf")
        with pikepdf.open(fixture) as pdf, pikepdf.open(heavy) as extra:
            pdf.pages.append(extra.pages[0])
            pdf.save(path)
        out = self.invoke(path, {"max_size_kb": 16})["result"]["outputs"]["archive"]
        with zipfile.ZipFile(out["path"]) as parts:
            with pikepdf.open(io.BytesIO(parts.read("part_001.pdf"))) as first:
                self.assertEqual(len(first.Root.AcroForm.Fields), 6)
            with pikepdf.open(io.BytesIO(parts.read("part_002.pdf"))) as second:
                self.assertFalse(second.Root.get("/AcroForm", {}).get("/Fields"))

    def test_large_document_with_embedded_files_is_refused(self):
        path = os.path.join(self.tmp, "files.pdf")
        fixture = os.path.join(ROOT, "conformance", "fixtures", "document", "attachments.pdf")
        with pikepdf.open(fixture) as pdf:
            pdf.attachments["large.bin"] = os.urandom(20000)
            pdf.save(path)
        reply = self.invoke(path, {"max_size_kb": 16})
        self.assertIn("attachment", reply["error"]["message"].lower())

    def test_split_refuses_to_rewrite_protected_documents(self):
        heavy = os.path.join(self.tmp, "large.pdf")
        path = os.path.join(self.tmp, "protected.pdf")
        _make_heavy_pdf(heavy, page_count=2, payload_bytes=30000)
        with pikepdf.open(heavy) as pdf:
            pdf.save(path, encryption=pikepdf.Encryption(owner="owner", user=""))
            self.assertIn("encryption", self.invoke(path, {"max_size_kb": 16})["error"]["message"])
            pdf.Root.Perms = pikepdf.Dictionary()
            pdf.save(path)
            self.assertIn("signature", self.invoke(path, {"max_size_kb": 16})["error"]["message"])

    def test_whole_pdf_fits_in_single_part(self):
        src = os.path.join(self.tmp, "small.pdf")
        _make_heavy_pdf(src, page_count=3, payload_bytes=2000)

        resp = self.invoke(src, {"max_size_kb": 512, "include_manifest": False})
        out = resp["result"]["outputs"]["archive"]
        self.assertEqual(out["props"]["parts"], 1)
        with zipfile.ZipFile(out["path"], "r") as zf:
            self.assertEqual(zf.namelist(), ["part_001.pdf"])

    def test_oversized_single_page_non_strict_and_strict(self):
        src = os.path.join(self.tmp, "giant_page.pdf")
        _make_heavy_pdf(src, page_count=2, payload_bytes=30000)

        # Non-strict emits oversized single-page parts and flags them in manifest.
        resp = self.invoke(src, {"max_size_kb": 16, "strict": False})
        out = resp["result"]["outputs"]["archive"]
        self.assertEqual(out["props"]["parts"], 2)
        self.assertEqual(out["props"]["oversized_parts"], 2)

        # Strict rejects when a single page exceeds max_size_kb.
        err_resp = self.invoke(src, {"max_size_kb": 16, "strict": True})
        self.assertIn("error", err_resp)
        self.assertIn("exceeding max_size_kb", err_resp["error"]["message"])

    def test_deterministic_zip_bytes(self):
        src = os.path.join(self.tmp, "det.pdf")
        _make_heavy_pdf(src, page_count=4, payload_bytes=18000)
        a = self.invoke(src, {"max_size_kb": 45})["result"]["outputs"]["archive"]["path"]
        b = self.invoke(src, {"max_size_kb": 45})["result"]["outputs"]["archive"]["path"]
        with open(a, "rb") as fa, open(b, "rb") as fb:
            self.assertEqual(fa.read(), fb.read())


if __name__ == "__main__":
    unittest.main()
