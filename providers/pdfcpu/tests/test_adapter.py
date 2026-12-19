"""Provider tests for pdfcpu adapter, run inside its isolated environment."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")


class PdfcpuTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        bin_dir = os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
        env = {**os.environ, "CW_BIN_DIR": bin_dir}
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def invoke(self, cap, pdf_path=SAMPLE_PDF, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        return self.call({"method": "invoke", "params": {
            "capability": cap, "settings": settings or {},
            "inputs": {"document": {"path": pdf_path, "format": "pdf"}},
            "output_dir": out_dir,
        }})[0]

    def test_describe(self):
        res = self.call({"method": "describe"})[0]["result"]
        self.assertEqual(res["provider"], "pdfcpu")
        self.assertEqual(len(res["bindings"]), 11)

    def test_extract_and_delete_pages(self):
        ext = self.invoke("document.pdf.extract-pages@1", settings={"pages": "1"})["result"]["outputs"]["document"]
        self.assertEqual(ext["props"]["pages"], 1)

        dele = self.invoke("document.pdf.delete-pages@1", settings={"pages": "2"})["result"]["outputs"]["document"]
        self.assertEqual(dele["props"]["pages"], 1)

    def test_encrypt_then_decrypt_roundtrip(self):
        enc = self.invoke("document.pdf.encrypt@1", settings={"user_password": "pw1", "owner_password": "pw2"})
        enc_path = enc["result"]["outputs"]["document"]["path"]
        self.assertTrue(enc["result"]["outputs"]["document"]["props"]["encrypted"])

        dec = self.invoke("document.pdf.decrypt@1", pdf_path=enc_path, settings={"password": "pw1"})
        self.assertTrue(dec["result"]["outputs"]["document"]["props"]["was_encrypted"])
        self.assertEqual(dec["result"]["outputs"]["document"]["props"]["pages"], 2)

    def test_rotate_watermark_page_numbers_and_read_form(self):
        for cap, s in (
            ("document.pdf.rotate@1", {"degrees": 90, "pages": ""}),
            ("document.pdf.watermark@1", {"text": "CONFIDENTIAL", "opacity": 0.25, "on_top": True}),
            ("document.pdf.page-numbers@1", {"format": "Page %p of %P", "position": "bc"}),
        ):
            res = self.invoke(cap, settings=s)
            self.assertIn("result", res, (cap, res))
            self.assertEqual(res["result"]["outputs"]["document"]["props"]["pages"], 2)

        frm = self.invoke("document.pdf.read-form@1")
        self.assertEqual(frm["result"]["outputs"]["fields"]["props"]["field_count"], 0)

    def test_merge_includes_only_requested_files(self):
        for extras, count in (("", 1), (SAMPLE_PDF, 2)):
            merged = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": extras})
            props = merged["result"]["outputs"]["document"]["props"]
            self.assertEqual(props["pages"], 2 * count)
            self.assertEqual(props["merged_files"], count)

    def test_read_form_does_not_hide_pdf_errors(self):
        malformed = os.path.join(self.tmp, "broken.pdf")
        with open(malformed, "wb") as f:
            f.write(b"bad PDF")
        response = self.invoke("document.pdf.read-form@1", pdf_path=malformed)
        self.assertEqual(response["error"]["data"]["code"], "provider.failed")


if __name__ == "__main__":
    unittest.main()
