"""Provider tests for strict archival PDF conversion."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import pikepdf
from pikepdf import pdfa
from pdfminer.high_level import extract_text


ROOT = Path(__file__).resolve().parents[3]
ADAPTER = Path(__file__).resolve().parents[1] / "src" / "adapter.py"
FIXTURE = ROOT / "conformance" / "fixtures" / "document" / "archive-source.pdf"


class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests, isolated_path=False):
        payload = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n"
                          for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        if isolated_path:
            env["PATH"] = str(Path(sys.executable).parent)
        proc = subprocess.run([sys.executable, "-I", "-X", "utf8", str(ADAPTER)],
                              input=payload, capture_output=True, text=True, encoding="utf-8", env=env)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return [json.loads(line) for line in proc.stdout.splitlines()]

    def request(self, path, folder):
        return {"method": "invoke", "params": {"capability": "document.pdf.to-pdfa@1",
                "inputs": {"document": {"path": str(path), "format": "pdf"}},
                "settings": {}, "output_dir": str(folder)}}

    def archive(self, path=FIXTURE, *, isolated_path=False):
        folder = Path(tempfile.mkdtemp(dir=self.tmp))
        reply = self.call(self.request(path, folder), isolated_path=isolated_path)[0]
        return reply, folder

    def variant(self, edit, name="variant.pdf"):
        path = self.tmp / name
        with pikepdf.open(FIXTURE) as pdf:
            edit(pdf)
            pdf.save(path)
        return path

    def assert_refused(self, path, message):
        response, folder = self.archive(path)
        self.assertIn(message, response["error"]["message"])
        self.assertFalse((folder / "archive.pdf").exists())

    def test_mixed_document_preserves_text_image_bytes_link_and_source(self):
        digest = hashlib.sha256(FIXTURE.read_bytes()).digest()
        reply, folder = self.archive(isolated_path=True)
        output = reply["result"]["outputs"]["document"]
        self.assertEqual(output["props"]["pdfa_profile"], "PDF/A-2b")
        self.assertEqual(output["props"]["pages"], 2)
        self.assertFalse(output["props"]["already_compliant"])
        self.assertFalse(pdfa.validate_written(FIXTURE, "2b").passed)
        path = folder / "archive.pdf"
        self.assertTrue(pdfa.validate_written(path, "2b").passed)
        with pikepdf.open(path) as pdf:
            self.assertEqual(str(pdf.pages[0].obj.Annots[0].A.URI), "https://example.org")
            self.assertFalse(pdf.is_encrypted)
        # Text extraction uses the converter's dependency; the actual image
        # stream and digital page content are also checked without rendering.
        for i, expected in enumerate(("Archive sample", "")):
            self.assertEqual(extract_text(str(FIXTURE), page_numbers=[i]).strip(), expected)
            self.assertEqual(extract_text(str(path), page_numbers=[i]).strip(), expected)
        with pikepdf.open(FIXTURE) as source, pikepdf.open(path) as marked:
            self.assertEqual(len(source.pages), len(marked.pages))
            self.assertEqual(source.pages[0].obj.Contents.read_bytes(),
                             marked.pages[0].obj.Contents.read_bytes())
            self.assertEqual(source.pages[1].obj.Resources.XObject.image.read_raw_bytes(),
                             marked.pages[1].obj.Resources.XObject.image.read_raw_bytes())
            for a, b in zip(source.pages, marked.pages):
                self.assertEqual(list(a.mediabox), list(b.mediabox))
        self.assertEqual(hashlib.sha256(FIXTURE.read_bytes()).digest(), digest)

    def test_already_compliant_pdf_is_copied_without_rewriting(self):
        reply, folder = self.archive()
        path = Path(reply["result"]["outputs"]["document"]["path"])
        copied, other = self.archive(path)
        self.assertTrue(copied["result"]["outputs"]["document"]["props"]["already_compliant"])
        self.assertEqual(path.read_bytes(), (other / "archive.pdf").read_bytes())

    def test_unembedded_font_fails_closed_and_next_request_works(self):
        def change(pdf):
            page = pdf.pages[0]
            page.obj.Resources.Font = pikepdf.Dictionary(F1=pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)))
            page.obj.Contents = pdf.make_stream(b"BT /F1 12 Tf 20 120 Td (Unembedded) Tj ET")
        source = self.variant(change, "unembedded.pdf")
        a, b = [Path(tempfile.mkdtemp(dir=self.tmp)) for _ in range(2)]
        first, second = self.call(self.request(source, a), self.request(FIXTURE, b))
        self.assertIn("could not be confirmed", first["error"]["message"])
        self.assertFalse((a / "archive.pdf").exists())
        self.assertIn("result", second)
        self.assertTrue(pdfa.validate_written(b / "archive.pdf", "2b").passed)

    def test_rejects_forms_signatures_attachments_and_active_actions(self):
        for key, obj, message in (
            ("/AcroForm", pikepdf.Dictionary(Fields=pikepdf.Array([])), "interactive or signed"),
            ("/Perms", pikepdf.Dictionary(), "interactive or signed"),
            ("/OpenAction", pikepdf.Dictionary(S=pikepdf.Name.JavaScript, JS=pikepdf.String("example")), "active actions"),
            ("/OutputIntents", pikepdf.Array([]), "output colour profile"),
        ):
            with self.subTest(key=key):
                path = self.variant(lambda pdf: pdf.Root.__setitem__(key, obj), key[1:] + ".pdf")
                self.assert_refused(path, message)
        def add_attachment(pdf):
            pdf.attachments["note.txt"] = b"synthetic attachment"
        self.assert_refused(self.variant(add_attachment, "attachment.pdf"), "attached files")

    def test_hidden_link_and_other_annotation_refused(self):
        def hidden(pdf):
            pdf.pages[0].obj.Annots[0].F = 2
        self.assert_refused(self.variant(hidden), "hidden or unsupported link")
        def note(pdf):
            pdf.pages[0].obj.Annots.append(pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Text,
                Rect=pikepdf.Array([1, 1, 15, 15]), Contents=pikepdf.String("note"))))
        self.assert_refused(self.variant(note, "note.pdf"), "non-link annotation")

    def test_encrypted_pdf_refused_even_with_empty_user_password(self):
        for user, message in (("reader", "password-protected"), ("", "encrypted")):
            with self.subTest(user=user):
                path = self.tmp / ("locked.pdf" if user else "empty-password.pdf")
                with pikepdf.open(FIXTURE) as pdf:
                    pdf.save(path, encryption=pikepdf.Encryption(owner="owner", user=user, R=6))
                self.assert_refused(path, message)

    def test_pdfa_metadata_alone_does_not_make_a_pdf_already_compliant(self):
        def claim(pdf):
            with pdf.open_metadata(set_pikepdf_as_editor=False, update_docinfo=False) as metadata:
                metadata["pdfaid:part"] = "2"
                metadata["pdfaid:conformance"] = "B"
        source = self.variant(claim, "declared.pdf")
        self.assertFalse(pdfa.validate_written(source, "2b").passed)
        reply, folder = self.archive(source)
        self.assertFalse(reply["result"]["outputs"]["document"]["props"]["already_compliant"])
        self.assertTrue(pdfa.validate_written(folder / "archive.pdf", "2b").passed)

    def test_preserves_rotated_crop_and_trim_geometry(self):
        def geometry(pdf):
            page = pdf.pages[0]
            page.obj.Rotate = 90
            page.obj.CropBox = pikepdf.Array([10, 10, 300, 200])
            page.obj.TrimBox = pikepdf.Array([15, 15, 295, 195])
        source = self.variant(geometry, "rotated.pdf")
        reply, folder = self.archive(source)
        self.assertIn("result", reply)
        with pikepdf.open(folder / "archive.pdf") as pdf:
            page = pdf.pages[0]
            self.assertEqual(int(page.obj.Rotate), 90)
            self.assertEqual(list(page.cropbox), [10, 10, 300, 200])
            self.assertEqual(list(page.trimbox), [15, 15, 295, 195])

    def test_source_cannot_be_overwritten_by_output_path(self):
        path = self.tmp / "archive.pdf"
        shutil.copyfile(FIXTURE, path)
        digest = hashlib.sha256(path.read_bytes()).digest()
        response = self.call(self.request(path, self.tmp))[0]
        self.assertIn("separate output directory", response["error"]["message"])
        self.assertEqual(hashlib.sha256(path.read_bytes()).digest(), digest)

    def test_preserves_existing_structure_of_compatible_tagged_pdf(self):
        def tag(pdf):
            root = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.StructTreeRoot))
            pdf.Root.StructTreeRoot = root
            pdf.Root.MarkInfo = pikepdf.Dictionary(Marked=True)
            pdf.Root.Lang = pikepdf.String("en-US")
            doc = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.StructElem,
                                                       S=pikepdf.Name.Document, P=root))
            root.K = doc
            children, parents = [], []
            for i, page in enumerate(pdf.pages):
                page.obj.StructParents = i
                role = pikepdf.Name.P if i == 0 else pikepdf.Name.Figure
                entry = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.StructElem, S=role,
                    P=doc, Pg=page.obj, K=0))
                if i == 1:
                    entry.Alt = pikepdf.String("Synthetic scan")
                data = page.obj.Contents.read_bytes()
                page.obj.Contents = pdf.make_stream(
                    str(role).encode("ascii") + b" <</MCID 0>> BDC\n" + data + b"\nEMC\n")
                children.append(entry)
                parents.extend([i, pikepdf.Array([entry])])
            del pdf.pages[0].obj["/Annots"]
            doc.K = pikepdf.Array(children)
            root.ParentTree = pdf.make_indirect(pikepdf.Dictionary(Nums=pikepdf.Array(parents)))
            root.ParentTreeNextKey = 2
        source = self.variant(tag, "tagged.pdf")
        reply, folder = self.archive(source)
        self.assertIn("result", reply)
        with pikepdf.open(folder / "archive.pdf") as pdf:
            self.assertTrue(pdf.Root.MarkInfo.Marked)
            self.assertEqual(str(pdf.Root.Lang), "en-US")
            entries = pdf.Root.StructTreeRoot.K.K
            self.assertEqual([str(e.S) for e in entries], ["/P", "/Figure"])
            self.assertEqual(str(entries[1].Alt), "Synthetic scan")
            self.assertTrue(pdfa.validate_written(folder / "archive.pdf", "2b").passed)


if __name__ == "__main__":
    unittest.main()
