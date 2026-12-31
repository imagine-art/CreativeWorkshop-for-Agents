"""document.pdf.remove-active-content: what a PDF can run is gone, the rest stays."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import pikepdf

HERE = os.path.dirname(os.path.abspath(__file__))
ADAPTER = os.path.join(os.path.dirname(HERE), "src", "adapter.py")


class ActiveContentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def source(self, change=None, **save):
        path = os.path.join(self.tmp, "source.pdf")
        pdf = pikepdf.new()
        pdf.add_blank_page()
        if change:
            change(pdf)
        pdf.save(path, **save)
        return path

    def run_tool(self, path):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.pdf.remove-active-content@1", "settings": {},
            "inputs": {"document": {"path": path, "format": "pdf"}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                             capture_output=True, text=True, encoding="utf-8").stdout
        return json.loads(out.splitlines()[0])

    def clean(self, change):
        response = self.run_tool(self.source(change))
        self.assertIn("result", response, response)
        return response["result"]["outputs"]["document"]

    @staticmethod
    def script(pdf, text="app.alert('hidden-marker')"):
        return pdf.make_indirect(pikepdf.Dictionary(S=pikepdf.Name.JavaScript, JS=pikepdf.String(text)))

    @staticmethod
    def link(pdf, action):
        annot = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link,
                                                     Rect=[0, 0, 10, 10], A=action))
        pdf.pages[0].obj.Annots = pikepdf.Array([annot])

    @staticmethod
    def web(address="https://example.com"):
        return pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String(address))

    def test_removes_document_and_automatic_scripts(self):
        def change(pdf):
            pdf.Root.Names = pikepdf.Dictionary(JavaScript=pikepdf.Dictionary(
                Names=pikepdf.Array([pikepdf.String("a"), self.script(pdf)])))
            pdf.Root.OpenAction = self.script(pdf)
            pdf.pages[0].obj.AA = pikepdf.Dictionary(O=self.script(pdf))

        out = self.clean(change)
        self.assertEqual((out["props"]["scripts"], out["props"]["automatic_actions"], out["props"]["removed"]), (2, 1, 3))
        with pikepdf.open(out["path"]) as pdf:
            self.assertNotIn("/JavaScript", pdf.Root.get("/Names", {}))
            self.assertNotIn("/OpenAction", pdf.Root)
            self.assertNotIn("/AA", pdf.pages[0].obj)
            for obj in pdf.objects:
                if isinstance(obj, pikepdf.Dictionary):
                    self.assertNotIn("/JS", obj)

    def test_keeps_web_links_and_the_opening_page(self):
        def change(pdf):
            pdf.Root.OpenAction = pikepdf.Array([pdf.pages[0].obj, pikepdf.Name.Fit])
            self.link(pdf, self.web())

        out = self.clean(change)
        self.assertEqual(out["props"]["removed"], 0)
        with pikepdf.open(out["path"]) as pdf:
            self.assertEqual(len(pdf.Root.OpenAction), 2)
            self.assertEqual(str(pdf.pages[0].obj.Annots[0].A.URI), "https://example.com")

    def test_removes_a_script_chained_after_a_link(self):
        def change(pdf):
            action = self.web()
            action["/Next"] = self.script(pdf)
            self.link(pdf, action)

        out = self.clean(change)
        self.assertEqual(out["props"]["scripts"], 1)
        with pikepdf.open(out["path"]) as pdf:
            action = pdf.pages[0].obj.Annots[0].A
            self.assertNotIn("/Next", action)
            self.assertEqual(str(action.URI), "https://example.com")

    def test_keeps_a_link_chained_after_a_script(self):
        def change(pdf):
            action = self.script(pdf)
            action["/Next"] = self.web()
            self.link(pdf, action)

        out = self.clean(change)
        with pikepdf.open(out["path"]) as pdf:
            self.assertEqual(str(pdf.pages[0].obj.Annots[0].A.URI), "https://example.com")

    def test_removes_program_starts_and_form_uploads(self):
        def change(pdf):
            self.link(pdf, pikepdf.Dictionary(S=pikepdf.Name.Launch, F=pikepdf.String("tool.exe")))
            pdf.Root.OpenAction = pikepdf.Dictionary(S=pikepdf.Name.SubmitForm, F=pikepdf.String("https://example.com"))

        props = self.clean(change)["props"]
        self.assertEqual((props["program_starts"], props["form_uploads"]), (1, 1))

    def test_warns_about_xfa_forms(self):
        def change(pdf):
            pdf.Root.AcroForm = pikepdf.Dictionary(Fields=pikepdf.Array(), XFA=pdf.make_stream(b"<xdp/>"))

        self.assertIn("XFA", self.clean(change)["props"]["warnings"][0])

    def test_refuses_signed_and_encrypted_files(self):
        def signed(pdf):
            pdf.Root.Perms = pikepdf.Dictionary()

        self.assertIn("signed", self.run_tool(self.source(signed))["error"]["message"])
        locked = self.source(encryption=pikepdf.Encryption(owner="x", user=""))
        self.assertIn("decrypt", self.run_tool(locked)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
