"""Provider tests for qpdf adapter."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

import pikepdf

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ADAPTER = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "adapter.py")
SAMPLE_PDF = os.path.join(ROOT, "conformance", "fixtures", "document", "sample.pdf")


class QpdfTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def call(self, *requests):
        lines = "".join(json.dumps({"jsonrpc": "2.0", "id": i, **r}) + "\n" for i, r in enumerate(requests))
        env = {**os.environ, "PYTHONUTF8": "1"}
        out = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=lines, capture_output=True, text=True,
                             encoding="utf-8", env=env).stdout
        return [json.loads(line) for line in out.splitlines()]

    def test_repair_and_flatten(self):
        rep = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.repair@1", "settings": {"linearize": True},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(rep["props"]["pages"], 2)

        flt = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.flatten@1", "settings": {},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        self.assertEqual(flt["props"]["pages"], 2)

    def test_crop_selected_pages_retains_pdf_contents(self):
        out = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.crop@1", "settings": {"left": 10, "bottom": 20, "right": 400, "top": 500, "pages": "2"},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with pikepdf.open(out["path"]) as pdf:
            self.assertEqual(len(pdf.pages), 2)
            self.assertEqual(list(map(float, pdf.pages[1].CropBox)), [10, 20, 400, 500])
            self.assertEqual(list(map(float, pdf.pages[0].get("/CropBox", pdf.pages[0].MediaBox))),
                             list(map(float, pdf.pages[0].MediaBox)))
            self.assertTrue(pdf.pages[1].obj.get("/Contents"))

    def test_crop_is_repeatable(self):
        def save():
            response = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.crop@1", "settings": {"left": 12, "pages": "odd"},
                "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}},
                "output_dir": tempfile.mkdtemp(dir=self.tmp),
            }})[0]
            with open(response["result"]["outputs"]["document"]["path"], "rb") as f:
                return f.read()

        self.assertEqual(save(), save())

    def test_crop_defaults_to_each_page_boundary(self):
        out = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.crop@1", "settings": {},
            "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with pikepdf.open(out["path"]) as pdf:
            self.assertEqual(list(map(float, pdf.pages[0].CropBox)), list(map(float, pdf.pages[0].MediaBox)))

    def cropped(self, settings, **page):
        """The crop box that a one-page PDF of 600 by 800 points gets, or the message when it is refused."""
        source = os.path.join(self.tmp, "page.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page(page_size=(600, 800))
            inherited = page.pop("Inherited", None)
            for key, value in page.items():
                pdf.pages[0].obj[f"/{key}"] = value
            if inherited is not None:
                pdf.Root.Pages.Rotate = inherited
            pdf.save(source)
        response = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.crop@1", "settings": settings,
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]
        if "error" in response:
            return response["error"]["message"]
        with pikepdf.open(response["result"]["outputs"]["document"]["path"]) as pdf:
            return list(map(float, pdf.pages[0].CropBox))

    def test_crop_measures_a_turned_page_as_it_is_shown(self):
        # 100 points off the left and 50 off the bottom of what the reader sees, whichever way the page is stored.
        for turn, expected in ((0, [100, 50, 600, 800]), (90, [0, 100, 550, 800]), (180, [0, 0, 500, 750]),
                               (270, [50, 0, 600, 700]), (-90, [50, 0, 600, 700]), (450, [0, 100, 550, 800])):
            with self.subTest(turn=turn):
                self.assertEqual(self.cropped({"left": 100, "bottom": 50}, Rotate=turn), expected)
        self.assertEqual(self.cropped({"left": 100, "bottom": 50}, Inherited=90), [0, 100, 550, 800])
        # A page shown 800 wide can be cut at 700, and one shown 600 high cannot be cut at 700.
        self.assertEqual(self.cropped({"left": 700}, Rotate=90), [0, 700, 600, 800])
        self.assertEqual(self.cropped({"right": 700, "top": 300}, Rotate=270), [0, 100, 300, 800])
        self.assertIn("exceeds page 1", self.cropped({"top": 700}, Rotate=90))

    def test_crop_starts_from_what_an_earlier_crop_left(self):
        earlier = pikepdf.Array([100, 200, 400, 600])
        self.assertEqual(self.cropped({"left": 50, "bottom": 50}, CropBox=earlier), [150, 250, 400, 600])
        self.assertEqual(self.cropped({}, CropBox=earlier), [100, 200, 400, 600])
        self.assertEqual(self.cropped({"right": 250, "top": 300}, CropBox=earlier), [100, 200, 350, 500])
        self.assertIn("exceeds page 1", self.cropped({"right": 301}, CropBox=earlier))
        self.assertEqual(self.cropped({"left": 50, "bottom": 50}, CropBox=earlier, Rotate=90), [100, 250, 350, 600])
        # Paper with a margin for the printer: the page is what readers show, not the sheet around it.
        self.assertEqual(self.cropped({"left": 100}, MediaBox=pikepdf.Array([-20, -20, 620, 820]),
                                      CropBox=pikepdf.Array([0, 0, 600, 800])), [100, 0, 600, 800])
        self.assertEqual(self.cropped({"left": 10}, CropBox=pikepdf.Array([-50, 700, 300, 900])), [10, 700, 300, 800])

    def test_crop_rejects_invalid_bounds_and_page_selection(self):
        for settings, expected in (({"left": 5, "bottom": 5, "right": 5, "top": 10}, "crop rectangle"),
                                   ({"left": 0, "bottom": 0, "right": 9999, "top": 10}, "exceeds page"),
                                   ({"left": 0, "bottom": 0, "right": 10, "top": 10, "pages": "9"}, "invalid page")):
            response = self.call({"method": "invoke", "params": {
                "capability": "document.pdf.crop@1", "settings": settings,
                "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}}, "output_dir": self.tmp,
            }})[0]
            self.assertIn(expected, response["error"]["message"])

    def test_page_selections_as_the_other_pdf_tools_read_them(self):
        source = os.path.join(self.tmp, "five.pdf")
        with pikepdf.new() as pdf:
            for _ in range(5):
                pdf.add_blank_page(page_size=(600, 800))
            pdf.save(source)

        def crop(pages):
            return self.call({"method": "invoke", "params": {
                "capability": "document.pdf.crop@1", "settings": {"left": 10, "pages": pages},
                "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]

        for pages, expected in (("4-", [4, 5]), ("-2", [1, 2]), ("l", [5]), ("3-L", [3, 4, 5]), ("1 - 3", [1, 2, 3]),
                                ("1\u20133, 5", [1, 2, 3, 5]), ("2,even", [2, 4]), ("", [1, 2, 3, 4, 5])):
            with self.subTest(pages=pages):
                reply = crop(pages)
                self.assertNotIn("error", reply)
                with pikepdf.open(reply["result"]["outputs"]["document"]["path"]) as pdf:
                    self.assertEqual([n for n, page in enumerate(pdf.pages, 1) if "/CropBox" in page.obj], expected)
        for pages in ("-", "1,,2", "two", "0", "3-2", "4-9", "1-2-3"):
            with self.subTest(pages=pages):
                self.assertIn("invalid page selection", crop(pages)["error"]["message"])

    def test_extract_annotations_as_json_and_filter_pages(self):
        source = os.path.join(self.tmp, "annotated.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page()
            pdf.add_blank_page()
            annot = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Highlight, Rect=[10, 20, 30, 40],
                Contents=pikepdf.String("Review this"), T=pikepdf.String("A reviewer"),
                A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String("https://example.test"))))
            link = pikepdf.Dictionary(Subtype=pikepdf.Name.Link, Rect=[0, 0, 30, 30],
                                      A=pikepdf.Dictionary(S=pikepdf.Name.GoTo, D=[pdf.pages[0].obj, pikepdf.Name.Fit]))
            named = pikepdf.Dictionary(Subtype=pikepdf.Name.Link, Dest=pikepdf.String("Summary"))
            pdf.pages[1].obj.Annots = [annot, link, named]
            pdf.pages[0].obj.Annots = [annot]
            pdf.save(source)
        response = self.call({"method": "invoke", "params": {
            "capability": "document.extract.annotations@1", "settings": {"pages": "2"},
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["annotations"]
        with open(response["path"], encoding="utf-8") as f:
            data = json.load(f)
        self.assertEqual(data["annotation_count"], 3)
        self.assertEqual(data["annotations"][1]["destination"], {"page": 1})
        self.assertEqual(data["annotations"][2]["destination"], {"name": "Summary"})
        self.assertEqual(data["annotations"][0], {"page": 2, "type": "Highlight", "rect": [10, 20, 30, 40],
                                                   "contents": "Review this", "title": "A reviewer",
                                                   "uri": "https://example.test"})

    def decrypt(self, path, password):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.decrypt@1", "settings": {"password": password},
            "inputs": {"document": {"path": path, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]

    def test_decrypt_opens_every_kind_of_lock(self):
        with pikepdf.open(SAMPLE_PDF) as pdf:
            text = pdf.pages[0].Contents.read_bytes()
            for level in (2, 3, 4, 6):
                locked = os.path.join(self.tmp, f"locked{level}.pdf")
                pdf.save(locked, encryption=pikepdf.Encryption(user="us\u00e9r", owner="owner", R=level, aes=level >= 4,
                                                               metadata=level >= 4))
                # the same lock written straight into the trailer, as MuPDF does
                with open(locked, "rb") as f:
                    data = f.read()
                ref = re.search(rb"/Encrypt (\d+) 0 R", data)
                lock = re.search(rb"\n" + ref[1] + rb" 0 obj\s*(<<.*?>>)\s*endobj", data, re.S)[1]
                inline = os.path.join(self.tmp, f"inline{level}.pdf")
                with open(inline, "wb") as f:
                    f.write(data[:ref.start()] + b"/Encrypt " + lock + data[ref.end():])
                for path in (locked, inline):
                    for password in ("us\u00e9r", "owner"):
                        out = self.decrypt(path, password)["result"]["outputs"]["document"]
                        self.assertTrue(out["props"]["was_encrypted"])
                        self.assertEqual(out["props"]["pages"], 2)
                        with pikepdf.open(out["path"]) as opened:
                            self.assertFalse(opened.is_encrypted)
                            self.assertEqual(opened.pages[0].Contents.read_bytes(), text)
                    self.assertIn("password", self.decrypt(path, "wrong")["error"]["message"])
        plain = self.decrypt(SAMPLE_PDF, "secret")["result"]["outputs"]["document"]
        self.assertFalse(plain["props"]["was_encrypted"])

    def form(self, value, flags=0, encoding=None, **extra):
        path = os.path.join(self.tmp, "fields.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page()
            font = pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
            widget = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Widget, FT=pikepdf.Name.Tx, F=4, Ff=flags,
                T=pikepdf.String("name"), V=pikepdf.String(value), Rect=[50, 600, 250, 700],
                DA=pikepdf.String("/Helv 12 Tf 0 g"), **extra))
            if encoding:    # how a reader with the right font drew it before
                look = pdf.make_stream(b"/Tx BMC q BT /Own 12 Tf (" + encoding + b") Tj ET Q EMC")
                look.Type, look.Subtype, look.BBox = pikepdf.Name.XObject, pikepdf.Name.Form, [0, 0, 200, 100]
                look.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(Own=font, Helv=font))
                widget.AP = pikepdf.Dictionary(N=look)
            pdf.pages[0].obj.Annots = [widget]
            pdf.Root.AcroForm = pikepdf.Dictionary(Fields=[widget], NeedAppearances=True, DR=pikepdf.Dictionary(
                Font=pikepdf.Dictionary(Helv=pdf.make_indirect(font))))
            pdf.save(path)
        return path

    def flatten(self, path):
        return self.call({"method": "invoke", "params": {
            "capability": "document.pdf.flatten@1", "settings": {},
            "inputs": {"document": {"path": path, "format": "pdf"}}, "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]

    def lines(self, path):
        response = self.flatten(path)
        self.assertIn("result", response, response)
        with pikepdf.open(response["result"]["outputs"]["document"]["path"]) as pdf:
            return [b"".join(bytes(s) for s in (ops[0] if str(op) == "TJ" else ops) if isinstance(s, pikepdf.String))
                    for form in pdf.pages[0].obj.Resources.XObject.values()
                    for ops, op in pikepdf.parse_content_stream(form) if str(op) in ("Tj", "TJ")]

    def test_flatten_draws_each_kind_of_text_field(self):
        long = "This sentence is much too long for a single line of the box"
        wrapped = self.lines(self.form(long, 1 << 12))
        self.assertGreater(len(wrapped), 1)
        self.assertEqual(b" ".join(wrapped).decode(), long)
        self.assertEqual(self.lines(self.form("one\ntwo", 1 << 12)), [b"one", b"two"])
        self.assertEqual(self.lines(self.form("AB12", 1 << 24, MaxLen=4)), [b"AB12"])
        self.assertEqual(self.lines(self.form("hidden", 1 << 13)), [b"******"])
        self.assertEqual(self.lines(self.form("Zo\u00eb? \u20ac5")), ["Zo\u00eb? \u20ac5".encode("cp1252")])

    def test_flatten_never_replaces_letters_with_question_marks(self):
        for flags in (0, 1 << 12):
            message = self.flatten(self.form("\u0141\u00f3d\u017a\nPL", flags)).get("error", {}).get("message", "")
            self.assertIn("cannot draw every letter in the field 'name'", message)
        self.assertEqual(self.lines(self.form("\u0141\u00f3d\u017a", encoding=b"\1\2\3\4")), [b"\1\2\3\4"])

    def test_locked_pdf_says_what_to_do(self):
        locked = os.path.join(self.tmp, "locked.pdf")
        with pikepdf.open(SAMPLE_PDF) as pdf:
            pdf.save(locked, encryption=pikepdf.Encryption(user="u", owner="o"))
        self.assertIn("document.pdf.decrypt", self.flatten(locked)["error"]["message"])

    def test_flatten_keeps_values_without_appearance(self):
        source = os.path.join(self.tmp, "form.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page()
            font = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica))
            widget = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Widget, FT=pikepdf.Name.Tx, F=4,
                T=pikepdf.String("name"), V=pikepdf.String("Jane Doe"), Rect=[50, 700, 300, 720],
                DA=pikepdf.String("/Helv 12 Tf 0 g")))
            pdf.pages[0].obj.Annots = [widget]
            pdf.Root.AcroForm = pikepdf.Dictionary(
                Fields=[widget], NeedAppearances=True,
                DR=pikepdf.Dictionary(Font=pikepdf.Dictionary(Helv=font)))
            pdf.save(source)

        flt = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.flatten@1", "settings": {},
            "inputs": {"document": {"path": source, "format": "pdf"}}, "output_dir": self.tmp,
        }})[0]["result"]["outputs"]["document"]
        with pikepdf.open(flt["path"]) as pdf:
            drawn = b"".join(x.read_bytes() for x in pdf.pages[0].obj.Resources.XObject.values())
        self.assertIn(b"Jane Doe", drawn)


    def test_the_same_pdf_gives_the_same_file(self):
        for cap, settings in (("document.pdf.repair@1", {"linearize": True}),
                              ("document.pdf.repair@1", {"linearize": False}), ("document.pdf.flatten@1", {})):
            with self.subTest(cap=cap, settings=settings):
                files = []
                for run in range(2):
                    time.sleep(run * 1.1)  # qpdf made the file ID from the clock, which changes every second
                    reply = self.call({"method": "invoke", "params": {
                        "capability": cap, "settings": settings,
                        "inputs": {"document": {"path": SAMPLE_PDF, "format": "pdf"}},
                        "output_dir": tempfile.mkdtemp(dir=self.tmp)}})[0]
                    with open(reply["result"]["outputs"]["document"]["path"], "rb") as f:
                        files.append(f.read())
                self.assertEqual(files[0], files[1])


    def audit(self, path):
        response = self.call({"method": "invoke", "params": {
            "capability": "document.pdf.accessibility-audit@1", "settings": {},
            "inputs": {"document": {"path": path, "format": "pdf"}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp),
        }})[0]
        if "error" in response:
            return response["error"]["message"]
        output = response["result"]["outputs"]["report"]
        with open(output["path"], encoding="utf-8") as report:
            data = json.load(report)
        self.assertEqual(output["props"]["findings_count"], len(data["findings"]))
        self.assertEqual(output["props"]["pages"], data["pages"])
        return data

    def audit_fixture(self):
        return os.path.join(os.path.dirname(__file__), "fixtures", "accessibility-audit.pdf")

    def audit_variant(self, change, name="variant.pdf"):
        path = os.path.join(self.tmp, name)
        with pikepdf.open(self.audit_fixture()) as pdf:
            change(pdf)
            pdf.save(path, fix_metadata_version=False)
        return path

    def test_accessibility_report_finds_exact_fields_and_is_read_only(self):
        path = self.audit_fixture()
        with open(path, "rb") as original:
            before = hashlib.sha256(original.read()).digest()
        data = self.audit(path)
        self.assertEqual(data["pages"], 2)
        self.assertEqual(data["document"], {"title_present": False, "title_source": None,
                                            "language_present": False})
        self.assertEqual(data["structure"]["figures_checked"], 2)
        self.assertEqual(data["structure"]["missing_alternate_text"], 1)
        self.assertTrue(data["structure"]["complete"])
        self.assertEqual(data["forms"]["widgets_checked"], 1)
        self.assertEqual(data["findings"], [
            {"code": "missing_document_title"}, {"code": "missing_document_language"},
            {"code": "missing_alternate_text", "page": 1, "role": "Figure", "element": 4},
            {"code": "missing_form_label", "page": 1, "annotation": 1},
        ])
        self.assertEqual(data, self.audit(path))
        with open(path, "rb") as original:
            self.assertEqual(hashlib.sha256(original.read()).digest(), before)

    def test_accessibility_report_accepts_xmp_title_alternate_text_and_terminal_field_label(self):
        def fixed(pdf):
            pdf.Root.Lang = pikepdf.String("en-US")
            with pdf.open_metadata(set_pikepdf_as_editor=False, update_docinfo=False) as meta:
                meta["dc:title"] = "Sample report"
            pdf.Root.StructTreeRoot.K.K[0].K[1].Alt = pikepdf.String("Blue chart")
            pdf.Root.AcroForm.Fields[0].TU = pikepdf.String("Contact name")
        data = self.audit(self.audit_variant(fixed))
        self.assertEqual(data["document"]["title_source"], "xmp")
        self.assertEqual(data["findings"], [])
        self.assertEqual(data["structure"]["figures_checked"], 2)
        self.assertEqual(data["forms"]["widgets_checked"], 1)

    def test_accessibility_report_does_not_treat_marked_flag_as_a_structure_tree(self):
        for marked in (False, True):
            path = os.path.join(self.tmp, f"marked-{marked}.pdf")
            with pikepdf.new() as pdf:
                pdf.add_blank_page()
                pdf.Root.MarkInfo = pikepdf.Dictionary(Marked=marked)
                pdf.Root.Lang = pikepdf.String("en")
                pdf.docinfo["/Title"] = "Example"
                pdf.save(path)
            result = self.audit(path)
            self.assertEqual(result["document"]["title_source"], "document_info")
            self.assertFalse(result["structure"]["tree_present"])
            self.assertFalse(result["structure"]["complete"])
            self.assertEqual(result["structure"]["figures_checked"], 0)
            codes = [f["code"] for f in result["findings"]]
            self.assertIn("missing_structure_tree", codes)
            self.assertEqual("not_marked_as_tagged" in codes, not marked)
            self.assertNotIn("missing_alternate_text", codes)

    def test_accessibility_report_resolves_role_chains_and_formula_replacement_text(self):
        def change(pdf):
            tree = pdf.Root.StructTreeRoot
            tree.RoleMap.Chart = pikepdf.Name.CustomChart
            tree.RoleMap.CustomChart = pikepdf.Name.Figure
            first, second = tree.K.K[0].K[1], tree.K.K[1].K[1]
            first.ActualText = pikepdf.String("Quarterly sales rose")
            second.S = pikepdf.Name.Formula
            second.Alt = pikepdf.String("  ")
        result = self.audit(self.audit_variant(change))
        self.assertTrue(result["structure"]["complete"])
        self.assertEqual((result["structure"]["figures_checked"], result["structure"]["formulas_checked"]), (1, 1))
        self.assertEqual([f for f in result["findings"] if f["code"] == "missing_alternate_text"],
                         [{"code": "missing_alternate_text", "page": 2, "role": "Formula", "element": 8}])

    def test_accessibility_report_marks_cyclic_tree_and_role_map_incomplete(self):
        def change(pdf):
            tree = pdf.Root.StructTreeRoot
            tree.RoleMap.Chart = pikepdf.Name.Loop
            tree.RoleMap.Loop = pikepdf.Name.Chart
            tree.K.K[0].K.append(tree.K.K[0])
        result = self.audit(self.audit_variant(change))
        self.assertFalse(result["structure"]["complete"])
        codes = [f["code"] for f in result["findings"]]
        self.assertIn("repeated_structure_reference", codes)
        self.assertIn("unresolved_structure_role", codes)

    def test_accessibility_report_distinguishes_hidden_and_merged_widgets(self):
        def change(pdf):
            field = pdf.Root.AcroForm.Fields[0]
            field.TU = pikepdf.String("Contact name")
            group = pdf.make_indirect(pikepdf.Dictionary(T=pikepdf.String("Group"), TU=pikepdf.String("Group title")))
            common = dict(Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Widget,
                          Rect=pikepdf.Array([20, 30, 70, 50]), FT=pikepdf.Name.Tx)
            for label, flags, parent in ((None, 2, None), ("Your email", 4, None),
                                          (None, 4, group), (None, pikepdf.String("bad"), None)):
                widget = pdf.make_indirect(pikepdf.Dictionary(**common, T=pikepdf.String("field"), F=flags))
                if label:
                    widget.TU = pikepdf.String(label)
                if parent is not None:
                    widget.Parent = parent
                    parent.Kids = pikepdf.Array([widget])
                    pdf.Root.AcroForm.Fields.append(parent)
                else:
                    pdf.Root.AcroForm.Fields.append(widget)
                pdf.pages[0].obj.Annots.append(widget)
        result = self.audit(self.audit_variant(change))
        self.assertEqual(result["forms"], {"widgets_checked": 3, "hidden_widgets_skipped": 1,
                                          "missing_labels": 1, "complete": False})
        self.assertIn({"code": "missing_form_label", "page": 1, "annotation": 4}, result["findings"])
        self.assertIn({"code": "invalid_widget_flags", "page": 1, "annotation": 5}, result["findings"])

    def test_accessibility_report_skips_zero_area_widgets(self):
        def change(pdf):
            field = pdf.Root.AcroForm.Fields[0]
            field.TU = pikepdf.String("Contact name")
            for name, kind, rect in (
                ("point", pikepdf.Name.Sig, [0, 0, 0, 0]),
                ("zero-width", pikepdf.Name.Tx, [10.5, 20, 10.5, 52]),
                ("zero-height", pikepdf.Name.Tx, [10, 20.25, 25, 20.25]),
                ("reversed", pikepdf.Name.Tx, [25, 52, 15, 20]),
                ("blank-visible", pikepdf.Name.Tx, [15, 20, 25, 52]),
                ("missing-rect", pikepdf.Name.Tx, None),
                ("malformed-rect", pikepdf.Name.Tx, [0, 0, pikepdf.String("0"), 0]),
                ("short-rect", pikepdf.Name.Tx, [0, 0, 0]),
                ("boolean-rect", pikepdf.Name.Tx, [False, 0, 0, 0]),
            ):
                widget = pdf.make_indirect(pikepdf.Dictionary(
                    Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Widget,
                    FT=kind, T=pikepdf.String(name), F=4))
                if rect is not None:
                    widget.Rect = pikepdf.Array(rect)
                pdf.Root.AcroForm.Fields.append(widget)
                pdf.pages[0].obj.Annots.append(widget)

        path = self.audit_variant(change)
        with open(path, "rb") as original:
            before = hashlib.sha256(original.read()).digest()
        result = self.audit(path)
        self.assertEqual(result["forms"], {"widgets_checked": 7, "hidden_widgets_skipped": 0,
                                           "missing_labels": 6, "complete": True})
        self.assertEqual([f for f in result["findings"] if f["code"] == "missing_form_label"],
                         [{"code": "missing_form_label", "page": 1, "annotation": n}
                          for n in (5, 6, 7, 8, 9, 10)])
        self.assertEqual(result, self.audit(path))
        with open(path, "rb") as original:
            self.assertEqual(hashlib.sha256(original.read()).digest(), before)

    def test_accessibility_report_handles_malformed_metadata_and_unchecked_namespaces(self):
        def change(pdf):
            pdf.Root.Metadata = pdf.make_stream(b"not XML", Type=pikepdf.Name.Metadata, Subtype=pikepdf.Name.XML)
            pdf.Root.StructTreeRoot.Namespaces = pikepdf.Array([])
            pdf.Root.StructTreeRoot.K.K[0].K[1].NS = pikepdf.Dictionary()
        result = self.audit(self.audit_variant(change))
        self.assertFalse(result["document"]["title_present"])
        self.assertFalse(result["structure"]["complete"])
        codes = [f["code"] for f in result["findings"]]
        self.assertIn("metadata_unreadable", codes)
        self.assertIn("structure_namespaces_not_checked", codes)
        self.assertIn("namespace_role_not_checked", codes)

    def test_accessibility_report_marks_unmapped_roles_and_empty_trees_incomplete(self):
        def unmapped(pdf):
            del pdf.Root.StructTreeRoot.RoleMap["/Chart"]
        result = self.audit(self.audit_variant(unmapped))
        self.assertFalse(result["structure"]["complete"])
        self.assertIn("unmapped_structure_role", [finding["code"] for finding in result["findings"]])

        def empty(pdf):
            pdf.Root.StructTreeRoot.K = pikepdf.Array([])
        result = self.audit(self.audit_variant(empty, "empty.pdf"))
        self.assertTrue(result["structure"]["tree_present"])
        self.assertFalse(result["structure"]["complete"])
        self.assertIn("empty_structure_tree", [finding["code"] for finding in result["findings"]])

    def test_accessibility_audit_rejects_password_protected_pdf(self):
        path = os.path.join(self.tmp, "locked.pdf")
        with pikepdf.new() as pdf:
            pdf.add_blank_page()
            pdf.save(path, encryption=pikepdf.Encryption(owner="owner", user="reader", R=6))
        self.assertIn("password-protected", self.audit(path))


class LetterheadTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def pdf(self, name, *marks, size=(595, 842), rotate=0):
        """One page per mark; each mark is a comment in the drawing commands that no other page has."""
        path = os.path.join(self.tmp, name)
        with pikepdf.new() as pdf:
            for mark in marks:
                page = pdf.add_blank_page(page_size=size)
                page.Contents = pdf.make_stream(f"/{mark} BMC 0 0 100 50 re f EMC".encode())
                if rotate:
                    page.Rotate = rotate
            pdf.save(path)
        return path

    def stamp(self, document, letterhead, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.pdf.letterhead@1", "settings": settings, "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"document": {"path": document}, "letterhead": {"path": letterhead}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        return reply["result"]["outputs"]["document"] if "result" in reply else reply["error"]["message"]

    def drawn(self, path):
        """For every page the marks in the order they are painted, and where the first design ends up."""
        order, places = [], []
        with pikepdf.open(path) as pdf:
            for page in pdf.pages:
                marks, stack, here = [], [], pikepdf.Matrix()
                for operands, operator in pikepdf.parse_content_stream(page):
                    name = str(operator)
                    if name == "q":
                        stack.append(here)
                    elif name == "Q":
                        here = stack.pop()
                    elif name == "cm":
                        here = pikepdf.Matrix(*map(float, operands)) @ here
                    elif name == "BMC":
                        marks.append(str(operands[0])[1:])
                    elif name == "Do":
                        form = page.Resources.XObject[str(operands[0])]
                        marks.append(re.search(rb"/(\w+) BMC", form.read_bytes())[1].decode())
                        matrix = pikepdf.Matrix(*map(float, form.get("/Matrix", (1, 0, 0, 1, 0, 0)))) @ here
                        x0, y0, x1, y1 = map(float, form.BBox)
                        ends = [matrix.transform(point) for point in ((x0, y0), (x1, y1))]
                        places.append([round(v) for v in (min(p[0] for p in ends), min(p[1] for p in ends),
                                                          max(p[0] for p in ends), max(p[1] for p in ends))])
                order.append(marks)
        return order, places

    def test_first_and_following_pages_get_their_own_design(self):
        letter, paper = self.pdf("letter.pdf", "A", "B", "C"), self.pdf("paper.pdf", "Front", "Next")
        for settings, wanted in (({}, [["Front", "A"], ["Next", "B"], ["Next", "C"]]),
                                 ({"following_pages": "same"}, [["Front", "A"], ["Front", "B"], ["Front", "C"]]),
                                 ({"following_pages": "plain"}, [["Front", "A"], ["B"], ["C"]]),
                                 ({"placement": "on-top"}, [["A", "Front"], ["B", "Next"], ["C", "Next"]]),
                                 ({"pages": "2-3"}, [["A"], ["Front", "B"], ["Next", "C"]])):
            with self.subTest(settings=settings):
                made = self.stamp(letter, paper, **settings)
                self.assertEqual(self.drawn(made["path"])[0], wanted)
                self.assertEqual(made["props"]["pages_with_letterhead"], sum(len(page) == 2 for page in wanted))

    def test_one_page_of_design_serves_every_page_and_is_stored_once(self):
        single = self.pdf("paper.pdf", "Front")
        made = self.stamp(self.pdf("long.pdf", *"ABCDEFGHIJ"), single)
        self.assertEqual(self.drawn(made["path"])[0], [["Front", mark] for mark in "ABCDEFGHIJ"])
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(sum(isinstance(thing, pikepdf.Stream) and thing.get("/Subtype") == "/Form" for thing in pdf.objects), 1)
        self.assertIn("only one page", self.stamp(self.pdf("letter.pdf", "A"), single, following_pages="second"))

    def test_other_paper_sizes_keep_the_shape_of_the_design(self):
        made = self.stamp(self.pdf("letter.pdf", "A", size=(612, 792)), self.pdf("paper.pdf", "Front"))
        (left, bottom, right, top), = self.drawn(made["path"])[1]
        self.assertEqual((bottom, top), (0, 792))
        self.assertAlmostEqual((right - left) / (top - bottom), 595 / 842, delta=0.005)
        self.assertAlmostEqual(left, 612 - right, delta=1)

    def test_a_turned_page_gets_the_design_upright(self):
        turned = self.pdf("turned.pdf", "A", size=(842, 595), rotate=90)        # stored lying down, shown upright
        made = self.stamp(turned, self.pdf("paper.pdf", "Front"))
        self.assertEqual(self.drawn(made["path"])[1], [[0, 0, 842, 595]])

    def test_links_and_repeatable_files(self):
        path = self.pdf("letter.pdf", "A")
        with pikepdf.open(path, allow_overwriting_input=True) as pdf:
            pdf.pages[0].Annots = pikepdf.Array([pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link, Rect=[0, 0, 50, 50],
                A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI="https://example.com")))])
            pdf.save(path)
        paper, files = self.pdf("paper.pdf", "Front"), []
        for _ in range(2):
            with open(self.stamp(path, paper)["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)
        self.assertIn(b"https://example.com", files[0])


class AttachTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def saved(self, name, data=b"month,sales\n1,20\n"):
        path = os.path.join(self.tmp, name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path

    def attach(self, file, *more, document=SAMPLE_PDF, **settings):
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.pdf.attach@1", "settings": {"extra_files": ",".join(more), **settings},
            "output_dir": tempfile.mkdtemp(dir=self.tmp),
            "inputs": {"document": {"path": document}, "file": {"path": file}}}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        return reply["result"]["outputs"]["document"] if "result" in reply else reply["error"]["message"]

    def test_repeated_bytes_keep_distinct_names_and_skip_matching_pairs(self):
        first, second = self.saved("a.csv"), self.saved("b.csv")
        again = self.attach(first, second, first)
        self.assertEqual(again["props"]["attached"], ["a.csv", "b.csv"])
        self.assertEqual(again["props"]["already_attached"], ["a.csv"])

    def test_leaves_room_for_the_archive_manifest_and_normalizes_collisions(self):
        result = self.attach(self.saved("manifest.json"), self.saved("one/café.csv"), self.saved("two/cafe\u0301.csv", b"2"))
        names = result["props"]["attached"]
        self.assertEqual(names[0], "manifest (2).json")
        self.assertTrue(names[2].endswith(" (2).csv"))

    def test_files_come_back_byte_for_byte_with_name_type_and_note(self):
        table, picture = self.saved("Umsätze 2026.csv"), self.saved("logo.png", bytes(range(256)))
        made = self.attach(table, picture, description="Behind chart 2", role="data")
        self.assertEqual((made["props"]["attached"], made["props"]["pages"]), (["Umsätze 2026.csv", "logo.png"], 2))
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(set(pdf.attachments), {"Umsätze 2026.csv", "logo.png"})
            spec = pdf.attachments["Umsätze 2026.csv"]
            self.assertEqual((spec.get_file().read_bytes(), spec.get_file().mime_type, spec.description),
                             (b"month,sales\n1,20\n", "text/csv", "Behind chart 2"))
            self.assertEqual(pdf.attachments["logo.png"].get_file().read_bytes(), bytes(range(256)))
            self.assertEqual([(str(item.UF), str(item.AFRelationship)) for item in pdf.Root.AF],
                             [("Umsätze 2026.csv", "/Data"), ("logo.png", "/Data")])
            self.assertGreaterEqual(pdf.pdf_version, "1.7")

    def test_two_files_with_one_name_are_both_kept_and_copies_are_not_repeated(self):
        first, second = self.saved("jan/report.csv", b"1"), self.saved("feb/Report.csv", b"2")
        made = self.attach(first, second)
        self.assertEqual(made["props"]["attached"], ["report.csv", "Report (2).csv"])
        again = self.attach(first, self.saved("notes.md", b"# Notes"), document=made["path"])
        self.assertEqual((again["props"]["attached"], again["props"]["already_attached"], again["props"]["attachments"]),
                         (["notes.md"], ["report.csv"], 3))

    def test_the_panel_opens_only_on_request_and_runs_repeat(self):
        table = self.saved("table.csv")
        with pikepdf.open(self.attach(table)["path"]) as pdf:
            self.assertNotIn("/PageMode", pdf.Root)
        files = []
        for _ in range(2):
            made = self.attach(table, open_panel=True)
            with open(made["path"], "rb") as f:
                files.append(f.read())
        self.assertEqual(*files)
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(str(pdf.Root.PageMode), "/UseAttachments")

    def test_a_missing_file_stops_the_run(self):
        self.assertIn("gone.csv", self.attach(self.saved("table.csv"), os.path.join(self.tmp, "gone.csv")))


class RemoveAttachmentsTests(unittest.TestCase):
    secret = b"internal-only-record-42\n" * 20
    public = b"month,total\nMay,10\n"
    report = "internal, résumé.txt"
    keep = "public.csv"

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def source(self, customize=lambda pdf: None):
        path = os.path.join(self.tmp, "source.pdf")
        with pikepdf.new() as pdf:
            page = pdf.add_blank_page(page_size=(250, 350))
            page.Contents = pdf.make_stream(b"0 0 1 rg 20 40 80 100 re f")
            page.Rotate = 90
            link = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link,
                Rect=pikepdf.Array([20, 40, 100, 140]), A=pikepdf.Dictionary(S=pikepdf.Name.URI,
                    URI=pikepdf.String("https://example.com"))))
            page.Annots = pikepdf.Array([link])
            pdf.add_blank_page(page_size=(400, 500))
            pdf.attachments[self.report] = pikepdf.AttachedFileSpec(pdf, self.secret, filename=self.report,
                relationship=pikepdf.Name.Data, description="Internal notes")
            pdf.attachments[self.keep] = pikepdf.AttachedFileSpec(pdf, self.public, filename=self.keep,
                relationship=pikepdf.Name.Supplement, description="Published summary")
            pdf.Root.PageMode = pikepdf.Name.UseAttachments
            customize(pdf)
            pdf.save(path, deterministic_id=True)
        return path

    def remove(self, source, **settings):
        folder = tempfile.mkdtemp(dir=self.tmp)
        request = {"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.pdf.detach-attachments@1", "settings": settings,
            "inputs": {"document": {"path": source}}, "output_dir": folder}}
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                          capture_output=True, text=True, encoding="utf-8").stdout)
        if "error" in reply:
            self.assertEqual(os.listdir(folder), [])
            return reply["error"]["message"]
        self.assertEqual(os.listdir(folder), ["attachments-removed.pdf"])
        return reply["result"]["outputs"]["document"]

    def page_content(self, pdf):
        return [(page.Contents.read_bytes(), list(page.MediaBox), int(page.obj.get("/Rotate", 0)))
                for page in pdf.pages]

    def embedded_bytes(self, pdf):
        return [obj.read_bytes() for obj in pdf.objects if isinstance(obj, pikepdf.Stream)
                and str(obj.get("/Type", "")) == "/EmbeddedFile"]

    def test_remove_exact_name_keeps_pages_links_association_and_remainder(self):
        source = self.source()
        with open(source, "rb") as f:
            before = f.read()
        made = self.remove(source, names=json.dumps([self.report], ensure_ascii=False))
        self.assertEqual(made["props"]["removed"], [self.report])
        self.assertEqual(made["props"]["remaining"], [self.keep])
        with pikepdf.open(source) as old, pikepdf.open(made["path"]) as pdf:
            self.assertEqual(self.page_content(old), self.page_content(pdf))
            self.assertEqual(str(pdf.pages[0].Annots[0].A.URI), "https://example.com")
            self.assertEqual(list(pdf.attachments), [self.keep])
            spec = pdf.attachments[self.keep]
            self.assertEqual(spec.get_file().read_bytes(), self.public)
            self.assertEqual(str(spec.obj.AFRelationship), "/Supplement")
            self.assertEqual(str(spec.obj.Desc), "Published summary")
            self.assertEqual([str(item.UF) for item in pdf.Root.AF], [self.keep])
            self.assertNotIn(self.secret, self.embedded_bytes(pdf))
            self.assertIn(self.public, self.embedded_bytes(pdf))
            self.assertEqual(str(pdf.Root.PageMode), "/UseAttachments")
        with open(source, "rb") as f:
            self.assertEqual(f.read(), before)

    def test_default_removes_all_named_data_not_pages(self):
        source = self.source()
        made = self.remove(source)
        self.assertEqual(set(made["props"]["removed"]), {self.report, self.keep})
        with pikepdf.open(source) as old, pikepdf.open(made["path"]) as pdf:
            self.assertEqual(self.page_content(old), self.page_content(pdf))
            self.assertEqual(list(pdf.attachments), [])
            self.assertEqual(self.embedded_bytes(pdf), [])
            self.assertNotIn("/AF", pdf.Root)
            self.assertNotIn("/PageMode", pdf.Root)

    def test_multiple_unicode_comma_names_are_exact_and_repeatable(self):
        source = self.source()
        raw = json.dumps([self.keep, self.report], ensure_ascii=False)
        one, two = self.remove(source, names=raw), self.remove(source, names=raw)
        with open(one["path"], "rb") as a, open(two["path"], "rb") as b:
            self.assertEqual(a.read(), b.read())
        self.assertEqual(one["props"]["removed"], [self.keep, self.report])

    def test_rejects_unknown_case_and_bad_selection_before_removing(self):
        source = self.source()
        for selection, message in [('["public.CSV"]', "not found"), ('["public.csv","missing"]', "not found"),
                                   ('["public.csv","public.csv"]', "only once"), ('[]', "non-empty"),
                                   ('[1]', "non-empty"), ('{}', "non-empty"), ('public.csv', "JSON list")]:
            with self.subTest(selection=selection):
                self.assertIn(message, self.remove(source, names=selection))
        with pikepdf.open(source) as pdf:
            self.assertEqual(set(pdf.attachments), {self.report, self.keep})

    def test_refuses_selected_file_also_referenced_by_page_annotation(self):
        def annotate(pdf):
            page = pdf.pages[0]
            annot = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Annot,
                Subtype=pikepdf.Name.FileAttachment, Rect=pikepdf.Array([5, 5, 15, 15]),
                FS=pdf.attachments[self.report].obj))
            page.Annots.append(annot)
        source = self.source(annotate)
        self.assertIn("still referenced elsewhere", self.remove(source, names=json.dumps([self.report])))

    def test_refuses_selected_file_also_associated_with_page(self):
        source = self.source(lambda pdf: setattr(pdf.pages[1], "AF", pikepdf.Array([pdf.attachments[self.report].obj])))
        self.assertIn("still referenced elsewhere", self.remove(source, names=json.dumps([self.report])))

    def test_refuses_shared_stream_through_another_name(self):
        def share(pdf):
            pdf.attachments["alias.txt"] = pikepdf.AttachedFileSpec(pdf, b"other", filename="alias.txt")
            pdf.attachments["alias.txt"].obj.EF = pdf.attachments[self.report].obj.EF
        source = self.source(share)
        self.assertIn("still referenced elsewhere", self.remove(source, names=json.dumps([self.report])))

    def test_refuses_same_payload_in_distinct_remaining_attachment(self):
        source = self.source(lambda pdf: pdf.attachments.__setitem__("duplicate.txt",
            pikepdf.AttachedFileSpec(pdf, self.secret, filename="duplicate.txt")))
        self.assertIn("same data", self.remove(source, names=json.dumps([self.report])))

    def test_unrelated_page_attachment_preserved_but_remove_all_refused(self):
        def other(pdf):
            spec = pikepdf.AttachedFileSpec(pdf, b"page note", filename="page-note.txt")
            page = pdf.pages[0]
            page.Annots.append(pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Annot,
                Subtype=pikepdf.Name.FileAttachment, Rect=pikepdf.Array([5, 5, 15, 15]), FS=spec.obj)))
        source = self.source(other)
        self.assertIn("outside the attachment panel", self.remove(source))
        made = self.remove(source, names=json.dumps([self.report]))
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(pdf.pages[0].Annots[1].FS.EF.F.read_bytes(), b"page note")
            self.assertEqual(list(pdf.attachments), [self.keep])

    def test_remove_all_accepts_identical_payloads_when_both_names_selected(self):
        def duplicate(pdf):
            pdf.attachments["copy.txt"] = pikepdf.AttachedFileSpec(pdf, self.secret, filename="copy.txt")
        made = self.remove(self.source(duplicate))
        self.assertEqual(len(made["props"]["removed"]), 3)
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(self.embedded_bytes(pdf), [])

    def test_removes_alternate_platform_file_streams(self):
        alternate = b"alternate-platform confidential contents"
        def platform(pdf):
            stream = pdf.make_stream(alternate, Type=pikepdf.Name.EmbeddedFile)
            pdf.attachments[self.report].obj.EF.DOS = stream
        made = self.remove(self.source(platform), names=json.dumps([self.report]))
        with pikepdf.open(made["path"]) as pdf:
            self.assertNotIn(alternate, self.embedded_bytes(pdf))
            self.assertEqual(self.embedded_bytes(pdf), [self.public])

    def test_no_named_files_is_a_clear_failure(self):
        self.assertIn("no named document attachments", self.remove(SAMPLE_PDF))

    def test_signed_pdf_is_refused(self):
        def sign(pdf):
            signature = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Sig,
                ByteRange=pikepdf.Array([0, 10, 20, 30]), Contents=pikepdf.String(b"signature")))
            field = pdf.make_indirect(pikepdf.Dictionary(FT=pikepdf.Name.Sig, V=signature))
            pdf.Root.AcroForm = pikepdf.Dictionary(Fields=pikepdf.Array([field]))
        self.assertIn("signed", self.remove(self.source(sign)))

    def test_encrypted_pdf_with_empty_reader_password_is_refused(self):
        source = self.source()
        protected = os.path.join(self.tmp, "protected.pdf")
        with pikepdf.open(source) as pdf:
            pdf.save(protected, encryption=pikepdf.Encryption(owner="owner-password", user=""))
        self.assertIn("decrypt", self.remove(protected))

    def test_existing_conformance_fixture_with_direct_file_spec(self):
        path = os.path.join(ROOT, "conformance", "fixtures", "document", "attachments.pdf")
        made = self.remove(path)
        with pikepdf.open(made["path"]) as pdf:
            self.assertEqual(list(pdf.attachments), [])
            self.assertEqual(self.embedded_bytes(pdf), [])


class PosterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def page(self, size=(595.276, 841.89), rotate=0, box=None):
        path = os.path.join(self.tmp, "flyer.pdf")
        with pikepdf.new() as pdf:
            page = pdf.add_blank_page(page_size=size)
            page.Contents = pdf.make_stream(b"1 0 0 rg 0 0 10 10 re f")
            page.Rotate = rotate
            if box:
                page.MediaBox = page.CropBox = pikepdf.Array(box)
            pdf.save(path)
        return path

    def poster(self, path, **settings):
        line = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "invoke", "params": {
            "capability": "document.pdf.poster@1", "settings": settings, "inputs": {"document": {"path": path}},
            "output_dir": tempfile.mkdtemp(dir=self.tmp)}}) + "\n"
        reply = json.loads(subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=line, capture_output=True,
                                          text=True, encoding="utf-8").stdout)
        if "error" in reply:
            return reply["error"]["message"], None
        out = reply["result"]["outputs"]["document"]
        return out["path"], out["props"]

    @staticmethod
    def sheets(path):
        """Of each sheet: its size, where the lower left corner of the poster lies and how much it is enlarged, in mm."""
        found, mm = [], 72 / 25.4
        with pikepdf.open(path) as pdf:
            for page in pdf.pages:
                scale, x, y = next(([float(n) for n in (part.operands[0], part.operands[4], part.operands[5])]
                                    for part in pikepdf.parse_content_stream(page) if str(part.operator) == "cm"))
                words = b"".join(bytes(part.operands[0]) for part in pikepdf.parse_content_stream(page)
                                 if str(part.operator) == "Tj")
                found.append(([float(n) / mm for n in page.MediaBox[2:]], scale, x / mm, y / mm, words.decode()))
        return found

    def test_poster_keeps_printable_annotations_without_form_fields(self):
        source = os.path.join(self.tmp, "annotated.pdf")
        with pikepdf.new() as pdf:
            page = pdf.add_blank_page()
            appearance = pdf.make_stream(b"1 0 0 rg 0 0 20 20 re f")
            appearance.Type, appearance.Subtype = pikepdf.Name.XObject, pikepdf.Name.Form
            appearance.BBox = [0, 0, 20, 20]
            note = pikepdf.Dictionary(Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Square, F=4,
                                      Rect=[40, 40, 60, 60], AP=pikepdf.Dictionary(N=appearance))
            page.Annots = [pdf.make_indirect(note)]
            pdf.save(source)
        poster, _ = self.poster(source, columns=1)
        with pikepdf.open(poster) as pdf:
            design = pdf.pages[0].Resources.XObject.Page
            self.assertIn(b" Do", design.read_bytes())
            self.assertTrue(any(b"1 0 0 rg" in obj.read_bytes() for obj in design.Resources.XObject.values()))

    def test_sheets_continue_each_other_with_the_overlap(self):
        path, props = self.poster(self.page(), columns=3)
        sheets = self.sheets(path)
        self.assertEqual((props["columns"], props["rows"], len(sheets)), (3, 3, 9))
        self.assertEqual([name for *_, name in sheets], ["A1", "B1", "C1", "A2", "B2", "C2", "A3", "B3", "C3"])
        paper = sheets[0][0]
        for one, two in ((0, 1), (1, 2), (3, 4)):
            self.assertAlmostEqual(sheets[one][2] - sheets[two][2], paper[0] - 2 * 8 - 10, places=2)
        for one, two in ((0, 3), (3, 6)):
            self.assertAlmostEqual(sheets[two][3] - sheets[one][3], paper[1] - 2 * 8 - 10, places=2)
        # Three sheets of 194 mm that share 10 mm twice.
        self.assertAlmostEqual(props["poster_mm"][0], 3 * (paper[0] - 16) - 20, places=0)
        self.assertAlmostEqual(props["poster_mm"][0] / props["poster_mm"][1], 210 / 297, places=2)

    def test_a_given_width_and_the_real_size(self):
        plan = self.page((841 * 72 / 25.4, 594 * 72 / 25.4))
        path, props = self.poster(plan, width=841)
        self.assertEqual((props["enlarged_percent"], props["poster_mm"]), (100, [841, 594]))
        covered = [props["columns"] * 194 - (props["columns"] - 1) * 10, props["rows"] * 281 - (props["rows"] - 1) * 10]
        if props["sheet"] == "landscape":
            covered = [props["columns"] * 281 - (props["columns"] - 1) * 10, props["rows"] * 194 - (props["rows"] - 1) * 10]
        self.assertTrue(covered[0] >= 841 and covered[1] >= 594)
        counts = [self.poster(plan, width=841, orientation=way)[1]["pages"] for way in ("portrait", "landscape")]
        self.assertEqual(props["pages"], min(counts))

    def test_one_sheet_turned_and_moved_pages(self):
        path, props = self.poster(self.page(), columns=1, margin=0, paper="a4")
        self.assertEqual((props["pages"], props["enlarged_percent"]), (1, 100))
        self.assertEqual(self.sheets(path)[0][4], "")               # one sheet needs no name
        for rotate, box in ((90, None), (180, None), (270, (100, 50, 500, 350)), (0, (100, 50, 500, 350))):
            with self.subTest(rotate=rotate, box=box):
                path, props = self.poster(self.page(rotate=rotate, box=box), columns=2)
                width, height = (400, 300) if box else (595.276, 841.89)
                if rotate % 180:
                    width, height = height, width
                self.assertAlmostEqual(props["poster_mm"][0] / props["poster_mm"][1], width / height, delta=0.01)
                sheet = self.sheets(path)[-props["columns"]]      # the lower left one shows the corner of the page
                with pikepdf.open(path) as pdf:
                    form = pdf.pages[0].Resources.XObject.Page
                    a, b, c, d, e, f = [float(n) for n in form.get("/Matrix", (1, 0, 0, 1, 0, 0))]
                    corners = [(x * a + y * c + e, x * b + y * d + f) for x in map(float, form.BBox[::2]) for y in map(float, form.BBox[1::2])]
                corner = [min(p[i] for p in corners) * sheet[1] * 25.4 / 72 + sheet[2 + i] for i in (0, 1)]
                self.assertTrue(all(7.99 <= place < sheet[0][i] for i, place in enumerate(corner)), corner)

    def test_what_cannot_be_printed(self):
        page = self.page()
        self.assertIn("page 5 does not exist", self.poster(page, page=5)[0])
        self.assertIn("200 is the most", self.poster(page, width=9000)[0])
        with open(self.poster(page)[0], "rb") as one, open(self.poster(page)[0], "rb") as two:
            self.assertEqual(one.read(), two.read())


class PopupNoteTests(unittest.TestCase):
    def test_a_comment_window_is_not_counted_as_an_annotation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "notes.pdf")
            with pikepdf.new() as pdf:
                page = pdf.add_blank_page(page_size=(200, 200))
                note = pdf.make_indirect(pikepdf.Dictionary(
                    Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Text, Rect=[10, 10, 30, 30], Contents="check this"))
                popup = pdf.make_indirect(pikepdf.Dictionary(
                    Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Popup, Rect=[40, 40, 140, 100], Parent=note))
                note.Popup = popup
                page.obj.Annots = pikepdf.Array([note, popup])
                pdf.save(path)
            request = {"jsonrpc": "2.0", "id": 0, "method": "invoke", "params": {
                "capability": "document.extract.annotations@1", "settings": {},
                "inputs": {"document": {"path": path, "format": "pdf"}}, "output_dir": folder}}
            reply = subprocess.run([sys.executable, "-I", "-X", "utf8", ADAPTER], input=json.dumps(request) + "\n",
                                   capture_output=True, text=True, encoding="utf-8").stdout
            with open(json.loads(reply)["result"]["outputs"]["annotations"]["path"], encoding="utf-8") as stream:
                report = json.load(stream)
        self.assertEqual(report["annotation_count"], 1)
        self.assertEqual([item["type"] for item in report["annotations"]], ["Text"])


if __name__ == "__main__":
    unittest.main()
