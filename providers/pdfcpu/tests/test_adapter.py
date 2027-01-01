"""Provider tests for pdfcpu adapter, run inside its isolated environment."""
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import zipfile

import pikepdf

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
        self.assertEqual(len(res["bindings"]), 12)
        self.assertIn("document.pdf.page-labels@1", res["bindings"])

    def test_edits_keep_dates_and_repeat_byte_for_byte(self):
        cases = (("delete-pages", {"pages": "2"}), ("extract-pages", {"pages": "1"}),
                 ("rotate", {"degrees": 90}), ("watermark", {"text": "Review"}), ("page-numbers", {}),
                 ("split", {"span": 1}), ("merge", {"extra_pdfs": SAMPLE_PDF}), ("resize-pages", {"size": "a5"}),
                 ("page-labels", {"sections": [{"page": 1, "prefix": "Sheet-"}]}))

        def run(cap, settings):
            reply = self.invoke(f"document.pdf.{cap}@1", settings=settings)
            self.assertIn("result", reply, reply)
            output, = reply["result"]["outputs"].values()
            with open(output["path"], "rb") as stream:
                data = stream.read()
            self.assertEqual(output["props"]["bytes"], len(data))
            return data

        first = {cap: run(cap, settings) for cap, settings in cases}
        time.sleep(1.05)
        with pikepdf.open(SAMPLE_PDF) as source:
            dates = {key: str(source.docinfo.get(key, "")) for key in ("/CreationDate", "/ModDate")}
        for cap, settings in cases:
            with self.subTest(cap=cap):
                second = run(cap, settings)
                self.assertTrue(first[cap] == second, f"{cap} changed between identical runs")
                if cap == "split":
                    with zipfile.ZipFile(io.BytesIO(second)) as bundle:
                        pages = [bundle.read(name) for name in bundle.namelist() if name.endswith(".pdf")]
                    self.assertEqual(len(pages), 2)
                else:
                    pages = [second]
                for data in pages:
                    with pikepdf.open(io.BytesIO(data)) as pdf:
                        self.assertEqual({key: str(pdf.docinfo.get(key, "")) for key in dates}, dates)

    def test_editing_an_undated_pdf_keeps_it_undated(self):
        path = self.pdf(2)
        reply = self.invoke("document.pdf.rotate@1", path, {"degrees": 90})
        with pikepdf.open(reply["result"]["outputs"]["document"]["path"]) as pdf:
            self.assertNotIn("/CreationDate", pdf.docinfo)
            self.assertNotIn("/ModDate", pdf.docinfo)

    def test_extract_and_delete_pages(self):
        ext = self.invoke("document.pdf.extract-pages@1", settings={"pages": "1"})["result"]["outputs"]["document"]
        self.assertEqual(ext["props"]["pages"], 1)

        dele = self.invoke("document.pdf.delete-pages@1", settings={"pages": "2"})["result"]["outputs"]["document"]
        self.assertEqual(dele["props"]["pages"], 1)

    def test_delete_pages_outside_document_fails(self):
        res = self.invoke("document.pdf.delete-pages@1", settings={"pages": "99"})
        self.assertIn("matches no page", res.get("error", {}).get("message", ""), res)
        mixed = self.invoke("document.pdf.delete-pages@1", settings={"pages": "2,99"})
        self.assertEqual(mixed["result"]["outputs"]["document"]["props"]["pages"], 1)

    def test_extract_pages_outside_document_fails(self):
        for pages in ("3", "0", "2-1"):
            res = self.invoke("document.pdf.extract-pages@1", settings={"pages": pages})
            self.assertIn("matches no page", res.get("error", {}).get("message", ""), pages)

    def book(self):
        """Six pages with what a real document carries: bookmarks, links, a form, page numbering, a title, a file."""
        path = os.path.join(self.tmp, "book.pdf")
        with pikepdf.new() as pdf:
            font = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1,
                                                        BaseFont=pikepdf.Name.Helvetica))
            for number in range(1, 7):
                pdf.add_blank_page()
                page = pdf.pages[-1]
                page.obj.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
                page.obj.Contents = pdf.make_stream(f"BT /F1 12 Tf 72 700 Td (Sheet {number}) Tj ET".encode())
            sheets = [page.obj for page in pdf.pages]
            pdf.docinfo["/Title"], pdf.docinfo["/Author"] = "Field notes", "A. Writer"
            pdf.attachments["notes.txt"] = b"kept with the document"
            pdf.Root.Dests = pikepdf.Dictionary(five=pikepdf.Array([sheets[4], pikepdf.Name.Fit]))
            pdf.Root.OpenAction = pikepdf.Array([sheets[1], pikepdf.Name.Fit])
            pdf.Root.PageLabels = pikepdf.Dictionary(Nums=pikepdf.Array([
                0, pikepdf.Dictionary(S=pikepdf.Name.r), 2, pikepdf.Dictionary(S=pikepdf.Name.D)]))
            with pdf.open_outline() as outline:
                two = pikepdf.OutlineItem("Two", 1)
                two.children.extend([pikepdf.OutlineItem("Two, first part", 1), pikepdf.OutlineItem("Three", 2)])
                five = pikepdf.OutlineItem("Five")
                five.obj = pdf.make_indirect(pikepdf.Dictionary(Title="Five", Dest=pikepdf.Name("/five")))
                six = pikepdf.OutlineItem("Six", action=pikepdf.Dictionary(
                    S=pikepdf.Name.GoTo, D=pikepdf.Array([sheets[5], pikepdf.Name.Fit])))
                outline.root.extend([pikepdf.OutlineItem("One", 0), two, pikepdf.OutlineItem("Four", 3), five, six])

            def note(sheet, **entries):
                made = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Annot, Rect=[72, 600, 200, 620],
                                                            P=sheet, **entries))
                sheet.Annots = pikepdf.Array(list(sheet.get("/Annots", [])) + [made])
                return made

            note(sheets[0], Subtype=pikepdf.Name.Link, Dest=pikepdf.Array([sheets[1], pikepdf.Name.Fit]))
            note(sheets[0], Subtype=pikepdf.Name.Link, A=pikepdf.Dictionary(
                S=pikepdf.Name.GoTo, D=pikepdf.Array([sheets[2], pikepdf.Name.Fit])))
            # A link to a site that then turns to sheet 2: it stays, and must not keep the sheet in the file.
            note(sheets[0], Subtype=pikepdf.Name.Link, A=pikepdf.Dictionary(
                S=pikepdf.Name.URI, URI=pikepdf.String("https://example.org/"), Next=pikepdf.Dictionary(
                    S=pikepdf.Name.GoTo, D=pikepdf.Array([sheets[1], pikepdf.Name.Fit]))))
            text = {"FT": pikepdf.Name.Tx, "DA": "/F1 12 Tf 0 g"}
            name = note(sheets[0], Subtype=pikepdf.Name.Widget, T="name", V="Ada", **text)
            secret = note(sheets[1], Subtype=pikepdf.Name.Widget, T="secret", V="only on sheet 2", **text)
            group = pdf.make_indirect(pikepdf.Dictionary(T="code", V="X-1", **text))
            group.Kids = pikepdf.Array([note(sheets[1], Subtype=pikepdf.Name.Widget, Parent=group),
                                        note(sheets[2], Subtype=pikepdf.Name.Widget, Parent=group)])
            pdf.Root.AcroForm = pikepdf.Dictionary(Fields=pikepdf.Array([name, secret, group]),
                                                   CO=pikepdf.Array([secret, name]))
            pdf.save(path, min_version="1.7")
        return path

    def sheets(self, pdf):
        """The number written on each page, so a test can say which pages are left."""
        return [int(page.Contents.read_bytes().split(b"(Sheet ")[1].split(b")")[0]) for page in pdf.pages]

    def bookmarks(self, pdf):
        """Each bookmark as (depth, title, the sheet it opens)."""
        numbers = {page.objgen: sheet for page, sheet in zip(pdf.pages, self.sheets(pdf))}

        def lands(holder):
            place = holder.get("/Dest")
            if place is None:
                place = holder.A.D
            if isinstance(place, pikepdf.Name):
                place = pdf.Root.Dests[str(place)]
            return numbers.get(place[0].objgen)

        def walk(items, depth):
            for item in items:
                yield depth, item.title, lands(item.obj)
                yield from walk(item.children, depth + 1)

        with pdf.open_outline() as outline:
            return list(walk(outline.root, 1))

    def test_page_labels_replace_navigation_only(self):
        source = self.book()
        with open(source, "rb") as stream:
            original = stream.read()
        sections = [{"page": 1, "style": "roman"}, {"page": 3}, {"page": 5, "prefix": "A-"}]
        result = self.invoke("document.pdf.page-labels@1", source, {"sections": sections})
        self.assertIn("result", result, result)
        out = result["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["sections"], 3)
        with pikepdf.open(source) as before, pikepdf.open(out["path"]) as pdf:
            self.assertEqual([p.label for p in pdf.pages], ["i", "ii", "1", "2", "A-1", "A-2"])
            self.assertEqual(list(pikepdf.NumberTree(pdf.Root.PageLabels).keys()), [0, 2, 4])
            self.assertEqual([p.Contents.read_raw_bytes() for p in pdf.pages],
                             [p.Contents.read_raw_bytes() for p in before.pages])
            self.assertEqual(self.bookmarks(pdf), self.bookmarks(before))
            self.assertEqual(pdf.pages[0].Annots[0].Dest[0].objgen, pdf.pages[1].objgen)
            self.assertEqual(str(pdf.Root.AcroForm.Fields[0].V), "Ada")
            self.assertEqual(pdf.attachments["notes.txt"].get_file().read_bytes(), b"kept with the document")
        with open(source, "rb") as stream:
            self.assertEqual(stream.read(), original)
        with self.after("extract-pages", out["path"], "2,4,5") as part:
            self.assertEqual([p.label for p in part.pages], ["ii", "2", "A-1"])

    def test_page_labels_defaults_and_styles(self):
        source = self.book()
        sections = [{"page": 1, "style": "upper-roman", "start": 4}, {"page": 3, "style": "letters"},
                    {"page": 4, "style": "upper-letters"}, {"page": 5, "prefix": "جلد-", "start": 9}]
        for settings, want in [({}, list("123456")), ({"sections": json.dumps(sections)},
                                                     ["IV", "V", "a", "A", "جلد-9", "جلد-10"])]:
            reply = self.invoke("document.pdf.page-labels@1", source, settings)
            with pikepdf.open(reply["result"]["outputs"]["document"]["path"]) as pdf:
                self.assertEqual([page.label for page in pdf.pages], want)

    def test_page_labels_keep_encoded_image_and_rotation(self):
        source = os.path.join(self.tmp, "picture.pdf")
        with pikepdf.new() as pdf:
            page = pdf.add_blank_page()
            page.obj.Rotate = 90
            image = pdf.make_stream(b"FF8020>", Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image,
                                    Width=1, Height=1, BitsPerComponent=8, ColorSpace=pikepdf.Name.DeviceRGB,
                                    Filter=pikepdf.Name.ASCIIHexDecode)
            page.obj.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Pic=image))
            page.obj.Contents = pdf.make_stream(b"q 40 0 0 40 10 20 cm /Pic Do Q")
            pdf.save(source, compress_streams=False, stream_decode_level=pikepdf.StreamDecodeLevel.none)
        result = self.invoke("document.pdf.page-labels@1", source, {"sections": [{"page": 1, "prefix": "Art "}]})
        with pikepdf.open(result["result"]["outputs"]["document"]["path"]) as pdf:
            page = pdf.pages[0]
            self.assertEqual(page.label, "Art 1")
            self.assertEqual(page.Rotate, 90)
            self.assertEqual(page.Resources.XObject.Pic.read_raw_bytes(), b"FF8020>")
            self.assertEqual(page.Resources.XObject.Pic.Filter, "/ASCIIHexDecode")

    def test_page_labels_invalid_sections(self):
        bad = [([], "nonempty"), ("not JSON", "JSON"), ([{"page": 2}], "first section"),
               ([{"page": 1}, {"page": 1}], "after"), ([{"page": 1}, {"page": 3}], "1 to 2"),
               ([{"page": True}], "whole page"), ([{"page": 1, "start": 0}], "starting number"),
               ([{"page": 1, "start": 5000, "style": "roman"}], "Roman numeral"),
               ([{"page": 1, "style": "unknown"}], "style"), ([{"page": 1, "prefix": 1}], "prefix"),
               ([{"page": 1, "prefx": "A"}], "accepts only")]
        for sections, reason in bad:
            with self.subTest(sections=sections):
                reply = self.invoke("document.pdf.page-labels@1", settings={"sections": sections})
                self.assertIn(reason, reply["error"]["message"])
                self.assertIn("sections", reply["error"]["data"]["fix"])

    def test_page_labels_refuse_signed_and_encrypted_inputs(self):
        path = os.path.join(self.tmp, "protected.pdf")
        with pikepdf.open(SAMPLE_PDF) as pdf:
            pdf.save(path, encryption=pikepdf.Encryption(owner="owner", user=""))
            self.assertIn("password-protected", self.invoke("document.pdf.page-labels@1", path)["error"]["message"])
            field = pdf.make_indirect(pikepdf.Dictionary(FT=pikepdf.Name.Sig, T="approval"))
            pdf.Root.AcroForm = pikepdf.Dictionary(Fields=[field])
            pdf.save(path)
            self.assertIn("result", self.invoke("document.pdf.page-labels@1", path))
            signature = pikepdf.Dictionary(Type=pikepdf.Name.Sig, Contents=b"sample", ByteRange=[0, 10, 30, 20])
            field.V = signature
            pdf.save(path)
            self.assertIn("signature", self.invoke("document.pdf.page-labels@1", path)["error"]["message"])
            field.V = pdf.make_indirect(signature)
            pdf.save(path)
            self.assertIn("signature", self.invoke("document.pdf.page-labels@1", path)["error"]["message"])

    def pages_after(self, cap, pages):
        return self.after(cap, self.book(), pages)

    def test_delete_pages_keeps_the_rest_of_the_document(self):
        with self.pages_after("delete-pages", "2") as pdf:
            self.assertEqual(self.sheets(pdf), [1, 3, 4, 5, 6])
            # The bookmark of the removed page is gone, and the one below it that leads to a kept page has moved up.
            self.assertEqual(self.bookmarks(pdf), [(1, "One", 1), (1, "Three", 3), (1, "Four", 4), (1, "Five", 5),
                                                   (1, "Six", 6)])
            self.assertEqual((str(pdf.docinfo["/Title"]), str(pdf.docinfo["/Author"])), ("Field notes", "A. Writer"))
            self.assertEqual(pdf.attachments["notes.txt"].get_file().read_bytes(), b"kept with the document")
            # Page ii went, so the pages are called i, 1, 2, 3, 4 as before, not i, ii, 1, 2, 3.
            self.assertEqual([page.label for page in pdf.pages], ["i", "1", "2", "3", "4"])
            self.assertNotIn("/OpenAction", pdf.Root)       # it opened the removed page

            links = [note for note in pdf.pages[0].Annots if note.Subtype == "/Link"]
            self.assertEqual(len(links), 2)                 # the link to the removed page went with it
            self.assertEqual(links[0].A.D[0].objgen, pdf.pages[1].objgen)
            self.assertEqual(str(links[1].A.URI), "https://example.org/")

            fields = {str(field.T): field for field in pdf.Root.AcroForm.Fields}
            self.assertEqual(sorted(fields), ["code", "name"])
            self.assertEqual(str(fields["name"].V), "Ada")
            self.assertEqual([box.objgen for box in fields["code"].Kids], [pdf.pages[1].Annots[0].objgen])
            self.assertEqual([str(field.T) for field in pdf.Root.AcroForm.CO], ["name"])

            # Nothing of the removed page is left behind in the file for someone to dig out.
            kept = b"".join(item.read_bytes() for item in pdf.objects if isinstance(item, pikepdf.Stream))
            self.assertIn(b"Sheet 3", kept)
            self.assertNotIn(b"Sheet 2", kept)
            self.assertFalse([item for item in pdf.objects
                              if isinstance(item, pikepdf.Dictionary) and "only on sheet 2" in str(item.get("/V", ""))])

    def test_extract_pages_keeps_the_rest_of_the_document(self):
        with self.pages_after("extract-pages", "3-5") as pdf:
            self.assertEqual(self.sheets(pdf), [3, 4, 5])
            self.assertEqual(self.bookmarks(pdf), [(1, "Three", 3), (1, "Four", 4), (1, "Five", 5)])
            self.assertEqual(str(pdf.docinfo["/Title"]), "Field notes")
            self.assertEqual(list(pdf.attachments), ["notes.txt"])
            self.assertEqual([page.label for page in pdf.pages], ["1", "2", "3"])
            self.assertEqual([str(field.T) for field in pdf.Root.AcroForm.Fields], ["code"])
            kept = b"".join(item.read_bytes() for item in pdf.objects if isinstance(item, pikepdf.Stream))
            self.assertFalse([sheet for sheet in (1, 2, 6) if b"Sheet %d" % sheet in kept])

    def test_a_bookmark_keeps_the_ones_below_it_when_its_own_page_stays(self):
        with self.pages_after("delete-pages", "3") as pdf:
            self.assertEqual(self.bookmarks(pdf)[:3], [(1, "One", 1), (1, "Two", 2), (2, "Two, first part", 2)])
            self.assertEqual([page.label for page in pdf.pages], ["i", "ii", "2", "3", "4"])

    def tagged(self):
        """Three pages with the tags a screen reader follows, a picture description, and places that have names."""
        path = os.path.join(self.tmp, "tagged.pdf")
        with pikepdf.new() as pdf:
            for number in range(3):
                pdf.add_blank_page()
                pdf.pages[-1].obj.Contents = pdf.make_stream(b"/P <</MCID 0>> BDC EMC")
                pdf.pages[-1].obj.StructParents = number
            sheets = [page.obj for page in pdf.pages]
            link = pdf.make_indirect(pikepdf.Dictionary(
                Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link, Rect=[72, 600, 200, 620],
                Dest=pikepdf.String("second"), StructParent=3))
            sheets[0].Annots = pikepdf.Array([link])
            names = pdf.make_indirect(pikepdf.Dictionary(
                Limits=[pikepdf.String("second"), pikepdf.String("third")],
                Names=[pikepdf.String("second"), pikepdf.Array([sheets[1], pikepdf.Name.Fit]),
                       pikepdf.String("third"), pikepdf.Array([sheets[2], pikepdf.Name.Fit])]))
            pdf.Root.Names = pikepdf.Dictionary(Dests=pikepdf.Dictionary(Kids=[names]))

            tags = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.StructTreeRoot))

            def part(kind, parent, **entries):
                return pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.StructElem, S=pikepdf.Name("/" + kind),
                                                            P=parent, **entries))

            whole = part("Document", tags)
            first = part("P", whole, Pg=sheets[0], K=[0, pikepdf.Dictionary(Type=pikepdf.Name.OBJR, Obj=link)])
            middle, last = part("Sect", whole), part("Sect", whole)
            second = part("P", middle, Pg=sheets[1], K=0)
            third = part("P", last, K=pikepdf.Dictionary(Type=pikepdf.Name.MCR, Pg=sheets[2], MCID=0))
            # The description of a picture names no page of its own, as in a PDF written by Typst.
            charts = [part("Figure", middle, Alt="chart of sheet 2", K=[], ID=pikepdf.String("chart2")),
                      part("Figure", last, Alt="chart of sheet 3", K=[], ID=pikepdf.String("chart3"))]
            middle.K, last.K = [second, charts[0]], [third, charts[1]]
            tags.IDTree = pikepdf.Dictionary(Names=[pikepdf.String("chart2"), charts[0],
                                                    pikepdf.String("chart3"), charts[1]])
            whole.K = [first, middle, last]
            tags.K = whole
            tags.ParentTree = pikepdf.Dictionary(Nums=[0, [first], 1, [second], 2, [third], 3, first])
            tags.ParentTreeNextKey = 4
            pdf.Root.StructTreeRoot = tags
            pdf.Root.MarkInfo, pdf.Root.Lang = pikepdf.Dictionary(Marked=True), "en"
            with pdf.open_outline() as outline:
                heading, inside = pikepdf.OutlineItem("Part two"), pikepdf.OutlineItem("Second")
                inside.obj = pdf.make_indirect(pikepdf.Dictionary(Title="Second", Dest=pikepdf.String("second")))
                heading.children.append(inside)
                outline.root.extend([heading, pikepdf.OutlineItem("Third", 2)])
            pdf.save(path, min_version="1.7")
        return path

    def after(self, cap, source, pages):
        return pikepdf.open(self.invoke(f"document.pdf.{cap}@1", source, {"pages": pages})
                            ["result"]["outputs"]["document"]["path"])

    def described(self, pdf):
        return sorted(str(item.Alt) for item in pdf.objects if isinstance(item, pikepdf.Dictionary) and "/Alt" in item)

    def test_delete_pages_takes_the_page_out_of_the_tags_and_the_named_places(self):
        with self.after("delete-pages", self.tagged(), "2") as pdf:
            self.assertEqual(len(pdf.pages), 2)
            # A screen reader still gets the two pages that are left, in order, and nothing of the one that went.
            whole = pdf.Root.StructTreeRoot.K
            self.assertEqual([str(part.S) for part in whole.K], ["/P", "/Sect"])
            self.assertEqual([part.objgen for part in (whole.K[0].Pg, whole.K[1].K[0].K.Pg)],
                             [page.objgen for page in pdf.pages])
            self.assertEqual(list(whole.K[0].K), [0])       # the link to the removed page is no longer listed
            self.assertEqual(self.described(pdf), ["chart of sheet 3"])
            self.assertEqual(sorted(pikepdf.NumberTree(pdf.Root.StructTreeRoot.ParentTree).keys()), [0, 2])
            self.assertEqual(list(pikepdf.NameTree(pdf.Root.StructTreeRoot.IDTree).keys()), ["chart3"])
            self.assertEqual((pdf.Root.MarkInfo.Marked, str(pdf.Root.Lang)), (True, "en"))
            self.assertNotIn("/Annots", pdf.pages[0])
            # The name of the removed place is gone, and the other name still leads to its page.
            places = dict(pikepdf.NameTree(pdf.Root.Names.Dests).items())
            self.assertEqual(list(places), ["third"])
            self.assertEqual(places["third"][0].objgen, pdf.pages[1].objgen)
            with pdf.open_outline() as outline:             # a heading that only held the removed page goes too
                self.assertEqual([item.title for item in outline.root], ["Third"])
        with self.after("delete-pages", self.tagged(), "3") as pdf:
            self.assertEqual(self.described(pdf), ["chart of sheet 2"])
            self.assertEqual(pdf.pages[0].Annots[0].Dest, pikepdf.String("second"))
            with pdf.open_outline() as outline:
                self.assertEqual([(item.title, len(item.children)) for item in outline.root], [("Part two", 1)])
        with self.after("extract-pages", self.tagged(), "1") as pdf:
            self.assertEqual((self.described(pdf), "/Names" in pdf.Root), ([], False))
            with pdf.open_outline() as outline:
                self.assertEqual(list(outline.root), [])

    def test_pages_keep_the_size_and_turn_that_their_folder_gave_them(self):
        path = os.path.join(self.tmp, "folders.pdf")
        with pikepdf.new() as pdf:
            sheets = [pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Page)) for _ in range(4)]
            near = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Pages, Kids=sheets[:2], Count=2,
                                                        MediaBox=[0, 0, 300, 200], Rotate=90))
            far = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Pages, Kids=sheets[2:], Count=2,
                                                       MediaBox=[0, 0, 200, 300]))
            top = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Pages, Kids=[near, far], Count=4,
                                                       Resources=pikepdf.Dictionary(), CropBox=[10, 10, 190, 190]))
            for sheet, folder in zip(sheets, (near, near, far, far)):
                sheet.Parent = folder
            near.Parent = far.Parent = pdf.Root.Pages = top
            pdf.save(path, min_version="1.7")

        def given(page, key):
            holder = page.obj
            while key not in holder:
                holder = holder.Parent
            return holder[key]

        with self.after("delete-pages", path, "1,3") as pdf:
            self.assertEqual([[int(side) for side in given(page, "/MediaBox")] for page in pdf.pages],
                             [[0, 0, 300, 200], [0, 0, 200, 300]])
            self.assertEqual([int(given(page, "/CropBox")[2]) for page in pdf.pages], [190, 190])
            self.assertEqual(int(given(pdf.pages[0], "/Rotate")), 90)
            self.assertNotIn("/Rotate", pdf.pages[1])

    def test_pages_leave_a_pdf_whose_extras_are_damaged(self):
        """A reader shows such a file without complaint, so a page can be taken out of it as well."""
        harm = {"page numbering": lambda pdf: setattr(pdf.Root.PageLabels.Nums[1], "St", pikepdf.Name.x),
                "numbering rules": lambda pdf: setattr(pdf.Root.PageLabels, "Nums", pikepdf.Array([0, pikepdf.Name.r])),
                "field boxes": lambda pdf: setattr(pdf.Root.AcroForm.Fields[2], "Kids", pikepdf.Array([1])),
                "calculation order": lambda pdf: setattr(pdf.Root.AcroForm, "CO", pikepdf.Array([1, 2])),
                "old list of places": lambda pdf: setattr(pdf.Root, "Dests", pikepdf.Array([1])),
                "a link": lambda pdf: setattr(pdf.pages[0].obj.Annots[0], "Dest", pikepdf.Array([1]))}
        for part, damage in harm.items():
            path = os.path.join(self.tmp, "damaged.pdf")
            with pikepdf.open(self.book()) as pdf:
                damage(pdf)
                pdf.save(path)
            with self.after("delete-pages", path, "2") as pdf:
                self.assertEqual(self.sheets(pdf), [1, 3, 4, 5, 6], part)

    def test_a_page_selection_means_what_it_did_before(self):
        for cap, pages, left in (("extract-pages", "5,1", [1, 5]), ("extract-pages", "odd", [1, 3, 5]),
                                 ("extract-pages", "2-,!4", [2, 3, 5, 6]), ("extract-pages", "l", [6]),
                                 ("extract-pages", "1,1,3", [1, 3]), ("delete-pages", "4-", [1, 2, 3]),
                                 ("delete-pages", "even", [1, 3, 5]), ("delete-pages", "1,l", [2, 3, 4, 5])):
            with self.pages_after(cap, pages) as pdf:
                self.assertEqual(self.sheets(pdf), left, (cap, pages))
        whole = self.invoke("document.pdf.delete-pages@1", self.book(), {"pages": "1-"})
        self.assertIn("needs at least one page", whole["error"]["message"])

    def test_encrypt(self):
        enc = self.invoke("document.pdf.encrypt@1", settings={"user_password": "pw1", "owner_password": "pw2"})
        self.assertTrue(enc["result"]["outputs"]["document"]["props"]["encrypted"])

    def test_encryption_example_inside_a_comment_is_still_a_plain_pdf(self):
        path = os.path.join(self.tmp, "example.pdf")
        with open(SAMPLE_PDF, "rb") as f:
            data = f.read().replace(b"startxref", b"% A PDF can contain /Encrypt << ... >>\nstartxref")
        with open(path, "wb") as out:
            out.write(data)
        res = self.invoke("document.pdf.rotate@1", pdf_path=path, settings={"degrees": 90})
        self.assertEqual(res["result"]["outputs"]["document"]["props"]["pages"], 2)

    def test_a_lock_in_the_trailer_is_not_mistaken_for_a_plain_pdf(self):
        locked = os.path.join(self.tmp, "locked.pdf")
        with open(SAMPLE_PDF, "rb") as f:
            head, trailer, tail = f.read().rpartition(b"trailer")
        lock = b"/Encrypt<</Filter/Standard/V 1/R 2/P -4/O<" + b"00" * 32 + b">/U<" + b"00" * 32 + b">>>"
        with open(locked, "wb") as f:
            f.write(head + trailer + tail.replace(b"<<", b"<<" + lock, 1))
        for cap in ("rotate", "extract-pages", "merge", "watermark", "encrypt"):
            res = self.invoke(f"document.pdf.{cap}@1", pdf_path=locked)
            self.assertIn("document.pdf.decrypt", res.get("error", {}).get("message", ""), cap)
        res = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": locked})
        self.assertIn("document.pdf.decrypt", res.get("error", {}).get("message", ""))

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

    def test_text_the_font_cannot_draw_is_rejected(self):
        for cap, key in (("document.pdf.watermark@1", "text"), ("document.pdf.page-numbers@1", "format")):
            res = self.invoke(cap, settings={key: "Secret 机密"})
            self.assertIn("机密", res.get("error", {}).get("message", ""), (cap, res))
            self.assertIn("result", self.invoke(cap, settings={key: "Café “50 €”"}), cap)

    def pdf(self, pages):
        path = os.path.join(self.tmp, "pages.pdf")
        with pikepdf.new() as pdf:
            for _ in range(pages):
                pdf.add_blank_page()
            pdf.save(path)
        return path

    def stamped(self, path):
        """The text of every stamp. pdfcpu writes it as one plain string per line."""
        with pikepdf.open(path) as pdf:
            return [b"".join(bytes(operands[0]) for form in page.obj.Resources.XObject.values()
                             for operands, operator in pikepdf.parse_content_stream(form)
                             if str(operator) == "Tj").decode("cp1252") for page in pdf.pages]

    def stamp_boxes(self, cap, settings, *sizes):
        """The corners of the stamp on each page, as (left, bottom, right, top)."""
        path = os.path.join(self.tmp, "sized.pdf")
        with pikepdf.new() as pdf:
            for size in sizes:
                pdf.add_blank_page(page_size=size)
            pdf.save(path)
        res = self.invoke(f"document.pdf.{cap}@1", path, settings)
        boxes = []
        with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as pdf:
            for page in pdf.pages:
                a, b, c, d, e, f = next([float(n) for n in operands] for operands, operator in pikepdf.parse_content_stream(page)
                                        if str(operator) == "cm")
                x0, y0, x1, y1 = (float(n) for n in next(iter(page.obj.Resources.XObject.values())).BBox)
                corners = [(a * x + c * y + e, b * x + d * y + f) for x in (x0, x1) for y in (y0, y1)]
                boxes.append((min(x for x, _ in corners), min(y for _, y in corners),
                              max(x for x, _ in corners), max(y for _, y in corners)))
        return boxes

    def assertOnPage(self, box, size):
        self.assertGreaterEqual(min(box[:2]), -1, (box, size))
        self.assertLessEqual(box[2], size[0] + 1, (box, size))
        self.assertLessEqual(box[3], size[1] + 1, (box, size))

    def test_page_numbers_have_a_normal_size(self):
        # The box has a margin of 12 points on every side.
        for fmt in ("%p", "Page %p of %P", "Quarterly report, page %p of %P"):
            for position in ("bc", "tr"):
                with self.subTest(fmt=fmt, position=position):
                    size = (595, 842)
                    box = self.stamp_boxes("page-numbers", {"format": fmt, "position": position}, size)[0]
                    self.assertOnPage(box, size)
                    self.assertLess(box[3] - box[1], 45)
                    self.assertGreater(box[3] - box[1], 30)
                    self.assertTrue(box[1] < 1 if position == "bc" else box[3] > 841, box)
        slide = self.stamp_boxes("page-numbers", {}, (1920, 1080))[0]
        self.assertGreater(slide[3] - slide[1], 40)      # larger on a large page, but still small beside it
        self.assertLess(slide[3] - slide[1], 70)

    def test_mixed_pages_keep_numbers_small_enough_for_a4(self):
        first, second = self.stamp_boxes("page-numbers", {}, (595, 842), (1920, 1080))
        self.assertLess(first[3] - first[1], 40)
        self.assertOnPage(first, (595, 842))
        self.assertOnPage(second, (1920, 1080))

    def test_long_page_number_text_stays_on_the_page(self):
        size = (300, 400)
        self.assertOnPage(self.stamp_boxes("page-numbers", {"format": "A very long title of a report " * 4 + "%p of %P"}, size)[0], size)

    def test_watermark_stays_on_the_page_whatever_its_shape(self):
        sizes = (595, 842), (842, 595), (1920, 1080), (400, 400)
        for text in ("A", "No", "TOP\nSECRET", "TOP\\nSECRET", "a\nb\nc\nd", "DRAFT", "Do not copy this document"):
            for size in sizes:
                with self.subTest(text=text, size=size):
                    self.assertOnPage(self.stamp_boxes("watermark", {"text": text}, size)[0], size)
        for box, size in zip(self.stamp_boxes("watermark", {"text": "A"}, *sizes), sizes):
            self.assertOnPage(box, size)
        # An ordinary word keeps the size it had.
        box = self.stamp_boxes("watermark", {}, (595, 842))[0]
        self.assertGreater(box[2] - box[0], 380)

    def test_page_selection_that_cannot_be_read_is_explained(self):
        for cap in ("extract-pages", "delete-pages", "rotate"):
            for pages in ("1;2", "all", "last"):
                with self.subTest(cap=cap, pages=pages):
                    message = self.invoke(f"document.pdf.{cap}@1", settings={"pages": pages})["error"]["message"]
                    self.assertIn(f"cannot read the page selection '{pages}'", message)
                    self.assertIn("such as 1,3-5", message)
        for cap in ("extract-pages", "delete-pages"):
            self.assertIn("no page is chosen", self.invoke(f"document.pdf.{cap}@1", settings={"pages": " "})["error"]["message"])
        self.assertIn("result", self.invoke("document.pdf.rotate@1", settings={"pages": " "}))      # all pages
        self.assertIn("result", self.invoke("document.pdf.extract-pages@1", settings={"pages": "l"}))

    def test_deleting_every_page_is_explained(self):
        message = self.invoke("document.pdf.delete-pages@1", settings={"pages": "1-2"})["error"]["message"]
        self.assertIn("needs at least one page", message)

    def test_percent_signs_are_printed(self):
        for cap, key, text, expected in (
            ("watermark", "text", "50% off", ["50% off"] * 2),
            ("watermark", "text", "100%", ["100%"] * 2),
            ("watermark", "text", "5%% x", ["5%% x"] * 2),
            ("page-numbers", "format", "%p of %P, 100% done", ["1 of 2, 100% done", "2 of 2, 100% done"]),
        ):
            with self.subTest(text=text):
                res = self.invoke(f"document.pdf.{cap}@1", self.pdf(2), {key: text})
                self.assertEqual(self.stamped(res["result"]["outputs"]["document"]["path"]), expected)
        res = self.invoke("document.pdf.watermark@1", settings={"text": "50%pure"})
        self.assertIn("space between", res.get("error", {}).get("message", ""), res)

    def test_page_selections_may_have_spaces(self):
        source = self.pdf(6)
        for cap, pages, left in (("extract-pages", "2, 4", 2), ("extract-pages", "1 - 3 , 5", 4),
                                 ("delete-pages", "2, 4", 4), ("rotate", "2, 4", 6)):
            res = self.invoke(f"document.pdf.{cap}@1", source, {"pages": pages})
            self.assertEqual(res.get("result", {}).get("outputs", {}).get("document", {}).get("props", {}).get("pages"),
                             left, (cap, pages, res))
        res = self.invoke("document.pdf.extract-pages@1", source, {"pages": "1 2"})
        self.assertIn("error", res)     # never read as page 12

    def test_split_parts_are_not_named_after_a_stored_copy(self):
        stored = shutil.copy(SAMPLE_PDF, os.path.join(self.tmp, "a1" * 32 + ".pdf"))
        res = self.invoke("document.pdf.split@1", stored)
        with zipfile.ZipFile(res["result"]["outputs"]["archive"]["path"]) as archive:
            names = ["page_1.pdf", "page_2.pdf"]
            self.assertEqual(archive.namelist(), names + ["manifest.json"])
            self.assertEqual(json.loads(archive.read("manifest.json"))["files"], names)

    def test_split_pages_are_listed_in_page_order(self):
        for span, expected in ((1, [str(n) for n in range(1, 13)]), (5, ["1-5", "6-10", "11-12"])):
            res = self.invoke("document.pdf.split@1", self.pdf(12), {"span": span})
            with zipfile.ZipFile(res["result"]["outputs"]["archive"]["path"]) as archive:
                names = [f"pages_{part}.pdf" for part in expected]
                self.assertEqual(archive.namelist(), names + ["manifest.json"])
                self.assertEqual(json.loads(archive.read("manifest.json"))["files"], names)
                with pikepdf.open(io.BytesIO(archive.read(names[-1]))) as last:
                    self.assertNotIn("/PageLabels", last.Root)

    def test_split_keeps_page_labels_across_chunks(self):
        source = self.pdf(12)
        with pikepdf.open(source, allow_overwriting_input=True) as pdf:
            for number, page in enumerate(pdf.pages, 1):
                page.obj.MediaBox = [0, 0, 400 + number, 600]
            pdf.Root.PageLabels = pikepdf.Dictionary(Nums=pikepdf.Array([
                0, pikepdf.Dictionary(S=pikepdf.Name.r),
                2, pikepdf.Dictionary(S=pikepdf.Name.D),
                8, pikepdf.Dictionary(S=pikepdf.Name.D, P=pdf.make_indirect(pikepdf.String("A-")), St=7)]))
            pdf.save()
        labels = ["i", "ii", "1", "2", "3", "4", "5", "6", "A-7", "A-8", "A-9", "A-10"]
        for span in (1, 5):
            with self.subTest(span=span):
                res = self.invoke("document.pdf.split@1", source, {"span": span})
                with zipfile.ZipFile(res["result"]["outputs"]["archive"]["path"]) as archive:
                    names = json.loads(archive.read("manifest.json"))["files"]
                    chunks, widths = [], []
                    for name in names:
                        with pikepdf.open(io.BytesIO(archive.read(name))) as pdf:
                            chunks.append([page.label for page in pdf.pages])
                            widths.extend(page.MediaBox[2] for page in pdf.pages)
                    self.assertEqual(widths, list(range(401, 413)))
                    self.assertEqual(chunks, [labels[i:i + span] for i in range(0, len(labels), span)])

    def test_split_ignores_unreadable_page_labels(self):
        source = self.pdf(3)
        with pikepdf.open(source, allow_overwriting_input=True) as pdf:
            pdf.Root.PageLabels = pikepdf.Dictionary(Nums=[0, pikepdf.Dictionary(S=pikepdf.Name.D, St="bad")])
            pdf.save()
        res = self.invoke("document.pdf.split@1", source, {"span": 2})
        with zipfile.ZipFile(res["result"]["outputs"]["archive"]["path"]) as archive:
            for name in json.loads(archive.read("manifest.json"))["files"]:
                with pikepdf.open(io.BytesIO(archive.read(name))) as pdf:
                    self.assertNotIn("/PageLabels", pdf.Root)

    def split_parts(self, source, span):
        res = self.invoke("document.pdf.split@1", source, {"span": span})
        with zipfile.ZipFile(res["result"]["outputs"]["archive"]["path"]) as archive:
            return [pikepdf.open(io.BytesIO(archive.read(name)))
                    for name in json.loads(archive.read("manifest.json"))["files"]]

    def test_split_keeps_title_bookmarks_and_links(self):
        source = self.pdf(4)
        with pikepdf.open(source, allow_overwriting_input=True) as pdf:
            pages = [page.obj for page in pdf.pages]
            pdf.docinfo["/Title"], pdf.docinfo["/Author"] = "Annual report", "Zoë"
            pdf.Root.Lang = pikepdf.String("en-GB")
            pdf.Root.Names = pikepdf.Dictionary(Dests=pikepdf.Dictionary(Names=pikepdf.Array(
                [pikepdf.String("fourth"), pikepdf.Array([pages[3], pikepdf.Name.Fit])])))
            view = [pikepdf.Name.XYZ, 0, 500, None]
            with pdf.open_outline() as outline:
                one = pikepdf.OutlineItem("One", pikepdf.Array([pages[0], *view]))
                one.children += [pikepdf.OutlineItem("Two", pikepdf.Array([pages[1], *view])),
                                 pikepdf.OutlineItem("Three", pikepdf.Array([pages[2], *view]))]
                outline.root += [one, pikepdf.OutlineItem("Four", pikepdf.String("fourth"))]

            def link(**leads):
                return pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link,
                                                            Rect=[10, 10, 50, 50], **leads))

            def go(dest):
                return pikepdf.Dictionary(S=pikepdf.Name.GoTo, D=dest)

            pages[0].Annots = pikepdf.Array([
                link(Dest=pikepdf.Array([pages[1], *view])), link(Dest=pikepdf.Array([pages[3], *view])),
                link(A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String("https://example.com")))])
            pages[2].Annots = pikepdf.Array([link(A=go(pikepdf.String("fourth")))])
            pdf.save()

        def shape(items):
            return [(item.title, shape(item.children)) for item in items]

        first, second = self.split_parts(source, 2)
        for part, bookmarks in ((first, [("One", [("Two", [])])]), (second, [("Three", []), ("Four", [])])):
            self.assertEqual((str(part.docinfo.Title), str(part.docinfo.Author), str(part.Root.Lang)),
                             ("Annual report", "Zoë", "en-GB"))
            with part.open_outline() as outline:
                self.assertEqual(shape(outline.root), bookmarks)
                self.assertEqual(outline.root[-1].destination[0].objgen, part.pages[0 if part is first else 1].objgen)
        near, web = first.pages[0].Annots       # the link to page 4 left with page 4
        self.assertEqual((near.Dest[0].objgen, near.Dest[3]), (first.pages[1].objgen, 500))
        self.assertEqual(str(web.A.URI), "https://example.com")
        named, = second.pages[0].Annots
        self.assertEqual(named.A.D[0].objgen, second.pages[1].objgen)
        for part in self.split_parts(source, 1):
            self.assertFalse([note for note in part.pages[0].obj.get("/Annots", []) if "/URI" not in note.get("/A", {})])

    def test_split_keeps_headings_that_lead_nowhere(self):
        source = self.pdf(4)
        with pikepdf.open(source, allow_overwriting_input=True) as pdf:
            def chapter(number):
                return pikepdf.OutlineItem(f"Chapter {number}", pikepdf.Array([pdf.pages[number - 1].obj, pikepdf.Name.Fit]))

            section, inner = pikepdf.OutlineItem("Section"), pikepdf.OutlineItem("Inner")
            section.is_closed = True
            inner.children.append(chapter(4))
            section.children += [chapter(1), chapter(2), inner]
            with pdf.open_outline() as outline:
                outline.root += [section, pikepdf.OutlineItem("Empty"), chapter(4)]
            pdf.save()

        def shape(items):
            return [(item.title, item.is_closed, shape(item.children)) if item.children else item.title for item in items]

        for part, expected in zip(self.split_parts(source, 2), (
                [("Section", True, ["Chapter 1", "Chapter 2"])],
                [("Section", True, [("Inner", False, ["Chapter 4"])]), "Chapter 4"])):
            with part.open_outline() as outline:
                self.assertEqual(shape(outline.root), expected)
                self.assertIsNone(outline.root[0].destination)

    def test_split_keeps_website_bookmarks_and_the_look_of_all(self):
        source = self.pdf(4)
        with pikepdf.open(source, allow_overwriting_input=True) as pdf:
            def go(title, number, **look):
                return pikepdf.OutlineItem(title, pikepdf.Array([pdf.pages[number - 1].obj, pikepdf.Name.Fit]), **look)

            def web(title):
                return pikepdf.OutlineItem(title, action=pikepdf.Dictionary(
                    S=pikepdf.Name.URI, URI=pikepdf.String("https://example.com/" + title)))

            bold = pikepdf.models.outlines.OutlineItemFlag.Bold
            folder = pikepdf.OutlineItem("Folder", color=(1, 0, 0), flags=bold)
            one, four = go("One", 1, flags=bold), go("Four", 4, color=(0, 0, 1))
            near = web("near")
            near.children.append(go("Under link", 3))
            one.children += [near, go("Three", 3)]
            folder.children += [one, four]
            with pdf.open_outline() as outline:
                outline.root += [folder, web("home")]
            pdf.save()

        def shape(items):
            return [(item.title, item.color, int(item.flags), str(item.action.URI) if item.action else None,
                     shape(item.children)) for item in items]

        home = ("home", None, 0, "https://example.com/home", [])
        for part, expected in zip(self.split_parts(source, 2), (
                [("One", None, 2, None, [("near", None, 0, "https://example.com/near", [])])],
                [("Under link", None, 0, None, []), ("Three", None, 0, None, []), ("Four", (0, 0, 1), 0, None, [])])):
            with part.open_outline() as outline:
                self.assertEqual(shape(outline.root), [("Folder", (1, 0, 0), 2, None, expected), home])

    def test_split_forms_can_still_be_filled_in(self):
        source = self.pdf(4)
        with pikepdf.open(source, allow_overwriting_input=True) as pdf:
            both = pdf.make_indirect(pikepdf.Dictionary(FT=pikepdf.Name.Tx, T=pikepdf.String("name"),
                                                        V=pikepdf.String("Jane")))

            def box(page, **field):
                widget = pdf.make_indirect(pikepdf.Dictionary(Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Widget,
                                                              Rect=[50, 50, 150, 70], P=page.obj, **field))
                page.obj.Annots = pikepdf.Array([*page.obj.get("/Annots", []), widget])
                return widget

            both.Kids = pikepdf.Array([box(pdf.pages[1], Parent=both), box(pdf.pages[3], Parent=both)])
            city = box(pdf.pages[3], FT=pikepdf.Name.Tx, T=pikepdf.String("city"), V=pikepdf.String("Lahore"))
            pdf.Root.AcroForm = pikepdf.Dictionary(Fields=pikepdf.Array([both, city]), DA=pikepdf.String("/Helv 0 Tf"))
            pdf.save()
        for span, expected in ((1, [[], ["name"], [], ["name", "city"]]), (2, [["name"], ["name", "city"]]),
                               (3, [["name"], ["name", "city"]])):
            with self.subTest(span=span):
                for part, names in zip(self.split_parts(source, span), expected):
                    fields = part.Root.get("/AcroForm", {}).get("/Fields", [])
                    self.assertEqual([str(field.T) for field in fields], names)
                    if names:
                        self.assertEqual(str(fields[0].V), "Jane")
                        self.assertEqual(len(fields[0].Kids), 1)

    def test_merge_includes_only_requested_files(self):
        for extras, count in (("", 1), (SAMPLE_PDF, 2)):
            merged = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": extras})
            props = merged["result"]["outputs"]["document"]["props"]
            self.assertEqual(props["pages"], 2 * count)
            self.assertEqual(props["merged_files"], count)

    def test_merge_keeps_the_page_labels_of_every_file(self):
        def book(name, count, *rules):
            path = shutil.move(self.pdf(count), os.path.join(self.tmp, name))
            if rules:
                with pikepdf.open(path, allow_overwriting_input=True) as pdf:
                    pdf.Root.PageLabels = pikepdf.Dictionary(Nums=pikepdf.Array(
                        [part for page, rule in rules for part in (page, pikepdf.Dictionary(rule))]))
                    pdf.save()
            return path

        report = book("report.pdf", 4, (0, {"/S": pikepdf.Name.r}), (2, {"/S": pikepdf.Name.D}))
        annex = book("annex.pdf", 2, (0, {"/S": pikepdf.Name.D, "/P": pikepdf.String("A-"), "/St": 5}))
        plain = book("plain.pdf", 2)
        for files, divider, expected in (
                ((report, annex, plain), False, ["i", "ii", "1", "2", "A-5", "A-6", "1", "2"]),
                ((plain, report), False, ["1", "2", "i", "ii", "1", "2"]),
                ((report, annex), True, ["i", "ii", "1", "2", "", "A-5", "A-6"])):
            with self.subTest(expected=expected):
                res = self.invoke("document.pdf.merge@1", files[0], {"extra_pdfs": ",".join(files[1:]), "divider": divider})
                with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as doc:
                    self.assertEqual([page.label for page in doc.pages], expected)
        res = self.invoke("document.pdf.merge@1", plain, {"extra_pdfs": plain})
        with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as doc:
            self.assertNotIn("/PageLabels", doc.Root)

    def test_merge_titles_keep_each_files_bookmarks_and_destinations(self):
        paths = [shutil.copy(SAMPLE_PDF, os.path.join(self.tmp, name)) for name in ("Café au lait.pdf", "Q1, Q2.pdf")]
        for divider in (False, True):
            with self.subTest(divider=divider):
                res = self.invoke("document.pdf.merge@1", paths[0], {"extra_pdfs": paths[1], "divider": divider})
                with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as doc:
                    destinations = pikepdf.NameTree(doc.Root.Names.Dests)
                    with doc.open_outline() as outline:
                        self.assertEqual([item.title for item in outline.root], ["Café au lait", "Q1, Q2"])
                        for page, item in zip((0, 2 + int(divider)), outline.root):
                            self.assertEqual([child.title for child in item.children], ["CreativeWorkshop", "Page Two"])
                            self.assertEqual(destinations[str(item.destination)][0].objgen, doc.pages[page].objgen)

    def test_merge_keeps_different_attachments_that_share_a_name(self):
        paths = []
        for number, data in enumerate((b"first", b"second", b"first")):
            paths.append(os.path.join(self.tmp, f"{number}.pdf"))
            with pikepdf.open(SAMPLE_PDF) as pdf:
                pdf.attachments["note.txt"] = pikepdf.AttachedFileSpec(pdf, data, filename="note.txt")
                pdf.save(paths[-1])
        res = self.invoke("document.pdf.merge@1", paths[0], {"extra_pdfs": ",".join(paths[1:])})
        with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as doc:
            held = {name: spec.get_file().read_bytes() for name, spec in doc.attachments.items()}
        self.assertEqual(held, {"note.txt": b"first", "note (2).txt": b"second"})

    def test_merge_keeps_the_attachment_filename_and_metadata_when_its_key_is_a_number(self):
        paths = []
        for number, data in enumerate((b"first", b"second")):
            paths.append(os.path.join(self.tmp, f"invoice{number}.pdf"))
            with pikepdf.open(SAMPLE_PDF) as pdf:
                pdf.attachments["0001"] = pikepdf.AttachedFileSpec(
                    pdf, data, filename="invoice.xml", mime_type="application/xml", description="Invoice",
                    relationship=pikepdf.Name.Data, creation_date="D:20260503142500Z", mod_date="D:20260503142600Z")
                pdf.save(paths[-1])
        res = self.invoke("document.pdf.merge@1", paths[0], {"extra_pdfs": paths[1]})
        with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as pdf:
            by_name = {spec.filename: spec for spec in pdf.attachments.values()}
            self.assertEqual(set(by_name), {"invoice.xml", "invoice (2).xml"})
            copy = by_name["invoice (2).xml"]
            self.assertEqual(copy.relationship, pikepdf.Name.Data)
            self.assertEqual(copy.description, "Invoice")
            self.assertEqual(copy.get_file().mime_type, "application/xml")
            self.assertEqual(copy.get_file().read_bytes(), b"second")
            self.assertEqual(copy.get_file().creation_date, by_name["invoice.xml"].get_file().creation_date)
            self.assertEqual(copy.get_file().mod_date, by_name["invoice.xml"].get_file().mod_date)

    def test_merge_keeps_equal_files_with_distinct_names_under_the_same_key(self):
        paths = []
        for name in ("invoice.xml", "receipt.xml"):
            paths.append(os.path.join(self.tmp, name + ".pdf"))
            with pikepdf.open(SAMPLE_PDF) as pdf:
                pdf.attachments["0001"] = pikepdf.AttachedFileSpec(pdf, b"same", filename=name)
                pdf.save(paths[-1])
        res = self.invoke("document.pdf.merge@1", paths[0], {"extra_pdfs": paths[1]})
        with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as pdf:
            self.assertEqual({s.filename for s in pdf.attachments.values()}, {"invoice.xml", "receipt.xml"})

    def test_merge_uses_original_titles_when_paths_are_snapshots(self):
        settings = {"extra_pdfs": SAMPLE_PDF, "_bookmark_titles": ["Résumé", "Appendix A"]}
        res = self.invoke("document.pdf.merge@1", settings=settings)
        with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as doc:
            self.assertEqual(str(doc.Root.Outlines.First.Title), "Résumé")
            self.assertEqual(str(doc.Root.Outlines.Last.Title), "Appendix A")
        res = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": SAMPLE_PDF, "bookmarks": False})
        self.assertEqual(res["result"]["outputs"]["document"]["props"]["pages"], 4)

    def test_duplicate_titles_do_not_take_another_files_name(self):
        settings = {"extra_pdfs": f"{SAMPLE_PDF},{SAMPLE_PDF}", "_bookmark_titles": ["A", "A", "A (2)"]}
        res = self.invoke("document.pdf.merge@1", settings=settings)
        with pikepdf.open(res["result"]["outputs"]["document"]["path"]) as doc:
            with doc.open_outline() as outline:
                self.assertEqual([item.title for item in outline.root], ["A", "A (3)", "A (2)"])

    def test_merge_accepts_commas_in_file_and_folder_names(self):
        folder = os.path.join(self.tmp, "Smith, Jones, Ltd")
        os.mkdir(folder)
        paths = [shutil.copy(SAMPLE_PDF, os.path.join(folder, name)) for name in ("plain.pdf", "a, b.pdf")]
        merged = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": ", ".join(paths)})
        self.assertEqual(merged["result"]["outputs"]["document"]["props"]["merged_files"], 3)
        gone = os.path.join(self.tmp, "gone.pdf")
        res = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": f"{gone},{paths[0]}"})
        self.assertTrue(res["error"]["message"].endswith("gone.pdf"), res)
        res = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": f"{gone},{gone[:-4]}2.pdf"})
        self.assertTrue(res["error"]["message"].endswith("gone.pdf"), res)
        both = shutil.copy(SAMPLE_PDF, paths[0] + ", b.pdf")     # "plain.pdf" exists as well, "b.pdf" does not
        merged = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": both})
        self.assertEqual(merged["result"]["outputs"]["document"]["props"]["merged_files"], 2)

    def test_missing_pdf_in_folder_with_a_dot_and_a_comma(self):
        folder = os.path.join(self.tmp, "Smith.Ltd, Jones, Inc")
        os.mkdir(folder)
        gone = os.path.join(folder, "gone.pdf")
        res = self.invoke("document.pdf.merge@1", settings={"extra_pdfs": f"{gone},{SAMPLE_PDF}"})
        self.assertTrue(res["error"]["message"].endswith(gone), res)

    def test_rotate_outside_document_fails(self):
        res = self.invoke("document.pdf.rotate@1", settings={"pages": "5"})
        self.assertIn("matches no page", res.get("error", {}).get("message", ""), res)
        out = self.invoke("document.pdf.rotate@1", settings={"pages": "2,5"})["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["pages"], 2)
        self.assertEqual(os.listdir(os.path.dirname(out["path"])).count("selection.pdf"), 0)

    def test_extracted_images_are_not_named_after_a_stored_copy(self):
        stored = os.path.join(self.tmp, "a1" * 32 + ".pdf")
        with pikepdf.new() as pdf:
            page = pdf.add_blank_page(page_size=(100, 100))
            image = pikepdf.Stream(pdf, bytes([100]) * 16, Type=pikepdf.Name.XObject, Subtype=pikepdf.Name.Image,
                                   Width=4, Height=4, ColorSpace=pikepdf.Name.DeviceGray, BitsPerComponent=8)
            page.obj.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=image))
            page.obj.Contents = pikepdf.Stream(pdf, b"q 100 0 0 100 0 0 cm /Im0 Do Q")
            pdf.save(stored)
        res = self.invoke("document.extract.images@1", stored)
        with zipfile.ZipFile(res["result"]["outputs"]["archive"]["path"]) as archive:
            names = [name for name in archive.namelist() if name != "manifest.json"]
            self.assertEqual(json.loads(archive.read("manifest.json"))["files"], names)
        self.assertEqual(len(names), 1)
        self.assertTrue(names[0].startswith("page_1_"), names)

    def test_extract_images_outside_document_fails(self):
        res = self.invoke("document.extract.images@1", settings={"pages": "9"})
        self.assertIn("matches no page", res["error"]["message"])
        self.assertIn("result", self.invoke("document.extract.images@1", settings={"pages": "1"}))

    def test_read_form_does_not_hide_pdf_errors(self):
        malformed = os.path.join(self.tmp, "broken.pdf")
        with open(malformed, "wb") as f:
            f.write(b"bad PDF")
        response = self.invoke("document.pdf.read-form@1", pdf_path=malformed)
        self.assertEqual(response["error"]["data"]["code"], "provider.failed")

    def mixed(self):
        """A tall Letter page, a wide one, a small one and a tall one that is shown turned; each has a mark and a link."""
        path = os.path.join(self.tmp, "mixed.pdf")
        with pikepdf.new() as pdf:
            for wide, high, turned in ((612, 792, 0), (792, 612, 0), (300, 400, 0), (612, 792, 90)):
                page = pdf.add_blank_page(page_size=(wide, high))
                page.Contents = pdf.make_stream(b"1 0 0 rg 0 0 %d %d re f" % (wide, high))
                page.Annots = pdf.make_indirect([pikepdf.Dictionary(
                    Type=pikepdf.Name.Annot, Subtype=pikepdf.Name.Link, Rect=[0, 0, wide, high], Border=[0, 0, 0],
                    A=pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String("https://example.com")))])
                page.Rotate = turned
            pdf.save(path)
        return path

    def sizes(self, reply):
        """The pages in millimetres as they are shown, with the share of the paper that the link covers."""
        shown = []
        with pikepdf.open(reply["result"]["outputs"]["document"]["path"]) as pdf:
            for page in pdf.pages:
                left, bottom, right, top = (float(n) for n in page.mediabox)
                wide, high = right - left, top - bottom
                x0, y0, x1, y1 = (float(n) for n in page.Annots[0].Rect)
                share = abs((x1 - x0) * (y1 - y0)) / (wide * high)
                if int(page.get("/Rotate", 0)) % 180:
                    wide, high = high, wide
                shown.append((round(wide * 25.4 / 72), round(high * 25.4 / 72), round(share, 1)))
        return shown

    def resize(self, **settings):
        return self.invoke("document.pdf.resize-pages@1", self.mixed(), settings)

    def test_resize_gives_every_page_one_paper_size(self):
        reply = self.resize(size="a4")
        self.assertEqual([size[:2] for size in self.sizes(reply)], [(210, 297), (297, 210), (210, 297), (297, 210)])
        self.assertTrue(all(share >= 0.9 for *_, share in self.sizes(reply)), self.sizes(reply))    # links move along
        self.assertEqual(reply["result"]["outputs"]["document"]["props"]["changed_pages"], 4)

    def test_resize_orientation_and_turning(self):
        flat = self.sizes(self.resize(size="a4", orientation="portrait"))
        self.assertEqual({size[:2] for size in flat}, {(210, 297)})
        self.assertLess(flat[1][2], 0.7)            # the wide page is smaller, and still the right way up
        turned = self.sizes(self.resize(size="a4", orientation="portrait", turn=True))
        self.assertEqual({size[:2] for size in turned}, {(210, 297)})
        self.assertGreaterEqual(turned[1][2], 0.9)
        self.assertEqual({size[:2] for size in self.sizes(self.resize(size="a5", orientation="landscape"))}, {(210, 148)})

    def test_resize_only_some_pages(self):
        for pages in ("3", " 3 - 3 "):
            reply = self.resize(size="a5", pages=pages)
            self.assertEqual([size[:2] for size in self.sizes(reply)], [(216, 279), (279, 216), (148, 210), (279, 216)])
            self.assertEqual(reply["result"]["outputs"]["document"]["props"]["changed_pages"], 1)
        self.assertIn("matches no page", self.resize(size="a5", pages="9")["error"]["message"])

    def test_resize_uses_page_selection_syntax(self):
        for selection in ("2,l", "even", "2, 4-"):
            with self.subTest(selection=selection):
                reply = self.resize(size="a5", pages=selection)
                self.assertEqual([size[:2] for size in self.sizes(reply)],
                                 [(216, 279), (210, 148), (106, 141), (210, 148)])
        self.assertIn("cannot read the page selection", self.resize(pages="oops")["error"]["message"])

    def test_resize_to_a_custom_size(self):
        sizes = self.sizes(self.resize(size="custom", width=200, height=100))
        self.assertEqual({size[:2] for size in sizes}, {(200, 100)})
        self.assertIn("needs both width and height", self.resize(size="custom", width=200)["error"]["message"])


if __name__ == "__main__":
    unittest.main()
