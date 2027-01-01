"""Tests for document.pdf.table-of-contents."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import fitz

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
ADAPTER = os.path.join(SRC, "adapter.py")


class PdfTableOfContentsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_listed_numbers_are_the_page_labels(self):
        path = self._make_pdf("labelled.pdf", 4, toc=[[1, "Preface", 2], [1, "Start", 3]])
        labelled = os.path.join(self.tmp, "numbered.pdf")
        with fitz.open(path) as doc:
            doc.set_page_labels([{"startpage": 0, "style": "r", "firstpagenum": 1},
                                 {"startpage": 2, "style": "D", "firstpagenum": 1}])
            doc.save(labelled)
        out = self.invoke(labelled)["result"]["outputs"]["document"]["path"]
        with fitz.open(out) as result:
            words = result[0].get_text().split()
            self.assertIn("ii", words)
            self.assertIn("1", words)
            self.assertEqual([page.get_label() for page in result], ["toc-i", "i", "ii", "1", "2"])

    def labelled_with(self, prefix):
        """A two-page PDF whose label prefix is written as this PDF string."""
        path = self._make_pdf("prefix.pdf", 2, toc=[[1, "Start", 2]])
        target = os.path.join(self.tmp, "prefixed.pdf")
        with fitz.open(path) as doc:
            doc.xref_set_key(doc.pdf_catalog(), "PageLabels", f"<</Nums[0<</P {prefix}/S/D>>]>>")
            doc.save(target)
        return target

    def test_label_prefixes_are_kept_and_shown_as_text(self):
        for prefix, label in ((r"(Part A\(ii\)-)", "Part A(ii)-2"), ("<FEFF7AE0>", "\u7ae02")):
            out = self.invoke(self.labelled_with(prefix))["result"]["outputs"]["document"]["path"]
            with fitz.open(out) as result:
                text = result[0].get_text()
                self.assertIn(label, text)
                self.assertNotIn("\\", text)
                self.assertIn("toc-", result.xref_object(result.pdf_catalog(), compressed=True)
                              + result[0].get_label())
                kept = result.xref_get_key(result.pdf_catalog(), "PageLabels")[1]
                self.assertIn(prefix.strip("<>()")[:4], kept)

    def test_page_labels_win_over_page_offset(self):
        source = self.labelled_with("(p-)")
        for offset in (True, False):
            out = self.invoke(source, {"page_offset": offset})["result"]["outputs"]["document"]["path"]
            with fitz.open(out) as result:
                self.assertIn("p-2", result[0].get_text().split())

    def _make_pdf(self, name, num_pages, toc=None):
        path = os.path.join(self.tmp, name)
        doc = fitz.open()
        for i in range(1, num_pages + 1):
            page = doc.new_page(width=595, height=842)
            page.insert_text((72, 90), f"Chapter {i} Heading", fontsize=18)
            page.insert_text((72, 130), f"Body text for page {i}.", fontsize=11)
        if toc:
            doc.set_toc(toc)
        doc.save(path)
        doc.close()
        return path


    def _bookmark_state(self, doc, added_pages=0):
        """Describe the outline by meaning, with internal pages moved by added_pages."""
        state = []
        for level, title, page, dest in doc.get_toc(simple=False):
            target = dest.get("to")
            state.append({
                "level": level,
                "title": title,
                "kind": dest["kind"],
                "page": page + added_pages if page > 0 else page,
                "to": (round(target.x, 2), round(target.y, 2)) if target is not None else None,
                "zoom": round(dest.get("zoom", 0), 3),
                "uri": dest.get("uri"),
                "bold": dest.get("bold", False),
                "italic": dest.get("italic", False),
                "color": tuple(round(c, 3) for c in dest["color"]) if dest.get("color") else None,
                "collapse": dest.get("collapse"),
            })
        return state

    def _make_detailed_bookmarks_pdf(self):
        def goto(x, y, zoom=0, **style):
            return {"kind": fitz.LINK_GOTO, "to": fitz.Point(x, y), "zoom": zoom, **style}

        path = self._make_pdf("detailed.pdf", 3)
        detailed = os.path.join(self.tmp, "detailed-bookmarks.pdf")
        with fitz.open(path) as doc:
            doc.set_toc([
                [1, "Part One", 1, goto(72, 60, bold=True, color=(0.25, 0.5, 0.75))],
                [2, "Upper detail", 2, goto(90, 150, 1.5)],
                [2, "Lower detail", 2, goto(110, 610, 2, italic=True)],
                [1, "Project site", -1, {"kind": fitz.LINK_URI, "uri": "https://example.org/guide"}],
                [1, "Part Two", 3, goto(72, 200, 0.75)],
                [2, "Closing", 3, goto(80, 400)],
            ], collapse=0)
            # set_toc cannot fold a single parent, so close Part Two directly.
            doc.xref_set_key(doc.get_outline_xrefs()[4], "Count", "-1")
            doc.save(detailed)
        return detailed

    def test_existing_bookmarks_keep_targets_actions_and_appearance(self):
        src = self._make_detailed_bookmarks_pdf()
        with fitz.open(src) as doc:
            before = self._bookmark_state(doc)
            expected = self._bookmark_state(doc, added_pages=1)
        # The source must really contain the details that could be lost.
        self.assertEqual([item["level"] for item in before], [1, 2, 2, 1, 1, 2])
        self.assertEqual([item["page"] for item in before], [1, 2, 2, -1, 3, 3])
        self.assertEqual([before[1]["to"], before[2]["to"]], [(90, 150), (110, 610)])
        self.assertEqual([before[1]["zoom"], before[2]["zoom"]], [1.5, 2])
        self.assertEqual((before[3]["kind"], before[3]["uri"]), (fitz.LINK_URI, "https://example.org/guide"))
        self.assertEqual((before[0]["bold"], before[0]["color"]), (True, (0.25, 0.5, 0.75)))
        self.assertTrue(before[2]["italic"])
        self.assertIs(before[0]["collapse"], False)
        self.assertIs(before[4]["collapse"], True)

        reply = self.invoke(src, {"title": "Contents"})
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["toc_pages"], 1)
        with fitz.open(out["path"]) as doc:
            after = self._bookmark_state(doc)
        self.assertEqual((after[0]["level"], after[0]["title"], after[0]["page"]), (1, "Contents", 1))
        self.assertEqual(after[1:], expected)

    def test_printed_rows_open_exact_positions_and_skip_external_bookmarks(self):
        src = self._make_detailed_bookmarks_pdf()
        with fitz.open(src) as doc:
            self.assertIn("Project site", [entry[1] for entry in doc.get_toc()])

        reply = self.invoke(src)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["source"], "bookmarks")
        self.assertEqual(out["props"]["entries"], 5)
        with fitz.open(out["path"]) as doc:
            text = doc[0].get_text()
            self.assertIn("Upper detail", text)
            self.assertIn("Lower detail", text)
            self.assertNotIn("Project site", text)
            links = doc[0].get_links()
            self.assertEqual([link["kind"] for link in links], [fitz.LINK_GOTO] * 5)
            self.assertEqual(
                [(link["page"], round(link["to"].x, 2), round(link["to"].y, 2)) for link in links],
                [(1, 72, 60), (2, 90, 150), (2, 110, 610), (3, 72, 200), (3, 80, 400)],
            )

    def test_only_external_bookmarks_fall_back_to_headings(self):
        uri = "https://example.org/guide"
        src = self._make_pdf("external.pdf", 2, toc=[
            [1, "Project site", -1, {"kind": fitz.LINK_URI, "uri": uri}],
        ])
        with fitz.open(src) as doc:
            (_, _, page, dest), = doc.get_toc(simple=False)
            self.assertEqual((page, dest["kind"], dest["uri"]), (-1, fitz.LINK_URI, uri))

        reply = self.invoke(src)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["source"], "headings")
        self.assertEqual(out["props"]["entries"], 2)
        with fitz.open(out["path"]) as doc:
            text = doc[0].get_text()
            self.assertIn("Chapter 1 Heading", text)
            self.assertIn("Chapter 2 Heading", text)
            self.assertNotIn("Project site", text)
            self.assertEqual([link["page"] for link in doc[0].get_links()], [1, 2])
            external = [entry for entry in doc.get_toc(simple=False) if entry[1] == "Project site"]
            self.assertEqual(len(external), 1)
            self.assertEqual((external[0][3]["kind"], external[0][3].get("uri")), (fitz.LINK_URI, uri))

    def test_rotated_cropped_target_keeps_its_displayed_position(self):
        src = os.path.join(self.tmp, "rotated.pdf")
        with fitz.open() as doc:
            doc.new_page(width=595, height=842)
            page = doc.new_page(width=400, height=600)
            page.set_cropbox(fitz.Rect(30, 70, 370, 490))
            page.set_rotation(90)
            doc.set_toc([[1, "Start", 1], [1, "Rotated detail", 2]])
            # Write PDF coordinates directly so the fixture does not depend on set_toc's conversion.
            doc.xref_set_key(
                doc.get_outline_xrefs()[1], "A",
                f"<</S/GoTo/D[{doc.page_xref(1)} 0 R/XYZ 120 460 1.25]>>",
            )
            doc.save(src)
        with fitz.open(src) as doc:
            self.assertEqual(doc[1].rotation, 90)
            self.assertEqual(doc[1].rect, fitz.Rect(0, 0, 420, 340))
            original = self._bookmark_state(doc)[1]
            expected = self._bookmark_state(doc, added_pages=1)[1]
        # (120, 460) is (90, 70) inside the crop, shown at (350, 90) after rotation.
        self.assertEqual((original["page"], original["to"], original["zoom"]), (2, (350, 90), 1.25))

        reply = self.invoke(src)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["toc_pages"], 1)
        with fitz.open(out["path"]) as doc:
            self.assertEqual(self._bookmark_state(doc)[-1], expected)
            link = doc[0].get_links()[1]
            self.assertEqual(link["page"], 2)
            self.assertAlmostEqual(link["to"].x, 350, places=2)
            self.assertAlmostEqual(link["to"].y, 90, places=2)


    def test_non_xyz_named_and_indirect_destinations_are_preserved(self):
        src = os.path.join(self.tmp, "destinations.pdf")
        with fitz.open() as doc:
            for i in range(3):
                doc.new_page().insert_text((72, 90), f"Page {i + 1}")
            doc.set_toc([[1, "Fit", 2], [1, "Named", 3], [1, "Indirect", 2]])
            fit, named, indirect = doc.get_outline_xrefs()
            doc.xref_set_key(fit, "A", "null")
            doc.xref_set_key(fit, "Dest", f"[{doc.page_xref(1)} 0 R /FitH 700]")
            doc.xref_set_key(doc.pdf_catalog(), "Names",
                             f"<</Dests<</Names[(my named)[{doc.page_xref(2)} 0 R /XYZ 55 700 1.5]]>>>>")
            doc.xref_set_key(named, "A", "null")
            doc.xref_set_key(named, "Dest", "(my named)")
            array = doc.get_new_xref()
            doc.update_object(array, f"[{doc.page_xref(1)} 0 R /XYZ null 500 1.2]")
            doc.xref_set_key(indirect, "A", "null")
            doc.xref_set_key(indirect, "Dest", f"{array} 0 R")
            doc.save(src)
        with fitz.open(src) as doc:
            self.assertEqual([item[2] for item in doc.get_toc()], [2, 3, 2])
            self.assertEqual(doc.resolve_names()["my named"]["page"], 2)

        reply = self.invoke(src)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        with fitz.open(out["path"]) as doc:
            self.assertEqual([item[2] for item in doc.get_toc()], [1, 3, 4, 3])
            self.assertEqual(doc.resolve_names()["my named"]["page"], 3)
            links = doc[0].annot_xrefs()
            self.assertEqual(len(doc[0].get_links()), 3)
            outlines = doc.get_outline_xrefs()[1:]
            for outline, (link, _, _) in zip(outlines, links, strict=True):
                expected = doc.xref_get_key(outline, "Dest")
                self.assertEqual(doc.xref_get_key(link, "A/D"), expected)
            self.assertIn("/FitH 700", doc.xref_get_key(outlines[0], "Dest")[1])
            self.assertEqual(doc.xref_get_key(outlines[1], "Dest"), ("string", "my named"))
            array_ref = doc.xref_get_key(outlines[2], "Dest")
            self.assertEqual(array_ref[0], "xref")
            array = doc.xref_object(int(array_ref[1].split()[0]), compressed=True)
            self.assertIn("/XYZ null 500 1.2", array)


    def test_escaped_pdf_name_destinations_are_preserved(self):
        src = os.path.join(self.tmp, "named.pdf")
        names = ("chapter#20one", "chapter#23two", "chapter#2Fthree")
        decoded = ("chapter one", "chapter#two", "chapter/three")
        with fitz.open() as doc:
            doc.new_page().insert_text((72, 90), "First")
            doc.new_page().insert_text((72, 90), "Second")
            doc.set_toc([[1, name, 2] for name in decoded])
            destinations = " ".join(f"/{name} [{doc.page_xref(1)} 0 R /XYZ 30 700 1.5]"
                                    for name in names)
            doc.xref_set_key(doc.pdf_catalog(), "Dests", f"<<{destinations}>>")
            for xref, name in zip(doc.get_outline_xrefs(), names, strict=True):
                doc.xref_set_key(xref, "A", "null")
                doc.xref_set_key(xref, "Dest", "/" + name)
            doc.save(src)
        with fitz.open(src) as doc:
            self.assertEqual([item[2] for item in doc.get_toc()], [2, 2, 2])

        reply = self.invoke(src)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        with fitz.open(out["path"]) as doc:
            self.assertEqual([item[2] for item in doc.get_toc()], [1, 3, 3, 3])
            links = doc[0].get_links()
            self.assertEqual([link["nameddest"] for link in links], list(decoded))
            self.assertEqual([link["page"] for link in links], [2, 2, 2])
            for outline, (link, _, _), name in zip(doc.get_outline_xrefs()[1:], doc[0].annot_xrefs(),
                                                   decoded, strict=True):
                self.assertEqual(doc.xref_get_key(outline, "Dest"), ("name", "/" + name))
                self.assertEqual(doc.xref_get_key(link, "A/D"), ("name", "/" + name))


    def test_malformed_outline_never_writes_bookmark_pointers_to_pages(self):
        src = os.path.join(self.tmp, "bad-outline.pdf")
        with fitz.open() as doc:
            doc.new_page().insert_text((72, 90), "First")
            doc.set_toc([[1, "Heading", 1]])
            root = int(doc.xref_get_key(doc.pdf_catalog(), "Outlines")[1].split()[0])
            doc.xref_set_key(root, "First", f"{doc.page_xref(0)} 0 R")
            doc.save(src)
        with fitz.open(src) as doc:
            root = int(doc.xref_get_key(doc.pdf_catalog(), "Outlines")[1].split()[0])
            self.assertEqual(doc.xref_get_key(root, "First")[1], f"{doc.page_xref(0)} 0 R")
        reply = self.invoke(src)
        self.assertIn("error", reply)
        self.assertIn("damaged PDF outline", json.dumps(reply["error"]))

    def test_a_locked_pdf_says_to_decrypt_it(self):
        path = self._make_pdf("open.pdf", 1)
        locked = os.path.join(self.tmp, "locked.pdf")
        with fitz.open(path) as doc:
            doc.save(locked, encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="x", owner_pw="y")
        self.assertIn("document.pdf.decrypt", json.dumps(self.invoke(locked)["error"]))

    def invoke(self, pdf_path, settings=None):
        out_dir = tempfile.mkdtemp(dir=self.tmp)
        req = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "invoke",
            "params": {
                "capability": "document.pdf.table-of-contents@1",
                "settings": settings or {},
                "inputs": {"document": {"path": pdf_path, "format": "pdf"}},
                "output_dir": out_dir,
            },
        }
        proc = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", ADAPTER],
            input=json.dumps(req) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        return json.loads(proc.stdout.splitlines()[0])

    def test_short_landscape_source_has_visible_contents_and_working_links(self):
        path = os.path.join(self.tmp, "slides.pdf")
        with fitz.open() as doc:
            for _ in range(3):
                doc.new_page(width=300, height=120)
            doc.set_toc([[1, "Section %d" % n, n] for n in range(1, 4)])
            doc.save(path)
        out = self.invoke(path, {"font_size": 18})["result"]["outputs"]["document"]
        with fitz.open(out["path"]) as doc:
            self.assertIn("Section 1", doc[0].get_text())
            self.assertEqual([link["page"] for link in doc[0].get_links()], [1, 2, 3])
            self.assertEqual(doc[1].rect, fitz.Rect(0, 0, 300, 120))

    def test_bookmarked_pdf_gets_clickable_toc_and_shifted_bookmarks(self):
        toc = [[1, "Introduction", 1], [2, "Background", 2], [3, "Deep Note", 2], [1, "Results", 3]]
        src = self._make_pdf("book.pdf", 3, toc=toc)
        reply = self.invoke(src, {"title": "Contents", "max_depth": 2})
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["pages"], 4)
        self.assertEqual(out["props"]["toc_pages"], 1)
        self.assertEqual(out["props"]["entries"], 3)
        self.assertEqual(out["props"]["source"], "bookmarks")

        doc = fitz.open(out["path"])
        try:
            text = doc[0].get_text()
            self.assertIn("Contents", text)
            self.assertIn("Introduction", text)
            self.assertIn("Background", text)
            self.assertIn("Results", text)
            self.assertNotIn("Deep Note", text)
            links = doc[0].get_links()
            self.assertEqual(len(links), 3)
            # Original page 1 is now zero-based page 1 (2nd page), page 3 is zero-based page 3
            self.assertEqual([lnk["page"] for lnk in links], [1, 2, 3])
            outline = doc.get_toc()
            self.assertEqual(outline[0][1], "Contents")
            self.assertEqual(outline[1][2], 2)
        finally:
            doc.close()

    def test_unbookmarked_pdf_falls_back_to_headings(self):
        src = self._make_pdf("plain.pdf", 2, toc=None)
        reply = self.invoke(src)
        self.assertIn("result", reply, reply)
        out = reply["result"]["outputs"]["document"]
        self.assertEqual(out["props"]["source"], "headings")
        self.assertEqual(out["props"]["entries"], 2)
        self.assertEqual(out["props"]["pages"], 3)

    def test_many_entries_paginate_across_multiple_toc_pages(self):
        toc = [[1, f"Section {i}", (i % 5) + 1] for i in range(1, 65)]
        src = self._make_pdf("long.pdf", 5, toc=toc)
        reply = self.invoke(src, {"font_size": 12.0})
        self.assertIn("result", reply, reply)
        props = reply["result"]["outputs"]["document"]["props"]
        self.assertGreaterEqual(props["toc_pages"], 2)
        self.assertEqual(props["pages"], 5 + props["toc_pages"])

    def test_page_offset_false_keeps_original_numbers(self):
        src = self._make_pdf("offset.pdf", 2, toc=[[1, "Alpha", 1]])
        reply = self.invoke(src, {"page_offset": False, "dot_leaders": False})
        self.assertIn("result", reply, reply)
        doc = fitz.open(reply["result"]["outputs"]["document"]["path"])
        try:
            text = doc[0].get_text()
            self.assertIn("Alpha", text)
            self.assertIn("1", text)
        finally:
            doc.close()

    def test_invalid_max_depth_returns_error(self):
        src = self._make_pdf("bad.pdf", 1, toc=[[1, "One", 1]])
        reply = self.invoke(src, {"max_depth": 9})
        self.assertIn("error", reply)
