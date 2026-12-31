"""document.extract.fonts: every font a PDF uses, and whether the file carries it."""
import json
import os
import re

import pikepdf

SUBSET = re.compile(r"^[A-Z]{6}\+")         # the tag of a font that holds only the letters in use
FILE_KEYS = ("/FontFile", "/FontFile2", "/FontFile3")


def _resources(obj, seen):
    """Every font in these resources and in the forms, patterns and drawn letters inside them."""
    resources = obj.get("/Resources")
    if not isinstance(resources, pikepdf.Dictionary):
        return
    for _, font in resources.get("/Font", {}).items():
        if isinstance(font, pikepdf.Dictionary):
            yield font
            if str(font.get("/Subtype")) == "/Type3":
                yield from _inside(font, seen)
    for kind in ("/XObject", "/Pattern"):
        for _, item in resources.get(kind, {}).items():
            if isinstance(item, pikepdf.Stream):
                yield from _inside(item, seen)


def _inside(obj, seen):
    if obj.is_indirect:
        if obj.objgen in seen:
            return
        seen.add(obj.objgen)
    yield from _resources(obj, seen)


def _page_fonts(page):
    seen = set()
    node = page.obj
    while "/Resources" not in node and "/Parent" in node:       # pages can share the resources of their parent
        node = node["/Parent"]
    yield from _resources(node, seen)
    for annot in page.obj.get("/Annots", []):                   # form fields and comments bring their own fonts
        looks = annot.get("/AP", {}).get("/N")
        if isinstance(looks, pikepdf.Stream):
            yield from _inside(looks, seen)
        elif isinstance(looks, pikepdf.Dictionary):
            for _, look in looks.items():
                if isinstance(look, pikepdf.Stream):
                    yield from _inside(look, seen)


def _describe(font):
    kind = str(font.get("/Subtype", "/Unknown")).lstrip("/")
    name = str(font.get("/BaseFont", font.get("/Name", "/unnamed"))).lstrip("/")
    holder = font
    if kind == "Type0" and len(font.get("/DescendantFonts", [])):
        holder = font.DescendantFonts[0]
        kind = f"Type0 ({str(holder.get('/Subtype', '')).lstrip('/')})"
    descriptor = holder.get("/FontDescriptor", {})
    embedded = kind == "Type3" or any(key in descriptor for key in FILE_KEYS)   # Type3 letters are drawn in the PDF
    return SUBSET.sub("", name), kind, embedded, bool(SUBSET.match(name))


def write(pdf, out_dir):
    found = {}
    for number, page in enumerate(pdf.pages, 1):
        for font in _page_fonts(page):
            pages = found.setdefault(_describe(font), [])
            if number not in pages:
                pages.append(number)
    fonts = [{"name": name, "type": kind, "embedded": embedded, "subset": subset, "pages": pages}
             for (name, kind, embedded, subset), pages in sorted(found.items())]
    missing = sorted({font["name"] for font in fonts if not font["embedded"]})
    report = {"font_count": len(fonts), "not_embedded": missing, "fonts": fonts}
    out = os.path.join(out_dir, "fonts.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return {"fonts": {"path": out, "format": "json", "props": {
        "font_count": len(fonts), "not_embedded": len(missing), "bytes": os.path.getsize(out)}}}
