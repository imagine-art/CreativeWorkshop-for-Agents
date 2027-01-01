"""pdfcpu provider: speaks provider-protocol@1 via the single prebuilt pdfcpu binary."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

import pikepdf

PROVIDER = "pdfcpu"


def _bin():
    name = "pdfcpu.exe" if os.name == "nt" else "pdfcpu"
    bin_dir = os.environ.get("CW_BIN_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "bin")
    exe = os.path.join(bin_dir, name)
    if not os.path.isfile(exe):
        exe = shutil.which(name) or exe
    return exe


def _isolated_env(out_dir):
    return {**os.environ, "HOME": out_dir, "XDG_CONFIG_HOME": out_dir,
            "USERPROFILE": out_dir, "APPDATA": out_dir, "LOCALAPPDATA": out_dir}


def _run(args, out_dir):
    proc = subprocess.run([_bin(), "-c", "disable"] + args, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", env=_isolated_env(out_dir))
    if proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"pdfcpu failed: {msg[-400:]}")
    return proc.stdout


def _version():
    proc = subprocess.run([_bin(), "version"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    m = re.search(r"v?(\d+\.\d+\.\d+)", proc.stdout or proc.stderr or "")
    return m.group(1) if m else "0.16.4"


def _page_count(path, out_dir):
    try:
        out = _run(["info", path], out_dir)
        m = re.search(r"Page count:\s*(\d+)", out)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def _dates(source):
    with pikepdf.open(source) as pdf:
        return {key: bytes(pdf.docinfo[key]) for key in ("/CreationDate", "/ModDate")
                if isinstance(pdf.docinfo.get(key), pikepdf.String)}


def _finish_pdf(path, dates, titles=None):
    """Replace pdfcpu's clock-based dates and file ID on edited, unencrypted PDFs."""
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        if titles is not None:
            _relabel_merged_bookmarks(pdf, titles)
        for key in ("/CreationDate", "/ModDate"):
            if key in dates:
                pdf.docinfo[key] = pikepdf.String(dates[key])
            elif key in pdf.docinfo:
                del pdf.docinfo[key]
        if "/ID" in pdf.trailer:
            del pdf.trailer["/ID"]
        # Traverse the page tree instead of retaining pdfcpu's variable object stream order.
        pdf.save(deterministic_id=True, object_stream_mode=pikepdf.ObjectStreamMode.disable)


def _doc_out(path, out_dir, extra=None, *, source=None, titles=None):
    if source is not None:
        _finish_pdf(path, _dates(source), titles)
    props = {"format": "pdf", "bytes": os.path.getsize(path)}
    pages = _page_count(path, out_dir)
    if pages is not None:
        props["pages"] = pages
    if extra:
        props.update(extra)
    return {"document": {"path": path, "format": "pdf", "props": props}}


def _require_font_chars(text):
    # The built-in font only has Windows-1252; pdfcpu drops anything else and still exits 0.
    missing = "".join(dict.fromkeys(c for c in text if c.encode("cp1252", "ignore") == b""))
    if missing:
        raise ValueError(f"the PDF font cannot draw these characters: {missing!r}. "
                         "Use Latin letters, digits and common punctuation")


def _require_plain_pdf(path):
    """Inspect the active trailer, including direct dictionaries that pdfcpu overlooks."""
    try:
        with pikepdf.open(path) as pdf:
            if not pdf.is_encrypted:
                return
    except pikepdf.PasswordError:
        pass
    raise ValueError("this PDF is password-protected. Run document.pdf.decrypt on it first")


def _pages(value):
    """People write "2, 4" and "1 - 3"; pdfcpu only reads selections without spaces."""
    return re.sub(r"\s*([,-])\s*", r"\1", str(value or "").strip())


def _keep_percents(text):
    """pdfcpu drops the last % of a row, unless it starts %p (page number) or %P (page count)."""
    return re.sub(r"%+(?![%pP])", r"\g<0>%", text)


def _run_on_pages(args, pages, out_dir):
    """Run a command on the chosen pages, and explain a selection that pdfcpu cannot read."""
    try:
        return _run(args, out_dir)
    except RuntimeError as exc:
        if re.search(r"page selection|selectedPages problem", str(exc)):
            raise ValueError(f"cannot read the page selection {pages!r}. Write pages and ranges with commas, "
                             "such as 1,3-5. 4- means page 4 to the end, l means the last page, "
                             "and odd or even work too") from exc
        raise


def _chosen_pages(value):
    pages = _pages(value)
    if not pages:
        raise ValueError("no page is chosen. Write pages and ranges with commas, such as 1,3-5")
    return pages


def _page_sizes(inp, out_dir):
    """The different page sizes in a PDF, as (width, height) in points."""
    info = _run(["info", "-j", "--", inp], out_dir)
    sizes = json.loads(info[info.index("{"):])["infos"][0]["pageSizes"]
    return list(dict.fromkeys((size["width"], size["height"]) for size in sizes))


def _stamp_boxes(text, desc, sizes, out_dir):
    """Try a stamp on empty pages of these sizes. Returns the width and height of its box on each."""
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        empty, stamped = os.path.join(tmp, "empty.pdf"), os.path.join(tmp, "stamped.pdf")
        with pikepdf.new() as pdf:
            for size in sizes:
                pdf.add_blank_page(page_size=size)
            pdf.save(empty)
        _run(["stamp", "add", "--mode", "text", "--", _keep_percents(text), desc, empty, stamped], out_dir)
        boxes = []
        with pikepdf.open(stamped) as pdf:
            for page in pdf.pages:
                x0, y0, x1, y1 = (float(n) for n in next(iter(page.obj.Resources.XObject.values())).BBox)
                boxes.append((x1 - x0, y1 - y0))
        return boxes


def _places(pdf):
    """Every place in this PDF that has a name. The old kind of list names them with a name (kept here as text), and
    the new kind with a string (kept here as bytes)."""
    old = pdf.Root.get("/Dests")
    places = {str(name): place for name, place in old.items()} if isinstance(old, pikepdf.Dictionary) else {}
    waiting, seen = [pdf.Root.get("/Names", pikepdf.Dictionary()).get("/Dests")], set()
    while waiting:
        node = waiting.pop()
        if not isinstance(node, pikepdf.Dictionary) or node.objgen in seen:
            continue
        if node.is_indirect:
            seen.add(node.objgen)
        waiting.extend(node.get("/Kids", []))
        names = list(node.get("/Names", []))
        places.update((bytes(name), place) for name, place in zip(names[::2], names[1::2])
                      if isinstance(name, pikepdf.String))
    return places


def _page_of(place):
    if isinstance(place, pikepdf.Dictionary):
        place = place.get("/D")
    if isinstance(place, pikepdf.Array) and len(place) and isinstance(place[0], pikepdf.Dictionary):
        return place[0].objgen
    return None


def _landing(places, holder):
    """The page a bookmark or a link leads to, if it leads to one in this PDF."""
    dest, action = holder.get("/Dest"), holder.get("/A")
    if dest is None and isinstance(action, pikepdf.Dictionary) and action.get("/S") == "/GoTo":
        dest = action.get("/D")
    if isinstance(dest, pikepdf.Name):
        dest = places.get(str(dest))
    elif isinstance(dest, pikepdf.String):
        dest = places.get(bytes(dest))
    return _page_of(dest)


def _forget_places(pdf, places, gone):
    """Take the names of places on removed pages off the lists, so no name is left that leads nowhere."""
    leaving = {name for name, place in places.items() if _page_of(place) in gone}
    for name in leaving:
        if isinstance(name, str):
            del pdf.Root.Dests[name]
    if any(isinstance(name, bytes) for name in leaving):
        left = sorted((name for name in places if isinstance(name, bytes) and name not in leaving))
        if left:
            pdf.Root.Names.Dests = pdf.make_indirect(pikepdf.Dictionary(Names=pikepdf.Array(
                [entry for name in left for entry in (pikepdf.String(name), places[name])])))
        else:
            del pdf.Root.Names["/Dests"]
            if not len(pdf.Root.Names):
                del pdf.Root["/Names"]


def _page_labels(pdf):
    """How a reader numbers each page (i, ii, 1, 2, A-1): the rule it falls under and its number there. Nothing
    when the PDF has no numbering of its own, or one that cannot be read."""
    try:
        rules = {int(start): rule for start, rule in pikepdf.NumberTree(pdf.Root.PageLabels).items()
                 if isinstance(rule, pikepdf.Dictionary)}
        if not rules:
            return None
        labels = []
        style, number = ("/D", b""), 1
        for index in range(len(pdf.pages)):
            if index in rules:
                rule = rules[index]
                kind, prefix = rule.get("/S"), rule.get("/P", pikepdf.String(""))
                number = rule.get("/St", 1)
                if kind is not None and not isinstance(kind, pikepdf.Name):
                    return None
                if not isinstance(prefix, pikepdf.String) or not isinstance(number, int) or number < 1:
                    return None
                # An indirect prefix belongs to the source PDF. Keep its bytes for the new document.
                style = (str(kind) if kind is not None else "", bytes(prefix))
            labels.append((style, number))
            number += 1
        return labels
    except (AttributeError, KeyError, TypeError, ValueError):
        return None


def _number_pages(pdf, labels):
    """Number the pages that are left as they were numbered before, so page 7 is still called 7."""
    tree, before = pikepdf.NumberTree.new(pdf), None
    for index, (style, number) in enumerate(labels):
        if before != (style, number - 1):
            kind, prefix = style
            rule = pikepdf.Dictionary(St=number)
            if kind:
                rule.S = pikepdf.Name(kind)
            if prefix:
                rule.P = pikepdf.String(prefix)
            tree[index] = rule
        before = (style, number)
    pdf.Root.PageLabels = tree.obj


def _kept_bookmarks(places, items, gone):
    kept = []
    for item in items:
        opened = bool(item.children)
        item.children[:] = _kept_bookmarks(places, item.children, gone)
        if _landing(places, item.obj) in gone:      # the bookmark of a removed page goes, and the ones below it move up
            kept.extend(item.children)
        elif item.children or not opened or "/Dest" in item.obj or "/A" in item.obj:
            kept.append(item)                       # a heading that only held removed pages goes as well
    return kept


def _kept_fields(fields, lost, depth=0):
    """The form fields that are still shown on a page. A field that only a removed page showed goes with its value."""
    kept = []
    for field in fields:
        if not isinstance(field, pikepdf.Dictionary):
            continue
        boxes = field.get("/Kids")
        if isinstance(boxes, pikepdf.Array) and depth < 32:
            field.Kids = pikepdf.Array(_kept_fields(boxes, lost, depth + 1))
        if field.objgen in lost or (isinstance(boxes, pikepdf.Array) and not len(field.Kids)):
            lost.add(field.objgen)
        else:
            kept.append(field)
    return kept


def _forget_tags(element, lost, depth=0):
    """Empty a part of the reading order that is leaving, so its alternative text does not stay behind in the file."""
    below = element.get("/K")
    for part in (below if isinstance(below, pikepdf.Array) else [below]):
        if isinstance(part, pikepdf.Dictionary) and part.get("/Type") not in ("/MCR", "/OBJR") and depth < 400:
            _forget_tags(part, lost, depth + 1)
    for key in [key for key in element.keys() if key not in ("/Type", "/S")]:
        del element[key]
    lost.add(element.objgen)


def _kept_tags(element, gone, lost, seen, page=None, depth=0):
    """Take what the removed pages showed out of one part of the reading order (the tags that a screen reader
    follows). True when something of the part is left, False when nothing is, and None when the part never said
    which page it belongs to: a picture's description often does not, and then it goes where its neighbours go."""
    own = element.get("/Pg")
    page = own.objgen if isinstance(own, pikepdf.Dictionary) else page
    below = element.get("/K")
    parts = list(below) if isinstance(below, pikepdf.Array) else [] if below is None else [below]
    found = []
    for part in parts:
        if not isinstance(part, pikepdf.Dictionary):        # a number: a piece of the page this part is on
            found.append(page not in gone)
        elif part.get("/Type") in ("/MCR", "/OBJR"):        # a piece of a named page, or a link or field on it
            where, thing = part.get("/Pg"), part.get("/Obj")
            where = where.objgen if isinstance(where, pikepdf.Dictionary) else page
            found.append(where not in gone and not (isinstance(thing, pikepdf.Dictionary) and thing.objgen in lost))
        elif part.objgen in seen or depth > 400:
            found.append(True)
        else:
            if part.is_indirect:
                seen.add(part.objgen)
            found.append(_kept_tags(part, gone, lost, seen, page, depth + 1))
    if isinstance(own, pikepdf.Dictionary):
        if own.objgen in gone:
            del element["/Pg"]
            found.append(False)
        else:
            found.append(True)
    if True not in found:
        return False if False in found else None
    kept = [part for part, stays in zip(parts, found) if stays or (stays is None and depth)]
    for part, stays in zip(parts, found):
        if not stays and part not in kept and isinstance(part, pikepdf.Dictionary) \
                and part.get("/Type") not in ("/MCR", "/OBJR"):
            _forget_tags(part, lost)
    if len(kept) != len(parts):
        element.K = pikepdf.Array(kept)
    return True


def _keep_tags(pdf, gone, lost, numbers):
    tags = pdf.Root.get("/StructTreeRoot")
    if not isinstance(tags, pikepdf.Dictionary):
        return
    if _kept_tags(tags, gone, lost, set()) is False:        # every page with tags has left
        tags.K = pikepdf.Array()
    for key, kind in (("/ParentTree", pikepdf.NumberTree), ("/IDTree", pikepdf.NameTree)):
        if isinstance(tags.get(key), pikepdf.Dictionary):
            tree = kind(tags[key])
            for name, found in list(tree.items()):
                if name in numbers or (isinstance(found, pikepdf.Dictionary) and found.objgen in lost):
                    del tree[name]


def _keep_pages(inp, out, numbers):
    """Write the PDF with only these pages, counted from 1. pdfcpu builds a new document around the pages, without
    the bookmarks, attached files, title, page numbering, reading order and form, and with every link inside it
    leading nowhere. Here the document stays and the other pages leave it, together with what led to them."""
    with pikepdf.open(inp) as pdf:
        labels = _page_labels(pdf)
        places = _places(pdf)
        kept = set(numbers)
        removed = [index for index in range(len(pdf.pages)) if index + 1 not in kept]
        pages = [pdf.pages[index] for index in removed]
        for index in reversed(removed):
            del pdf.pages[index]
        left = {page.objgen for page in pdf.pages}
        pages = [page for page in pages if page.objgen not in left]     # a page can be in a PDF twice
        gone = {page.objgen for page in pages}
        notes = [note for page in pages for note in page.obj.get("/Annots", []) if isinstance(note, pikepdf.Dictionary)]
        lost = {note.objgen for note in notes if note.is_indirect}
        tagged = {holder[key] for holders, key in ((notes, "/StructParent"), ([page.obj for page in pages], "/StructParents"))
                  for holder in holders if isinstance(holder.get(key), int)}       # their numbers in the list of tags
        for page in pages:      # whatever else still points at the page must not keep what was on it in the file
            for key in list(page.obj.keys()):
                del page.obj[key]
        if "/Outlines" in pdf.Root:
            try:
                with pdf.open_outline() as outline:
                    outline.root[:] = _kept_bookmarks(places, outline.root, gone)
            except (pikepdf.OutlineStructureError, TypeError, ValueError):
                pass        # bookmarks that cannot be followed stay as they are
        for page in pdf.pages:
            notes = list(page.obj.get("/Annots", []))
            dropped = [note for note in notes if isinstance(note, pikepdf.Dictionary) and _landing(places, note) in gone]
            if dropped:
                lost.update(note.objgen for note in dropped if note.is_indirect)
                tagged.update(note.StructParent for note in dropped if isinstance(note.get("/StructParent"), int))
                if len(dropped) < len(notes):
                    page.obj.Annots = pikepdf.Array([note for note in notes if not (
                        isinstance(note, pikepdf.Dictionary) and _landing(places, note) in gone)])
                else:
                    del page.obj["/Annots"]
        opening = pdf.Root.get("/OpenAction")
        if opening is not None and _landing(places, pikepdf.Dictionary(
                {"/Dest" if isinstance(opening, pikepdf.Array) else "/A": opening})) in gone:
            del pdf.Root.OpenAction
        _forget_places(pdf, places, gone)
        _keep_tags(pdf, gone, lost, tagged)
        form = pdf.Root.get("/AcroForm")
        if isinstance(form, pikepdf.Dictionary) and isinstance(form.get("/Fields"), pikepdf.Array):
            form.Fields = pikepdf.Array(_kept_fields(form.Fields, lost))
            if isinstance(form.get("/CO"), pikepdf.Array):
                form.CO = pikepdf.Array([field for field in form.CO
                                         if isinstance(field, pikepdf.Dictionary) and field.objgen not in lost])
        if labels:
            _number_pages(pdf, [labels[number - 1] for number in sorted(kept)])
        elif "/PageLabels" in pdf.Root:
            del pdf.Root["/PageLabels"]
        pdf.save(out)


def _pages_left(command, inp, pages, out_dir):
    """The numbers of the pages a pdfcpu command leaves, and how many there were. The command is tried on empty pages
    whose sizes tell them apart, so a selection means what it always meant."""
    with pikepdf.open(inp) as pdf:
        count = len(pdf.pages)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        empty, left = os.path.join(tmp, "empty.pdf"), os.path.join(tmp, "left.pdf")
        with pikepdf.new() as pdf:
            for index in range(count):
                pdf.add_blank_page(page_size=(100 + index % 1000, 100 + index // 1000))
            pdf.save(empty)
        _run_on_pages(command + ["--pages", pages, "--", empty, left], pages, out_dir)
        if not os.path.getsize(left):   # pdfcpu exits 0 when no page matches
            return [], count
        with pikepdf.open(left) as pdf:
            sizes = [[round(float(side)) - 100 for side in page.mediabox[2:]] for page in pdf.pages]
        return [1 + wide + 1000 * high for wide, high in sizes], count


def delete_pages(inp, s, out_dir):
    pages = _chosen_pages(s.get("pages", "2"))
    out = os.path.join(out_dir, "document.pdf")
    try:
        left, count = _pages_left(["pages", "remove"], inp, pages, out_dir)
    except RuntimeError as exc:
        if "no pages remaining" in str(exc):
            raise ValueError(f"page selection {pages!r} is the whole PDF, and a PDF needs at least one page. "
                             "Leave out a page that you want to keep") from exc
        raise
    if len(left) == count:
        raise ValueError(f"page selection {pages!r} matches no page in this PDF")
    _keep_pages(inp, out, left)
    return _doc_out(out, out_dir, source=inp)


def extract_pages(inp, s, out_dir):
    pages = _chosen_pages(s.get("pages", "1"))
    out = os.path.join(out_dir, "document.pdf")
    left, _ = _pages_left(["trim"], inp, pages, out_dir)
    if not left:
        raise ValueError(f"page selection {pages!r} matches no page in this PDF")
    _keep_pages(inp, out, left)
    return _doc_out(out, out_dir, source=inp)


def _require_match(inp, pages, out_dir):
    """Some commands exit 0 when no page matches; trim writes an empty file for the same selection."""
    probe = os.path.join(out_dir, "selection.pdf")
    _run_on_pages(["trim", "--pages", pages, "--", inp, probe], pages, out_dir)
    matched = os.path.getsize(probe)
    os.remove(probe)
    if not matched:
        raise ValueError(f"page selection {pages!r} matches no page in this PDF")


def rotate(inp, s, out_dir):
    deg = str(int(s.get("degrees", 90)))
    pages = _pages(s.get("pages"))
    out = os.path.join(out_dir, "document.pdf")
    args = ["rotate"]
    if pages:
        _require_match(inp, pages, out_dir)
        args += ["--pages", pages]
    args += ["--", inp, deg, out]
    _run(args, out_dir)
    return _doc_out(out, out_dir, source=inp)


def encrypt(inp, s, out_dir):
    upw = str(s.get("user_password", "secret"))
    opw = str(s.get("owner_password", "owner-secret"))
    out = os.path.join(out_dir, "document.pdf")
    _run(["encrypt", "--mode", "aes", "--key", "256", "--upw", upw, "--opw", opw, "--", inp, out], out_dir)
    return _doc_out(out, out_dir, {"encrypted": True})


class LabelSectionError(ValueError):
    """Invalid label settings in an otherwise readable PDF."""


LABEL_STYLES = {"decimal": "/D", "roman": "/r", "upper-roman": "/R",
                "letters": "/a", "upper-letters": "/A"}


def _label_rules(sections, count):
    """Convert physical page numbers to zero-based section starts, one entry per run."""
    if isinstance(sections, str):
        try:
            sections = json.loads(sections)
        except ValueError as exc:
            raise LabelSectionError('use a JSON list of sections, for example [{"page": 1}]') from exc
    if not isinstance(sections, list) or not sections:
        raise LabelSectionError("supply a nonempty list of sections beginning on page 1")
    rules = []
    for index, section in enumerate(sections, 1):
        if not isinstance(section, dict) or section.keys() - {"page", "style", "prefix", "start"}:
            raise LabelSectionError(f"section {index} accepts only page, style, prefix and start")
        page = section.get("page")
        if type(page) is not int or not 1 <= page <= count:
            raise LabelSectionError(f"section {index} needs a whole page number from 1 to {count}")
        if not rules and page != 1:
            raise LabelSectionError("the first section must begin on page 1")
        if rules and page - 1 <= rules[-1][0]:
            raise LabelSectionError(f"section {index} must begin after the previous section")
        style = section.get("style", "decimal")
        if not isinstance(style, str) or style not in LABEL_STYLES:
            raise LabelSectionError(f"section {index} style must be one of " + ", ".join(LABEL_STYLES))
        start = section.get("start", 1)
        if type(start) is not int or not 1 <= start <= 9999:
            raise LabelSectionError(f"section {index} needs a whole starting number from 1 to 9999")
        prefix = section.get("prefix", "")
        if not isinstance(prefix, str) or any(ord(c) < 32 for c in prefix):
            raise LabelSectionError(f"section {index} prefix must be a single line of text")
        rule = pikepdf.Dictionary(S=pikepdf.Name(LABEL_STYLES[style]), St=start)
        if prefix:
            rule.P = pikepdf.String(prefix)
        rules.append((page - 1, rule))
    return rules


def _has_signature(pdf):
    # A signature value may be a direct dictionary inside a field. Empty signature
    # fields can still be filled later and should not block labeling.
    if "/Perms" in pdf.Root:
        return True
    for obj in pdf.objects:
        if not isinstance(obj, pikepdf.Dictionary):
            continue
        if "/ByteRange" in obj and "/Contents" in obj:
            return True
        if obj.get("/FT") == "/Sig" and obj.get("/V") is not None:
            return True
    return False


def page_labels(inp, s, out_dir):
    out = os.path.join(out_dir, "document.pdf")
    with pikepdf.open(inp) as pdf:
        count = len(pdf.pages)
        if not count:
            raise ValueError("this PDF has no pages to label")
        if _has_signature(pdf):
            raise ValueError("changing labels would invalidate a digital signature. Use an unsigned PDF")
        rules = _label_rules(s.get("sections", [{"page": 1}]), count)
        tree = pikepdf.NumberTree.new(pdf)
        for i, (first, rule) in enumerate(rules):
            end = rules[i + 1][0] if i + 1 < len(rules) else count
            if rule.S in ("/r", "/R") and rule.St + end - first - 1 > 5000:
                raise LabelSectionError(f"section {i + 1} exceeds the Roman numeral limit of 5000")
            tree[first] = rule
        pdf.Root.PageLabels = tree.obj
        # Leave encoded image and content streams alone, including their filter chains.
        pdf.save(out, min_version="1.3", deterministic_id=True, compress_streams=False,
                 stream_decode_level=pikepdf.StreamDecodeLevel.none)
    return _doc_out(out, out_dir, {"pages": count, "sections": len(rules)})


def page_numbers(inp, s, out_dir):
    fmt = str(s.get("format", "Page %p of %P"))
    pos = str(s.get("position", "bc"))
    out = os.path.join(out_dir, "document.pdf")
    _require_font_chars(fmt)
    with pikepdf.open(inp) as pdf:
        total = len(pdf.pages)
    sizes = _page_sizes(inp, out_dir)
    # 10 points suit a page as wide as A4. Large pages, such as slides, are looked at from further away.
    # A single size must fit even the smallest page in a mixed document.
    narrow = min(min(size) for size in sizes)
    points = max(6, round(10 * narrow / 595))
    desc = "pos:{}, rot:0, scale:1 abs, points:{}, margins:12"
    longest = re.sub("%[pP]", str(total), fmt)
    boxes = _stamp_boxes(longest, desc.format(pos, points), sizes, out_dir)
    share = max((length - 24) / max(limit - 24, 1) for box, size in zip(boxes, sizes)
                for length, limit in zip(box, size))      # 24 for the margins
    if share > 1:       # a long text gets smaller, so that it stays on the page
        points = max(1, math.floor(points / share))
    desc = desc.format(pos, points)
    _run(["stamp", "add", "--mode", "text", "--", _keep_percents(fmt), desc, inp, out], out_dir)
    return _doc_out(out, out_dir, source=inp)


def watermark(inp, s, out_dir):
    text = str(s.get("text", "DRAFT"))
    if re.search("%[pP]", text):
        raise ValueError(f"{text!r} would print page numbers after the % sign. Put a space between % and the letter p")
    opacity = float(s.get("opacity", 0.3))
    cmd = "stamp" if s.get("on_top", True) else "watermark"
    out = os.path.join(out_dir, "document.pdf")
    _require_font_chars(text)
    # scale is a share of the page width: shrink it on wide pages so the slanted text stays on the page
    sizes = _page_sizes(inp, out_dir)
    scale = min([0.7] + [height / width for width, height in sizes])
    desc = "op:{:.2f}, scale:{:.3g} rel, rot:35"
    # A short text or one with several rows is as wide as others, but much higher.
    cos, sin = math.cos(math.radians(35)), math.sin(math.radians(35))
    boxes = _stamp_boxes(text, desc.format(opacity, scale), sizes, out_dir)
    over = max(max((w * cos + h * sin) / width, (w * sin + h * cos) / height) for (w, h), (width, height) in zip(boxes, sizes))
    if over > 1:
        scale *= 0.98 / over
    desc = desc.format(opacity, scale)
    _run([cmd, "add", "--mode", "text", "--", _keep_percents(text), desc, inp, out], out_dir)
    return _doc_out(out, out_dir, source=inp)


def read_form(inp, s, out_dir):
    json_path = os.path.join(out_dir, "fields.json")
    try:
        _run(["form", "export", "--", inp, json_path], out_dir)
    except RuntimeError as exc:
        if not str(exc).endswith("AcroForm Fields: no form available"):
            raise
        data = {"forms": [], "field_count": 0}
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    else:
        with open(json_path, encoding="utf-8") as f:
            data = json.load(f)
    count = sum(len(fields) for form in data["forms"] for fields in form.values() if isinstance(fields, list))
    return {"fields": {"path": json_path, "format": "json", "props": {"field_count": count}}}


def _by_number(name):
    """Order page 2 before page 10."""
    return [int(part) if part.isdecimal() else part for part in re.split(r"([0-9]+)", name)]


def _pack_zip(stage_dir, zip_path, inp, manifest=None):
    # Only replace the store's filename prefix. ZIP entries and the manifest use the same name.
    stem = os.path.splitext(os.path.basename(inp))[0]
    stored = re.fullmatch(r"[0-9a-f]{64}", stem)
    names = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in sorted(os.listdir(stage_dir), key=_by_number):
            full = os.path.join(stage_dir, fname)
            if not os.path.isfile(full):
                continue
            if stored and fname.startswith(stem + "_"):
                fname = "page" + fname[len(stem):]
            info = zipfile.ZipInfo(fname, date_time=(2020, 1, 1, 0, 0, 0))
            with open(full, "rb") as src:
                zf.writestr(info, src.read())
            names.append(fname)
        if manifest is not None:
            info = zipfile.ZipInfo("manifest.json", date_time=(2020, 1, 1, 0, 0, 0))
            zf.writestr(info, json.dumps({**manifest, "files": names}, indent=2).encode("utf-8"))
    return names


def _plain(value):
    """Whether this is a value of its own, with nothing in it that belongs to the source PDF."""
    if isinstance(value, (pikepdf.Dictionary, pikepdf.Array)):
        return not value.is_indirect and all(map(_plain, value.values() if isinstance(value, pikepdf.Dictionary) else value))
    return not isinstance(value, pikepdf.Stream)


def _spot(places, holder, numbers):
    """Where a bookmark or a link leads: the page, counted from 0, and the view of it. Nothing when it leads
    somewhere else, such as to a website."""
    number = numbers.get(_landing(places, holder))
    if number is None:
        return None
    place = holder.get("/Dest")
    if place is None:
        place = holder.A.D
    if isinstance(place, pikepdf.Name):
        place = places[str(place)]
    elif isinstance(place, pikepdf.String):
        place = places[bytes(place)]
    if isinstance(place, pikepdf.Dictionary):
        place = place.D
    view = list(place)[1:]
    return number, view if view and all(map(_plain, view)) else [pikepdf.Name.Fit]


def _website(bookmark):
    action = bookmark.get("/A")
    if "/Dest" in bookmark or not isinstance(action, pikepdf.Dictionary) or action.get("/S") != "/URI":
        return None
    address = action.get("/URI")
    return bytes(address) if isinstance(address, pikepdf.String) else None


def _promoted_bookmarks(items):
    """Drop website links belonging to an omitted page, but keep their local descendants."""
    for item in items:
        if item.action is None:
            yield item
        else:
            yield from _promoted_bookmarks(item.children)


def _part_bookmarks(part, first, items):
    """The bookmarks of the pages in this part. One that leads to another part goes, and the ones below move up.
    A heading that leads nowhere stays as long as there is something below it. One that opens a website belongs to no
    page, so it stays in every part that has the bookmark above it."""
    kept = []
    for title, closed, look, leads, website, spot, below in items:
        below = _part_bookmarks(part, first, below)
        if spot and first <= spot[0] < first + len(part.pages):
            goal = {"destination": pikepdf.Array([part.pages[spot[0] - first].obj, *spot[1]])}
        elif website is not None:
            goal = {"action": pikepdf.Dictionary(S=pikepdf.Name.URI, URI=pikepdf.String(website))}
        elif below and not leads:
            goal = {}
        else:
            kept.extend(_promoted_bookmarks(below))
            continue
        item = pikepdf.OutlineItem(title, **goal, **look)
        item.is_closed = closed
        item.children.extend(below)
        kept.append(item)
    return kept


def _part_links(part, first, links):
    """pdfcpu leaves the links between pages leading nowhere. Lead them to their page again, or take them out when
    that page is in another part."""
    for index, page in enumerate(part.pages):
        spots = links.get(first + index)
        notes = page.obj.get("/Annots")
        if not spots or not isinstance(notes, pikepdf.Array) or len(notes) != spots["count"]:
            continue
        kept = []
        for place, note in enumerate(notes):
            spot = spots.get(place)
            if spot:
                if not first <= spot[0] < first + len(part.pages):
                    continue
                dest = pikepdf.Array([part.pages[spot[0] - first].obj, *spot[1]])
                if "/A" in note:
                    note.A = pikepdf.Dictionary(S=pikepdf.Name.GoTo, D=dest)
                    if "/Dest" in note:
                        del note["/Dest"]
                else:
                    note.Dest = dest
            kept.append(note)
        if kept:
            page.obj.Annots = pikepdf.Array(kept)
        else:
            del page.obj["/Annots"]


def _shown_fields(fields, shown, depth=0):
    """The form fields with a box on these pages. A field can have boxes on the pages of several parts."""
    kept = []
    for field in fields:
        boxes = field.get("/Kids")
        if isinstance(boxes, pikepdf.Array) and depth < 32:
            field.Kids = pikepdf.Array(_shown_fields([box for box in boxes if isinstance(box, pikepdf.Dictionary)],
                                                     shown, depth + 1))
            if len(field.Kids):
                kept.append(field)
        elif field.objgen in shown:
            kept.append(field)
    return kept


def _part_form(part, form):
    """pdfcpu keeps the form of a part only when a field is on its first page. Without it the boxes are still drawn,
    but nobody can fill them in."""
    shown, fields = set(), {}
    for page in part.pages:
        for note in page.obj.get("/Annots", []):
            if isinstance(note, pikepdf.Dictionary) and note.get("/Subtype") == "/Widget" and note.is_indirect:
                shown.add(note.objgen)
                field, depth = note, 0
                while isinstance(field.get("/Parent"), pikepdf.Dictionary) and depth < 32:
                    field, depth = field.Parent, depth + 1
                fields[field.objgen] = field
    if not shown:
        return
    if "/AcroForm" not in part.Root:
        part.Root.AcroForm = part.copy_foreign(form)
    part.Root.AcroForm.Fields = pikepdf.Array(_shown_fields(fields.values(), shown))


def _complete_split_parts(source, stage):
    """pdfcpu builds every part around its pages only. Give each part what the source says about those pages and about
    the whole document: the title and author, the language, the form, the bookmarks, the links between pages and the
    page labels.
    Files attached to the whole PDF are not copied into every part. Parts follow the archive's page order, including a
    shorter last part and numbering restarts."""
    with pikepdf.open(source) as original:
        labels = _page_labels(original)
        about = {key: bytes(value) for key, value in original.docinfo.items() if isinstance(value, pikepdf.String)}
        language = original.Root.get("/Lang")
        form = original.Root.get("/AcroForm")
        if isinstance(form, pikepdf.Dictionary):        # how its fields look, without the fields
            form = original.make_indirect(pikepdf.Dictionary(
                {key: form[key] for key in ("/DA", "/DR", "/NeedAppearances", "/Q") if key in form}))
        places = _places(original)
        numbers = {}
        for index, page in enumerate(original.pages):
            numbers.setdefault(page.objgen, index)

        def outline(items):
            return [(item.title, item.is_closed, {"color": item.color, "flags": item.flags},
                     "/Dest" in item.obj or "/A" in item.obj, _website(item.obj), _spot(places, item.obj, numbers),
                     outline(item.children)) for item in items]

        bookmarks = []
        if "/Outlines" in original.Root:
            try:
                with original.open_outline() as tree:
                    bookmarks = outline(tree.root)
            except (pikepdf.OutlineStructureError, TypeError, ValueError):
                pass        # bookmarks that cannot be followed cannot be shared out
        links = {}
        for index, page in enumerate(original.pages):
            notes = page.obj.get("/Annots")
            if isinstance(notes, pikepdf.Array):
                spots = {place: spot for place, note in enumerate(notes)
                         if isinstance(note, pikepdf.Dictionary) and note.get("/Subtype") == "/Link"
                         and (spot := _spot(places, note, numbers))}
                if spots:
                    links[index] = {"count": len(notes), **spots}

        first = 0
        for name in sorted(os.listdir(stage), key=_by_number):
            if not name.lower().endswith(".pdf"):
                continue
            with pikepdf.open(os.path.join(stage, name), allow_overwriting_input=True) as part:
                end = first + len(part.pages)
                for key, value in about.items():
                    part.docinfo[key] = pikepdf.String(value)
                if isinstance(language, pikepdf.String):
                    part.Root.Lang = pikepdf.String(bytes(language))
                if isinstance(form, pikepdf.Dictionary):
                    _part_form(part, form)
                _part_links(part, first, links)
                kept = _part_bookmarks(part, first, bookmarks)
                if kept:
                    with part.open_outline() as tree:
                        tree.root[:] = kept
                if labels:
                    _number_pages(part, labels[first:end])
                part.save(min_version="1.3", deterministic_id=True, compress_streams=False,
                          stream_decode_level=pikepdf.StreamDecodeLevel.none)
                first = end


def pdf_split(inp, s, out_dir):
    span = int(s.get("span", 1))
    stage = tempfile.mkdtemp(dir=out_dir)
    try:
        _run(["split", "--", inp, stage, str(span)], out_dir)
        _complete_split_parts(inp, stage)
        out = os.path.join(out_dir, "split-pages.zip")
        dates = _dates(inp)
        for name in os.listdir(stage):
            if name.lower().endswith(".pdf"):
                _finish_pdf(os.path.join(stage, name), dates)
        files = _pack_zip(stage, out, inp, {"span": span})
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {"archive": {"path": out, "format": "zip",
                        "props": {"format": "zip", "count": len(files), "span": span,
                                  "bytes": os.path.getsize(out)}}}


def extract_images(inp, s, out_dir):
    pages = _pages(s.get("pages"))
    if pages:
        _require_match(inp, pages, out_dir)
    stage = tempfile.mkdtemp(dir=out_dir)
    try:
        args = ["extract", "--mode", "image"]
        if pages:
            args += ["--pages", pages]
        args += ["--", inp, stage]
        _run(args, out_dir)
        out = os.path.join(out_dir, "extracted-images.zip")
        files = _pack_zip(stage, out, inp, {"pages": pages or "all"})
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return {"archive": {"path": out, "format": "zip",
                        "props": {"format": "zip", "count": len(files),
                                  "bytes": os.path.getsize(out)}}}


def _split_paths(value):
    """Prefer the shortest existing name that leaves a valid list, including empty slots."""
    pieces = value.split(",")
    count = len(pieces)

    def name(start, end):
        return ",".join(pieces[start:end]).strip()

    def file_end(start, ends):
        for end in ends:
            path = name(start, end)
            if not path or os.path.isfile(path):
                return end

    # Build valid suffixes backwards. Try the nearest boundary first, as in the original list.
    whole = {count: count}
    for start in reversed(range(count)):
        end = file_end(start, reversed(whole))
        if end:
            whole[start] = end

    paths, start = [], 0
    while start < count:
        end = whole.get(start) or file_end(start, range(start + 1, count + 1))
        if not end:
            # Report the first missing name, without splitting an existing folder at a dot.
            limit = next(e for e in reversed(whole) if e > start)
            folder = os.path.dirname(name(start, limit))
            first = start + (folder.count(",") if folder and os.path.isdir(folder) else 0)
            end = next((e for e in range(first + 1, limit)
                        if os.path.splitext(pieces[e - 1].strip())[1][1:].isalnum()), limit)
            paths.append(name(start, end))
            break
        if path := name(start, end):
            paths.append(path)
        start = end
    return paths


def _relabel_merged_bookmarks(pdf, titles):
    """Keep nested outlines and destinations as created by the merger."""
    item = pdf.Root.get("/Outlines", {}).get("/First")
    reserved, counts = set(titles), {}
    for title in titles:
        if item is None:
            raise ValueError("the merged document has fewer bookmarks than input files")
        count = counts.get(title, 0) + 1
        while count > 1 and f"{title} ({count})" in reserved:
            count += 1
        counts[title] = count
        item.Title = title if count == 1 else f"{title} ({count})"
        item = item.get("/Next")
    if item is not None:
        raise ValueError("the merged document has more bookmarks than input files")


def _keep_attachments(path, sources):
    """pdfcpu keeps one attachment for each name, so add the different files it left out."""
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        held = {(name, spec.filename, spec.get_file().read_bytes()) for name, spec in pdf.attachments.items()}
        # A name-tree key can be an opaque identifier, unrelated to the filename.
        taken = set(pdf.attachments) | {spec.filename for spec in pdf.attachments.values()}
        missing = False
        for source in sources:
            with pikepdf.open(source) as other:
                for name, spec in other.attachments.items():
                    original = spec.get_file()
                    data = original.read_bytes()
                    if (name, spec.filename, data) in held:
                        continue
                    filename = spec.filename or name
                    stem, extension = os.path.splitext(filename)
                    free, number = filename, 2
                    while free in taken:
                        free, number = f"{stem} ({number}){extension}", number + 1
                    params = original.obj.get("/Params", {})
                    pdf.attachments[free] = pikepdf.AttachedFileSpec(
                        pdf, data, filename=free, description=spec.description, mime_type=original.mime_type,
                        relationship=spec.relationship, creation_date=str(params.get("/CreationDate", "")),
                        mod_date=str(params.get("/ModDate", "")))
                    held.add((name, spec.filename, data))
                    taken.add(free)
                    missing = True
        if missing:
            pdf.save(path)


def _keep_merged_labels(path, sources, divider):
    """pdfcpu keeps the page numbering of the first PDF and runs it on over the others. Number every page as its own
    PDF did. The pages of a PDF without a numbering count from 1, and a divider page has no number."""
    numbering = []
    for source in sources:
        with pikepdf.open(source) as pdf:
            numbering.append((_page_labels(pdf), len(pdf.pages)))
    if not any(labels for labels, _ in numbering):
        return
    merged = []
    for labels, count in numbering:
        if merged and divider:
            merged.append((("", b""), 1))
        merged.extend(labels or [(("/D", b""), number) for number in range(1, count + 1)])
    with pikepdf.open(path, allow_overwriting_input=True) as pdf:
        if len(merged) != len(pdf.pages):
            raise ValueError("the merged document does not have the pages of its input files")
        _number_pages(pdf, merged)
        pdf.save(path)


def pdf_merge(inp, s, out_dir):
    extras = _split_paths(str(s.get("extra_pdfs") or ""))
    sources = [inp] + extras
    for src in sources:
        if not os.path.isfile(src):
            raise FileNotFoundError(f"PDF not found: {src}")
        if src != inp:
            _require_plain_pdf(src)
    out = os.path.join(out_dir, "merged.pdf")
    args = ["merge"]
    if not bool(s.get("bookmarks", True)):
        args.append("--bookmarks=false")
    if bool(s.get("divider", False)):
        args.append("--divider")
    args += ["--", out] + sources
    _run(args, out_dir)
    _keep_attachments(out, sources)
    _keep_merged_labels(out, sources, bool(s.get("divider", False)))
    titles = None
    if s.get("bookmarks", True):
        titles = s.get("_bookmark_titles") or [os.path.splitext(os.path.basename(p))[0] for p in sources]
    return _doc_out(out, out_dir, {"merged_files": len(sources)}, source=inp, titles=titles)


PAPER = {"a3": (297, 420), "a4": (210, 297), "a5": (148, 210), "a6": (105, 148),
         "letter": (215.9, 279.4), "legal": (215.9, 355.6), "tabloid": (279.4, 431.8)}      # millimetres


def _shown_size(page):
    """Width and height of a page as readers show it, in points."""
    left, bottom, right, top = (float(n) for n in page.cropbox)
    wide, high = abs(right - left), abs(top - bottom)
    node = page.obj
    while "/Rotate" not in node and "/Parent" in node:      # a whole file can be turned at once
        node = node["/Parent"]
    return (high, wide) if int(node.get("/Rotate", 0)) % 180 else (wide, high)


def _selected_numbers(inp, pages, count, out_dir):
    if not pages:
        return range(1, count + 1)
    # Use the same page selector as resize. The JSON keys are one-based page numbers.
    info = _run_on_pages(["info", "-j", "--pages", pages, "--", inp], pages, out_dir)
    boundaries = json.loads(info[info.index("{"):])["infos"][0].get("pageBoundaries")
    if not boundaries:
        raise ValueError(f"page selection {pages!r} matches no page in this PDF")
    return sorted(map(int, boundaries))


def resize_pages(inp, s, out_dir):
    size, pages = str(s.get("size", "a4")), _pages(s.get("pages", ""))
    orientation, turn = str(s.get("orientation", "keep")), bool(s.get("turn", False))
    paper = PAPER.get(size) or (float(s.get("width", 0)), float(s.get("height", 0)))
    if min(paper) <= 0:
        raise ValueError("a custom size needs both width and height in millimetres")
    short, long = sorted(side * 72 / 25.4 for side in paper)
    with pikepdf.open(inp) as pdf:
        before = [_shown_size(page) for page in pdf.pages]
    if not before:
        raise ValueError("this PDF has no pages to resize")
    chosen = _selected_numbers(inp, pages, len(before), out_dir)

    def run(source, target, across, up, selection, rotate):
        description = f"dimensions:{across:.3f} {up:.3f}, enforce:on, rotate:{'on' if rotate else 'off'}"
        args = ["resize", *(["--pages", selection] if selection else []), "--", description, source, target]
        _run_on_pages(args, selection, out_dir)

    out = os.path.join(out_dir, "document.pdf")
    if size == "custom" and orientation == "keep":
        run(inp, out, paper[0] * 72 / 25.4, paper[1] * 72 / 25.4, pages, False)
    elif orientation != "keep":
        wide = orientation == "landscape"
        run(inp, out, long if wide else short, short if wide else long, pages, turn)
    else:
        portrait, landscape = [], []
        for number in chosen:
            width, height = before[number - 1]
            (landscape if width > height else portrait).append(str(number))
        if portrait and landscape:
            with tempfile.TemporaryDirectory(dir=out_dir) as work:
                step = os.path.join(work, "portrait.pdf")
                run(inp, step, short, long, ",".join(portrait), False)
                run(step, out, long, short, ",".join(landscape), False)
        elif portrait:
            run(inp, out, short, long, pages, False)
        else:
            run(inp, out, long, short, pages, False)
    with pikepdf.open(out) as pdf:
        if len(pdf.pages) != len(before):
            raise RuntimeError("resizing changed the page count")
        changed = sum(any(abs(a - b) > 1 for a, b in zip(old, _shown_size(page)))
                      for old, page in zip(before, pdf.pages))
    return _doc_out(out, out_dir, {"changed_pages": changed}, source=inp)


HANDLERS = {
    "document.extract.images": extract_images,
    "document.pdf.delete-pages": delete_pages,
    "document.pdf.extract-pages": extract_pages,
    "document.pdf.merge": pdf_merge,
    "document.pdf.resize-pages": resize_pages,
    "document.pdf.rotate": rotate,
    "document.pdf.split": pdf_split,
    "document.pdf.encrypt": encrypt,
    "document.pdf.page-numbers": page_numbers,
    "document.pdf.page-labels": page_labels,
    "document.pdf.watermark": watermark,
    "document.pdf.read-form": read_form,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    _require_plain_pdf(params["inputs"]["document"]["path"])
    return {"outputs": HANDLERS[cap](params["inputs"]["document"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": _version(),
            "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"pdfcpu does not implement {exc}", "check machine.yaml bindings")
        except LabelSectionError as exc:
            resp = _error(rid, "provider.failed", str(exc),
                          'check sections, for example [{"page": 1, "style": "roman"}]')
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
