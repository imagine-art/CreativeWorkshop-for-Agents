"""qpdf provider (via pikepdf / libqpdf): speaks provider-protocol@1."""
import hashlib
import json
import mimetypes
import os
import re
import shutil
import sys
import tempfile
import textwrap
import unicodedata
from itertools import chain
from pathlib import PureWindowsPath

import pikepdf
from pikepdf.form import ExtendedAppearanceStreamGenerator

PROVIDER = "qpdf"
MULTILINE, PASSWORD, COMB = 1 << 12, 1 << 13, 1 << 24  # text field flags


def _open(path):
    try:
        return pikepdf.open(path)
    except pikepdf.PasswordError as exc:
        raise ValueError("this PDF is password-protected. Run document.pdf.decrypt on it first") from exc


def _drawn(widget):
    """The text drawn for a form field."""
    look = widget.obj.get("/AP", {}).get("/N")
    if not isinstance(look, pikepdf.Stream):
        return b""
    return b"".join(bytes(part) for operands, operator in pikepdf.parse_content_stream(look)
                    if str(operator) in ("Tj", "TJ")
                    for item in operands for part in (item if isinstance(item, pikepdf.Array) else [item])
                    if isinstance(part, pikepdf.String))


def _name_letters(form):
    """Fonts every reader has may leave out how letters are numbered, and then only plain ASCII could be drawn.

    Returns the fonts without letter widths. Copies are changed, so what is already drawn stays the same.
    """
    fonts, unmeasured = form.get("/DR", {}).get("/Font", {}), set()
    for name, font in list(fonts.items()):
        if "/Widths" not in font:
            unmeasured.add(name)
            if "/Encoding" not in font and str(font.get("/BaseFont")).startswith(("/Helvetica", "/Times", "/Courier", "/Arial")):
                fonts[name] = pikepdf.Dictionary({**dict(font.items()), "/Encoding": pikepdf.Name.WinAnsiEncoding})
    return unmeasured


def _wrap(field, width):
    """Break lines by an average letter width, for fonts that do not say how wide their letters are."""
    size = float(re.search(rb"([\d.]+)\s+Tf", field.default_appearance)[1]) or 11     # 0 means automatic
    return "\n".join(row for line in field.value_as_string.splitlines()
                     for row in textwrap.wrap(line, max(1, int(width / (size * 0.55)))) or [""])


def _draw_values(pdf):
    """Draw the values of a form that leaves it to the reader. QPDF alone puts every value on a single line."""
    form = pdf.acroform
    if not form.needs_appearances:
        return
    unmeasured = _name_letters(pdf.Root.AcroForm)
    fields = [field for field in form.fields if field.field_type in ("/Tx", "/Ch") and field.value_as_string]
    saved = []      # how the last program to fill the form drew it, with whatever fonts it had
    for field in fields:
        looks = [widget.obj.get("/AP", {}).get("/N") for widget in form.get_annotations_for_field(field)]
        saved.append([(look, look.read_bytes()) if isinstance(look, pikepdf.Stream) else None for look in looks])
        if field.field_type == "/Tx" and field.flags & PASSWORD:    # readers never show it
            field.obj.V = pikepdf.String("*" * len(field.value_as_string))
    pdf.generate_appearance_streams()
    for field, looks in zip(fields, saved):
        value, widgets = field.value_as_string, form.get_annotations_for_field(field)
        width = min((float(widget.rect.width) for widget in widgets), default=0)
        wraps = field.flags & MULTILINE and (len(value.splitlines()) > 1 or len(value) * 8 > width)
        if field.field_type == "/Tx" and width and (wraps or field.flags & COMB):
            try:
                font = re.search(rb"(/\S+)\s+[\d.]+\s+Tf", field.default_appearance)
                if wraps and font and font[1].decode("latin-1") in unmeasured:
                    field.obj.V = pikepdf.String(_wrap(field, width))
                ExtendedAppearanceStreamGenerator(pdf, form).generate_text(field)
            except (AttributeError, LookupError, NotImplementedError, RuntimeError, TypeError, ValueError):
                pass    # an unusual font: keep the single line
        # Letters the form's font does not have are drawn as question marks.
        for widget, look in zip(widgets, looks):
            if _drawn(widget).count(b"?") <= value.count("?"):
                continue
            if look:
                look[0].write(look[1])
                widget.obj.AP.N = look[0]
            if not look or not _drawn(widget):
                raise ValueError(f"the form's font cannot draw every letter in the field "
                                 f"{field.fully_qualified_name!r}: {value[:80]!r}. "
                                 "Save the filled form in a PDF reader first, or use plain letters")


# The types that offices send around. The table of the computer differs from one system to the next.
FILE_TYPES = {".csv": "text/csv", ".json": "application/json", ".md": "text/markdown", ".xml": "text/xml",
              ".zip": "application/zip", ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
              ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
              ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation"}
ROLES = {"attachment": "/Unspecified", "source": "/Source", "data": "/Data", "supplement": "/Supplement",
         "alternative": "/Alternative"}


def _attachment_key(name):
    # Match extraction on case-insensitive file systems and normalized Unicode.
    return unicodedata.normalize("NFC", name).rstrip(" .").casefold()


def _free_name(name, taken):
    """The name itself, or "name (2).txt" when the PDF already holds another file called that."""
    stem, ext = os.path.splitext(name)
    number, free = 1, name
    while _attachment_key(free) in taken:
        number += 1
        free = f"{stem} ({number}){ext}"
    return free


def attach(inp, s, out_dir, file):
    out = os.path.join(out_dir, "document.pdf")
    extra = s.get("extra_files", "")
    if isinstance(extra, str):  # direct provider calls use the public, comma-separated setting
        extra = [part.strip().strip('"') for part in extra.split(",") if part.strip()]
    paths = [file, *extra]
    names = s.get("_input_names", [])[1:]
    if len(names) != len(paths):
        names = [os.path.basename(path) for path in paths]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise ValueError(f"these files to attach do not exist: {', '.join(missing)}")
    role = pikepdf.Name(ROLES[str(s.get("role", "attachment"))])
    with _open(inp) as pdf:
        held = {(_attachment_key(name), hashlib.sha256(spec.get_file().read_bytes()).digest()): name
                for name, spec in pdf.attachments.items()}
        taken = {"manifest.json", *(_attachment_key(name) for name in pdf.attachments)}
        added, skipped = [], []
        for path, original in zip(paths, names, strict=True):
            if (not original or re.search(r'[/\\:<>"|?*\x00-\x1f\x7f]', original)
                    or original.endswith((" ", ".")) or PureWindowsPath(original).is_reserved()):
                raise ValueError(f"rename {original!r} so it can be extracted on any platform")
            with open(path, "rb") as f:
                data = f.read()
            mark = hashlib.sha256(data).digest()
            key = (_attachment_key(original), mark)
            if key in held:
                skipped.append(held[key])
                continue
            name = _free_name(original, taken)
            kind = FILE_TYPES.get(os.path.splitext(name)[1].lower()) or mimetypes.guess_type(name)[0]
            spec = pikepdf.AttachedFileSpec(pdf, data, filename=name, description=str(s.get("description", "")),
                                            mime_type=kind or "application/octet-stream", relationship=role)
            pdf.attachments[name] = spec          # also lists it in /AF, where archive and invoice programs look
            taken.add(_attachment_key(name))
            held[key] = name
            held[_attachment_key(name), mark] = name
            added.append(name)
        if s.get("open_panel", False):
            pdf.Root.PageMode = pikepdf.Name.UseAttachments
        # Files inside a PDF need version 1.7 for their role.
        pdf.save(out, deterministic_id=True, min_version="1.7")
        pages, total = len(pdf.pages), len(pdf.attachments)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": pages, "attached": added, "already_attached": skipped, "attachments": total,
        "bytes": os.path.getsize(out)}}}



def _reachable_objects(pdf, roots=None, seen=None):
    """Walk dictionaries and streams without reading their contents, following each reference once."""
    pending = [pdf.trailer] if roots is None else list(roots)
    seen = set() if seen is None else set(seen)
    while pending:
        obj = pending.pop()
        if not isinstance(obj, (pikepdf.Array, pikepdf.Dictionary, pikepdf.Stream)):
            continue
        if obj.is_indirect:
            if obj.objgen in seen:
                continue
            seen.add(obj.objgen)
        yield obj
        if isinstance(obj, pikepdf.Array):
            pending.extend(obj)
        else:
            pending.extend(value for _, value in obj.items())



def _outside_attachment_panel(pdf, selected, retained):
    """Yield roots other than the selected names and their catalog associations.

    QPDF's attachment deletion clears the file spec itself, so checking only after deletion
    would miss an alias that leaves a broken page annotation or associated file.
    """
    root = pdf.Root
    roots = [value for key, value in pdf.trailer.items() if key != "/Root"]
    roots.extend(value for key, value in root.items() if key not in ("/Names", "/AF"))
    roots.extend(value for key, value in root.get("/Names", {}).items() if key != "/EmbeddedFiles")
    def selected_association(item):
        return any((item.is_indirect and spec.is_indirect and item.objgen == spec.objgen)
                   or (not item.is_indirect and not spec.is_indirect and item == spec) for spec in selected)
    roots.extend(item for item in root.get("/AF", []) if not selected_association(item))
    roots.extend(retained)
    return _reachable_objects(pdf, roots, {root.objgen})


def _embedded_streams(obj):
    if not isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
        return []
    if str(obj.get("/Type", "")) == "/EmbeddedFile" and isinstance(obj, pikepdf.Stream):
        return [obj]
    files = obj.get("/EF")
    if isinstance(files, pikepdf.Dictionary):
        return [stream for _, stream in files.items() if isinstance(stream, pikepdf.Stream)]
    return []


def _file_streams(spec):
    files = spec.obj.get("/EF")
    if not isinstance(files, pikepdf.Dictionary) or not len(files):
        raise ValueError("a selected attachment has no readable embedded file")
    streams = [stream for _, stream in files.items()]
    if any(not isinstance(stream, pikepdf.Stream) or not stream.is_indirect for stream in streams):
        raise ValueError("a selected attachment has an unsupported file reference")
    return streams


def _digest(stream):
    return hashlib.sha256(stream.read_bytes()).digest()


def _file_digests(spec):
    return {key: _digest(stream) for key, stream in spec.obj.EF.items()}


def _remove_selection(raw, available):
    if raw == "":
        return list(available)
    try:
        names = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError('names must be a JSON list of exact attachment names, like ["report.csv"]') from exc
    if not isinstance(names, list) or not names or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("names must be a non-empty JSON list of attachment names")
    if len(set(names)) != len(names):
        raise ValueError("list each attachment name only once")
    missing = [name for name in names if name not in available]
    if missing:
        raise ValueError(f"attachment names not found: {', '.join(map(repr, missing))}")
    return names


def remove_attachments(inp, s, out_dir):
    """Remove named document attachments; refuse a removal that leaves another reference to their data."""
    out = os.path.join(out_dir, "attachments-removed.pdf")
    if os.path.abspath(inp) == os.path.abspath(out) or (os.path.exists(out) and os.path.samefile(inp, out)):
        raise ValueError("choose a different output path so the original PDF stays unchanged")
    fd, temporary = tempfile.mkstemp(suffix=".pdf", dir=out_dir)
    os.close(fd)
    try:
        with _open(inp) as pdf:
            if pdf.is_encrypted:
                raise ValueError("decrypt the PDF first; rewriting would drop its encryption")
            if "/Perms" in pdf.Root or any(
                isinstance(obj, pikepdf.Dictionary) and (
                    str(obj.get("/Type", "")) in ("/Sig", "/DocTimeStamp")
                    or ("/ByteRange" in obj and "/Contents" in obj)
                ) for obj in _reachable_objects(pdf)
            ):
                raise ValueError("this PDF is signed or has signature permissions; rewriting could invalidate them")
            available = list(pdf.attachments)
            names = _remove_selection(s.get("names", ""), available)
            if not names:
                raise ValueError("this PDF has no named document attachments; page-only attachments are not supported")
            targets = {stream.objgen: _digest(stream) for name in names
                       for stream in _file_streams(pdf.attachments[name])}
            target_digests = set(targets.values())
            remaining = {name: _file_digests(pdf.attachments[name]) for name in available if name not in names}
            selected_specs = [pdf.attachments[name].obj for name in names]
            retained_specs = [pdf.attachments[name].obj for name in remaining]
            if any(obj.is_indirect and obj.objgen in targets
                   for obj in _outside_attachment_panel(pdf, selected_specs, retained_specs)):
                raise ValueError("a selected file is still referenced elsewhere in the PDF; no copy was made")
            for name in names:
                # The QPDF attachment API also removes the corresponding catalog /AF reference.
                del pdf.attachments[name]
            if set(pdf.attachments) != set(remaining):
                raise ValueError("removing an attachment would also change another attachment name")
            # A file can also be linked by a page annotation, an associated-file array, a launch
            # action, or another name. Do not change those structures or silently leave the data.
            embedded = {}
            for obj in _reachable_objects(pdf):
                if obj.is_indirect and obj.objgen in targets:
                    raise ValueError("a selected file is still referenced elsewhere in the PDF; no copy was made")
                for stream in _embedded_streams(obj):
                    if stream.objgen not in embedded:
                        embedded[stream.objgen] = _digest(stream)
            if set(embedded.values()) & target_digests:
                raise ValueError("another embedded file contains the same data as a selected file; no copy was made")
            if s.get("names", "") == "" and embedded:
                raise ValueError("this PDF also contains files outside the attachment panel; remove them separately")
            if not remaining and not embedded and str(pdf.Root.get("/PageMode", "")) == "/UseAttachments":
                del pdf.Root["/PageMode"]
            pages = len(pdf.pages)
            # A complete rewrite drops unreachable streams instead of appending an incremental update.
            pdf.save(temporary, deterministic_id=True)
        with pikepdf.open(temporary) as saved:
            if len(saved.pages) != pages or set(saved.attachments) != set(remaining):
                raise ValueError("the saved copy did not preserve the expected pages or attachment names")
            if any(_file_digests(saved.attachments[name]) != digests for name, digests in remaining.items()):
                raise ValueError("the saved copy did not preserve a retained attachment")
            # Verify the output, including any orphaned embedded-file streams in its object table.
            inspected = set()
            for obj in chain(saved.objects, _reachable_objects(saved)):
                for stream in _embedded_streams(obj):
                    if stream.objgen not in inspected and _digest(stream) in target_digests:
                        raise ValueError("the saved copy still contains the selected embedded data")
                    inspected.add(stream.objgen)
        os.replace(temporary, out)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": pages, "removed": names, "remaining": list(remaining),
        "bytes": os.path.getsize(out)}}}


def repair(inp, s, out_dir):
    linearize = bool(s.get("linearize", True))
    out = os.path.join(out_dir, "repaired.pdf")
    with _open(inp) as pdf:
        pages = len(pdf.pages)
        pdf.save(out, linearize=linearize, fix_metadata_version=True, deterministic_id=True)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"pages": pages, "linearized": linearize, "bytes": os.path.getsize(out)}}}


def flatten(inp, s, out_dir):
    out = os.path.join(out_dir, "flattened.pdf")
    with _open(inp) as pdf:
        pages = len(pdf.pages)
        _draw_values(pdf)
        pdf.flatten_annotations("all")
        pdf.save(out, deterministic_id=True)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"pages": pages, "flattened": True, "bytes": os.path.getsize(out)}}}


def decrypt(inp, s, out_dir):
    out = os.path.join(out_dir, "document.pdf")
    password = str(s.get("password", "secret"))
    # Encode the supplied text losslessly for modern and legacy PDF readers.
    spellings = [password.encode("utf-8")]
    if not password.isascii() and all(ord(c) <= 255 for c in password):
        spellings.append(password.encode("latin-1"))
    for spelling in spellings:
        try:
            pdf = pikepdf.open(inp, password=spelling)
            break
        except pikepdf.PasswordError:
            continue
    else:
        raise ValueError("the password does not open this PDF; check it and try again")
    with pdf:
        pages, locked = len(pdf.pages), pdf.is_encrypted
        if locked:
            pdf.save(out, deterministic_id=True)  # saving drops the encryption
    if not locked:
        shutil.copyfile(inp, out)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"format": "pdf", "bytes": os.path.getsize(out), "pages": pages,
                                   "was_encrypted": locked}}}


def _selected_pages(spec, total):
    """The chosen pages, counted from 0, in the words the other PDF tools understand."""
    raw = re.sub("[\u2010-\u2015]", "-", str(spec or "").strip().lower())      # phones and word processors change the dash
    if not raw:
        return list(range(total))
    picked = set()
    for part in raw.split(","):
        part = part.strip()
        if part in ("odd", "even"):
            picked.update(range(0 if part == "odd" else 1, total, 2))
            continue
        found = re.fullmatch(r"(\d+|l)?(?:\s*(-)\s*(\d+|l)?)?", part)
        if not found or not (found[1] or found[3]):
            raise ValueError(f"invalid page selection {part!r}. Write pages and ranges with commas, such as 1,3-5. "
                             "4- means page 4 to the end, l means the last page, and odd or even work too")
        first, last = (total if end == "l" else int(end) if end else None for end in found.group(1, 3))
        start = 1 if first is None else first
        end = (total if last is None else last) if found[2] else start
        if start < 1 or end < start or end > total:
            raise ValueError(f"invalid page selection {part!r} (PDF has {total} pages)")
        picked.update(range(start - 1, end))
    return sorted(picked)


def _shown_box(page):
    """The part of a page that readers show, before it is turned: its crop box, kept inside the media box."""
    media, shown = (sorted(map(float, box[0::2])) + sorted(map(float, box[1::2])) for box in (page.mediabox, page.cropbox))
    left, right, bottom, top = max(media[0], shown[0]), min(media[1], shown[1]), max(media[2], shown[2]), min(media[3], shown[3])
    if right <= left or top <= bottom:          # a crop box outside the page: readers fall back to the whole page
        left, right, bottom, top = media
    return left, bottom, right, top


def _turn(page):
    """How far readers turn a page clockwise: 0, 90, 180 or 270 degrees."""
    node = page.obj
    while "/Rotate" not in node and "/Parent" in node:      # a whole file can be turned at once
        node = node["/Parent"]
    return int(node.get("/Rotate", 0)) // 90 * 90 % 360


def crop(inp, s, out_dir):
    out = os.path.join(out_dir, "cropped.pdf")
    left, bottom = float(s.get("left", 0)), float(s.get("bottom", 0))
    right, top = float(s.get("right", 0)), float(s.get("top", 0))
    with _open(inp) as pdf:
        selected = _selected_pages(s.get("pages", ""), len(pdf.pages))
        if not selected:
            raise ValueError("page selection does not match any pages")
        for index in selected:
            page = pdf.pages[index]
            x0, y0, x1, y1 = _shown_box(page)
            turn = _turn(page)
            # The edges are those of the page as a reader shows it: inside an earlier crop, and turned.
            wide, high = (y1 - y0, x1 - x0) if turn % 180 else (x1 - x0, y1 - y0)
            page_right = right or wide
            page_top = top or high
            if page_right <= left or page_top <= bottom:
                raise ValueError("crop rectangle must have right greater than left and top greater than bottom")
            if page_right > wide + 1e-6 or page_top > high + 1e-6:
                raise ValueError(f"crop rectangle exceeds page {index + 1}")
            # The same rectangle before the page is turned, which is how the file stores it.
            box_left, box_bottom, box_right, box_top = {
                0: (left, bottom, page_right, page_top),
                90: (high - page_top, left, high - bottom, page_right),
                180: (wide - page_right, high - page_top, wide - left, high - bottom),
                270: (bottom, wide - page_right, page_top, wide - left),
            }[turn]
            page.CropBox = [x0 + box_left, y0 + box_bottom, x0 + box_right, y0 + box_top]
        pdf.save(out, deterministic_id=True)
        count = len(pdf.pages)
    return {"document": {"path": out, "format": "pdf",
                         "props": {"pages": count, "cropped_pages": len(selected), "bytes": os.path.getsize(out)}}}


def letterhead(inp, s, out_dir, letterhead):
    out = os.path.join(out_dir, "document.pdf")
    following, on_top = str(s.get("following_pages", "auto")), str(s.get("placement", "behind")) == "on-top"
    with _open(inp) as pdf, _open(letterhead) as paper:
        if not len(paper.pages):
            raise ValueError("the letterhead PDF has no pages")
        if following == "second" and len(paper.pages) < 2:
            raise ValueError("the letterhead has only one page. Add a second page for the following pages, "
                             "or choose auto, same or plain")
        if paper.Root.get("/AcroForm", {}).get("/Fields"):
            paper.flatten_annotations("all")
        chosen = _selected_pages(s.get("pages", ""), len(pdf.pages))
        if not chosen:
            raise ValueError("page selection does not match any pages")
        # One copy of each design is shared by all pages, so a long document hardly grows.
        designs = [pdf.copy_foreign(page.as_form_xobject()) for page in list(paper.pages)[:2]]
        # Pages can share one list of resources, so each design has its own name, unused in this document.
        used = {name for page in pdf.pages for name in page.resources.get("/XObject", {}).keys()}
        free = (f"/Letterhead{n}" for n in range(1, len(used) + 3) if f"/Letterhead{n}" not in used)
        designs = [(design, pikepdf.Name(name)) for design, name in zip(designs, free)]
        rest = None if following == "plain" else designs[0 if following == "same" else -1]
        stamped = 0
        for place, index in enumerate(chosen):
            design = designs[0] if place == 0 else rest
            if design is None:
                break
            page = pdf.pages[index]
            # Keep the shape of the design and centre it, when Letter paper meets A4.
            name = page.add_resource(design[0], pikepdf.Name.XObject, design[1])
            placed = page.calc_form_xobject_placement(design[0], name, pikepdf.Rectangle(page.cropbox))
            page.contents_add(b"q\n", prepend=True)       # what the page itself sets up must not move the design
            page.contents_add(b"\nQ\n")
            page.contents_add(placed, prepend=not on_top)
            stamped += 1
        pdf.save(out, deterministic_id=True)
        count = len(pdf.pages)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": count, "pages_with_letterhead": stamped, "bytes": os.path.getsize(out)}}}


def _resource_color_spaces(resources):
    """Follow resource edges only. A form can be shared or refer back to itself."""
    pending = [resources]
    seen = set()

    def visited(obj):
        if not isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)) or not obj.is_indirect:
            return False
        if obj.objgen in seen:
            return True
        seen.add(obj.objgen)
        return False

    while pending:
        group = pending.pop()
        if group is None or visited(group):
            continue
        if not isinstance(group, pikepdf.Dictionary):
            raise ValueError("invalid PDF resource dictionary")
        yield from group.get("/ColorSpace", {}).values()
        for key in ("/XObject", "/Pattern", "/Shading", "/Font", "/ExtGState"):
            entries = group.get(key)
            if entries is None or visited(entries):
                continue
            for obj in entries.values():
                if not isinstance(obj, (pikepdf.Dictionary, pikepdf.Stream)):
                    continue
                if key == "/ExtGState":
                    mask = obj.get("/SMask")
                    obj = mask.get("/G") if isinstance(mask, pikepdf.Dictionary) else None
                elif key == "/Pattern" and "/Shading" in obj:
                    obj = obj.Shading
                if obj is not None and not visited(obj):
                    pending.append(obj.get("/Resources"))
                    if "/ColorSpace" in obj:
                        yield obj.ColorSpace


def _ink_names(resources):
    spaces = list(_resource_color_spaces(resources))
    seen = set()
    while spaces:
        space = spaces.pop()
        if not isinstance(space, pikepdf.Array) or not len(space):
            continue
        if space.is_indirect:
            if space.objgen in seen:
                continue
            seen.add(space.objgen)
        kind = space[0]
        if kind in (pikepdf.Name.Indexed, pikepdf.Name.Pattern) and len(space) > 1:
            spaces.append(space[1])
        elif kind in (pikepdf.Name.Separation, pikepdf.Name.DeviceN):
            if len(space) < 4:
                raise ValueError("incomplete named color space")
            if kind == pikepdf.Name.Separation:
                names = [space[1]]
            elif isinstance(space[1], pikepdf.Array) and len(space[1]):
                names = space[1]
            else:
                raise ValueError("expected an array of ink names")
            for name in names:
                if not isinstance(name, pikepdf.Name):
                    raise ValueError("invalid ink name")
                yield name


def _ink_entry(ink):
    """Keep an unambiguous PDF spelling even when the original bytes aren't UTF-8."""
    escaped = ink.unparse(resolved=True).decode("ascii")
    try:
        name = bytes(ink)[1:].decode("utf-8")
    except UnicodeDecodeError:
        name = escaped[1:]
    return {"name": name, "pdf_name": escaped, "pages": []}


def extract_spot_inks(inp, s, out_dir):
    out = os.path.join(out_dir, "spot-inks.json")
    inks = {}
    with _open(inp) as pdf:
        pages = _selected_pages(s.get("pages", ""), len(pdf.pages))
        if not pages:
            raise ValueError("page selection does not match any pages")
        for index in pages:
            try:
                for ink in _ink_names(pdf.pages[index].obj.get("/Resources")):
                    # PDF names are byte strings. Two different names can look alike when displayed.
                    raw = bytes(ink)[1:]
                    if raw not in inks:
                        inks[raw] = _ink_entry(ink)
                    hits = inks[raw]["pages"]
                    if not hits or hits[-1] != index + 1:
                        hits.append(index + 1)
            except (ValueError, TypeError, AttributeError) as exc:
                raise ValueError(f"cannot read ink declarations on page {index + 1}: {exc}") from exc

    report = {"scope": "Page resource declarations may include inks that never print.",
              "pages_checked": [index + 1 for index in pages],
              "spot_inks": [], "process_channels": [], "special_names": []}
    for raw, entry in sorted(inks.items()):
        if raw in (b"Cyan", b"Magenta", b"Yellow", b"Black"):
            report["process_channels"].append(entry)
        elif raw in (b"All", b"None"):
            report["special_names"].append(entry)
        else:
            report["spot_inks"].append(entry)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    return {"report": {"path": out, "format": "json",
                       "props": {"spot_ink_count": len(report["spot_inks"]), "bytes": os.path.getsize(out)}}}


def extract_annotations(inp, s, out_dir):
    out = os.path.join(out_dir, "annotations.json")
    annotations = []
    with _open(inp) as pdf:
        pages = _selected_pages(s.get("pages", ""), len(pdf.pages))
        page_numbers = {page.obj.objgen: i for i, page in enumerate(pdf.pages, 1)}
        for page_index in pages:
            page = pdf.pages[page_index]
            for annot in page.obj.get("/Annots", []):
                if annot.get("/Subtype") == pikepdf.Name.Popup:
                    continue                # the window of another comment, with nothing of its own
                item = {"page": page_index + 1,
                        "type": str(annot.get("/Subtype", "")).lstrip("/"),
                        "rect": [float(v) for v in annot.get("/Rect", [])]}
                for key, name in (("contents", "/Contents"), ("title", "/T"), ("name", "/NM")):
                    value = annot.get(name)
                    if isinstance(value, pikepdf.String):
                        item[key] = str(value)
                action = annot.get("/A")
                if action and str(action.get("/S", "")) == "/URI":
                    item["uri"] = str(action.get("/URI", ""))
                destination = annot.get("/Dest")
                if action and str(action.get("/S", "")) == "/GoTo":
                    destination = action.get("/D")
                if isinstance(destination, (pikepdf.Name, pikepdf.String)):
                    item["destination"] = {"name": str(destination)}
                elif isinstance(destination, pikepdf.Array) and len(destination):
                    target = page_numbers.get(getattr(destination[0], "objgen", None))
                    if target:
                        item["destination"] = {"page": target}
                annotations.append(item)
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"annotation_count": len(annotations), "annotations": annotations}, f, ensure_ascii=False, indent=2)
    return {"annotations": {"path": out, "format": "json",
                            "props": {"annotation_count": len(annotations), "bytes": os.path.getsize(out)}}}


def poster(inp, s, out_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
    import sheets
    out = os.path.join(out_dir, "poster.pdf")
    with _open(inp) as pdf:
        number = int(s.get("page", 1))
        if not 1 <= number <= len(pdf.pages):
            raise ValueError(f"page {number} does not exist, the PDF has {len(pdf.pages)}")
        # A page can have visible annotations without any form fields.
        pdf.flatten_annotations("all")
        props = sheets.write(pdf.pages[number - 1], s, out)
    return {"document": {"path": out, "format": "pdf", "props": {**props, "bytes": os.path.getsize(out)}}}


HANDLERS = {
    "document.pdf.attach": attach,
    "document.pdf.detach-attachments": remove_attachments,
    "document.pdf.repair": repair,
    "document.pdf.flatten": flatten,
    "document.pdf.decrypt": decrypt,
    "document.pdf.crop": crop,
    "document.pdf.poster": poster,
    "document.extract.spot-inks": extract_spot_inks,
    "document.pdf.letterhead": letterhead,
    "document.extract.annotations": extract_annotations,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    others = {name: item["path"] for name, item in params["inputs"].items() if name != "document"}
    return {"outputs": HANDLERS[cap](params["inputs"]["document"]["path"],
                                     params.get("settings") or {}, params["output_dir"], **others)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(pikepdf, "__libqpdf_version__", pikepdf.__version__),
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
            resp = _error(rid, "provider.unsupported", f"qpdf does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid PDF")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
