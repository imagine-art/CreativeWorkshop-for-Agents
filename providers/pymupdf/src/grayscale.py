"""Turn the colours of a PDF into shades of gray. It stays a real PDF: words stay words, and links, bookmarks,
form fields and notes are kept. MuPDF rewrites what a page draws; this file covers what it leaves alone or gets wrong."""
import hashlib
import io
import os
import re

import fitz
from fitz import mupdf
from PIL import Image, ImageChops

LOOK = 36           # dots per inch at which a page is checked for colour
ROUNDING = 3        # a renderer may leave the three channels of a gray this far apart
HATCH = "GrayHatch"
NUMBER = r"[-+]?\d*\.?\d+\s+"
PAINT = re.compile(rf"(?<![\w.])(?:((?:{NUMBER}){{3}})(rg|RG)|((?:{NUMBER}){{4}})([kK]))\b")
INK = re.compile(r"#([0-9a-fA-F]{6})\b")
DRAWN = (("XObject", "Form"), ("Font", "Type3"), ("Pattern", None), ("Shading", None))


def chosen(spec, total):
    """The chosen pages, counted from 0, in the words the other PDF utilities understand."""
    text = re.sub("[\u2010-\u2015]", "-", str(spec or "").strip().lower())     # phones and word processors change the dash
    if not text:
        return list(range(total))
    picked = set()
    for part in (part.strip() for part in text.split(",")):
        if part in ("odd", "even"):
            picked.update(range(part == "even", total, 2))
            continue
        found = re.fullmatch(r"(\d+|l)?(?:\s*(-)\s*(\d+|l)?)?", part)
        if not found or not (found[1] or found[3]):
            raise ValueError(f"cannot read the page selection {part!r}. Write pages and ranges with commas, such as 1,3-5. "
                             "4- means page 4 to the end, l means the last page, and odd or even work too")
        first, last = (total if end == "l" else int(end) if end else None for end in found.group(1, 3))
        low = 1 if first is None else first
        high = (total if last is None else last) if found[2] else low
        if not 1 <= low <= high <= total:
            raise ValueError(f"page selection {part!r} is out of range: this PDF has {total} page{'s' * (total != 1)}")
        picked.update(range(low - 1, high))
    return sorted(picked)


def shows_colour(page):
    picture = page.get_pixmap(dpi=LOOK, alpha=False)
    red, green, blue = Image.frombytes("RGB", (picture.width, picture.height), picture.samples).split()
    return max(ImageChops.difference(one, other).getextrema()[1]
               for one, other in ((red, green), (green, blue), (red, blue))) > ROUNDING


def _gray(parts, space=None):
    """The shade MuPDF gives a colour, so that what is converted here matches the page around it."""
    space = space or {1: mupdf.fz_device_gray(), 3: mupdf.fz_device_rgb(), 4: mupdf.fz_device_cmyk()}[len(parts)]
    shade = mupdf.fz_convert_color(space, list(parts), mupdf.fz_device_gray(), mupdf.FzColorspace(), mupdf.FzColorParams())
    return round(min(1, max(0, shade[0])), 4)


def _gray_paint(found):
    parts, paint = (found[1], found[2]) if found[2] else (found[3], found[4])
    return f"{_gray([float(part) for part in parts.split()]):g} {'G' if paint in ('RG', 'K') else 'g'}"


def _gray_ink(found):
    return "#" + f"{round(255 * _gray([int(found[1][i:i + 2], 16) / 255 for i in (0, 2, 4)])):02x}" * 3


def _plain_text(holder):
    for key, colour, gray in (("DA", PAINT, _gray_paint), ("DS", INK, _gray_ink), ("RC", INK, _gray_ink)):
        written = mupdf.pdf_dict_gets(holder, key)
        if mupdf.pdf_is_string(written):
            text = mupdf.pdf_to_text_string(written)
            if colour.sub(gray, text) != text:
                mupdf.pdf_dict_puts(holder, key, mupdf.pdf_new_text_string(colour.sub(gray, text)))


def _mark(picture):
    return picture.width, picture.height, hashlib.blake2b(picture.samples, digest_size=16).digest()


class _Conversion:
    def __init__(self, doc):
        self.doc = doc
        self.pdf = mupdf.pdf_document_from_fz_document(doc.this)
        self.copies = {}        # a form, pattern or drawn letter -> the copy that is converted
        self.placed = {}        # the shading of a gradient -> the pattern that says where it lies
        self.spaces = {}        # what draws with hatches -> the colour spaces their colours are given in
        self.kept = {}          # how a picture looks in gray -> where it came from, for photos and gray pictures
        self.made = {}          # how a picture looks in gray -> the compact one already made for it
        self.sources = {}       # a copy -> what it was copied from
        self.seen = set()

    def load(self, number):
        return mupdf.pdf_load_object(self.pdf, number)

    def mine(self, item, copies=None):
        """A copy of a form, a pattern, a shading or a drawn letter, and of what it draws in turn. MuPDF rewrites
        these where they are stored, and a page that stays in colour may show the same ones."""
        copies = self.copies if copies is None else copies
        number = mupdf.pdf_to_num(item)
        if number not in copies:
            copies[number] = self.doc.get_new_xref()
            self.doc.update_object(copies[number], "<<>>")
            self.doc.xref_copy(number, copies[number])
            mine = self.load(copies[number])
            glyphs = mupdf.pdf_dict_gets(mine, "CharProcs")
            if mupdf.pdf_is_dict(glyphs):
                glyphs = mupdf.pdf_copy_dict(glyphs)
                mupdf.pdf_dict_puts(mine, "CharProcs", glyphs)
                self.swap(glyphs)
            if mupdf.pdf_dict_gets(mine, "PatternType").m_internal:
                mupdf.pdf_dict_puts(mine, "Type", fitz.PDF_NAME("Pattern"))     # MuPDF takes one without this for a colour
                shading = mupdf.pdf_dict_gets(mine, "Shading")
                if mupdf.pdf_is_dict(shading):
                    # MuPDF draws one gradient for all the patterns that share a shading, and loses where each one lies
                    own = self.mine(shading, {}) if mupdf.pdf_is_indirect(shading) else mupdf.pdf_add_object(self.pdf, shading)
                    mupdf.pdf_dict_puts(mine, "Shading", own)
                    self.placed[mupdf.pdf_to_num(own)] = copies[number]
            self.own(copies[number])
        return mupdf.pdf_new_indirect(self.pdf, copies[number], 0)

    def swap(self, group, kind=None):
        for i in range(mupdf.pdf_dict_len(group)):
            item = mupdf.pdf_dict_get_val(group, i)
            if mupdf.pdf_is_indirect(item) and (not kind or mupdf.pdf_to_name(mupdf.pdf_dict_gets(item, "Subtype")) == kind):
                mupdf.pdf_dict_put(group, mupdf.pdf_dict_get_key(group, i), self.mine(item))

    def own(self, number):
        """Give a page, or something it draws, copies of its own of all that MuPDF would rewrite in place."""
        holder = self.load(number)
        shared = mupdf.pdf_dict_get_inheritable(holder, fitz.PDF_NAME("Resources"))
        if not mupdf.pdf_is_dict(shared):
            return
        resources = mupdf.pdf_copy_dict(shared)
        mupdf.pdf_dict_puts(holder, "Resources", resources)
        for kind, drawn in DRAWN:
            if mupdf.pdf_is_dict(mupdf.pdf_dict_gets(resources, kind)):
                group = mupdf.pdf_copy_dict(mupdf.pdf_dict_gets(resources, kind))
                mupdf.pdf_dict_puts(resources, kind, group)
                self.swap(group, drawn)
        states = mupdf.pdf_dict_gets(resources, "ExtGState")
        for i in range(mupdf.pdf_dict_len(states)):     # a see-through shape is drawn by a form of its own
            mask = mupdf.pdf_dict_gets(mupdf.pdf_dict_get_val(states, i), "SMask")
            if mupdf.pdf_is_stream(mupdf.pdf_dict_gets(mask, "G")):
                states = mupdf.pdf_copy_dict(states)
                state = mupdf.pdf_copy_dict(mupdf.pdf_dict_get_val(states, i))
                mask = mupdf.pdf_copy_dict(mask)
                mupdf.pdf_dict_puts(mask, "G", self.mine(mupdf.pdf_dict_gets(mask, "G")))
                mupdf.pdf_dict_puts(state, "SMask", mask)
                mupdf.pdf_dict_put(states, mupdf.pdf_dict_get_key(states, i), state)
                mupdf.pdf_dict_puts(resources, "ExtGState", states)
        spaces = mupdf.pdf_dict_gets(resources, "ColorSpace")
        for i in range(mupdf.pdf_dict_len(spaces)):     # a hatch takes its colour from the page, in one of these
            space = mupdf.pdf_dict_get_val(spaces, i)
            if mupdf.pdf_array_len(space) == 2 and mupdf.pdf_to_name(mupdf.pdf_array_get(space, 0)) == "Pattern":
                self.spaces.setdefault(number, []).append(mupdf.pdf_array_get(space, 1))

    def plain_colours(self, note):
        """The colours a reader takes when it draws a note or a field again, for example after someone types in it."""
        border = mupdf.pdf_dict_gets(note, "MK")
        for holder, key in ((note, "C"), (note, "IC"), (border, "BC"), (border, "BG")):
            colour = mupdf.pdf_dict_gets(holder, key)
            parts = [mupdf.pdf_to_real(mupdf.pdf_array_get(colour, i)) for i in range(mupdf.pdf_array_len(colour))]
            if len(parts) in (3, 4):
                shade = mupdf.pdf_new_array(self.pdf, 1)
                mupdf.pdf_array_push_real(shade, _gray(parts))
                mupdf.pdf_dict_puts(holder, key, shade)
        for _ in range(8):      # a field may take its text colour from the group it belongs to
            _plain_text(note)
            note = mupdf.pdf_dict_gets(note, "Parent")
            if not mupdf.pdf_is_dict(note):
                break

    def looks(self, note):
        """The drawings a reader shows for a note or a field: the usual one, and those for pointing at it and
        pressing it. Fields often share them, so each gets its own."""
        found = []
        if not mupdf.pdf_is_dict(mupdf.pdf_dict_gets(note, "AP")):
            return found
        looks = mupdf.pdf_copy_dict(mupdf.pdf_dict_gets(note, "AP"))
        mupdf.pdf_dict_puts(note, "AP", looks)
        for i in range(mupdf.pdf_dict_len(looks)):
            look = mupdf.pdf_dict_get_val(looks, i)
            if mupdf.pdf_is_dict(look) and not mupdf.pdf_is_stream(look):      # one drawing for each state, as on and off
                look = mupdf.pdf_copy_dict(look)
                mupdf.pdf_dict_put(looks, mupdf.pdf_dict_get_key(looks, i), look)
            for holder, at in [(looks, i)] if mupdf.pdf_is_stream(look) else [(look, j) for j in range(mupdf.pdf_dict_len(look))]:
                drawing = mupdf.pdf_dict_get_val(holder, at)
                if mupdf.pdf_is_stream(drawing) and mupdf.pdf_is_indirect(drawing):
                    drawing = self.mine(drawing)
                    mupdf.pdf_dict_put(holder, mupdf.pdf_dict_get_key(holder, at), drawing)
                    found.append(mupdf.pdf_to_num(drawing))
        return found

    def convert_looks(self, looks):
        """MuPDF converts a page and the forms it draws, but not the looks of fields. So they go on a page of their
        own for a moment, which draws them all."""
        page = self.doc.new_page()
        drawing = self.doc.get_new_xref()
        self.doc.update_object(drawing, "<<>>")
        self.doc.update_stream(drawing, "".join(f"/L{look} Do\n" for look in looks).encode())
        self.doc.xref_set_key(page.xref, "Contents", f"{drawing} 0 R")
        self.doc.xref_set_key(page.xref, "Resources", "<</XObject<<" + "".join(f"/L{look} {look} 0 R" for look in looks) + ">>>>")
        page.recolor(1)
        page = None
        mupdf.pdf_delete_page(self.pdf, len(self.doc) - 1)

    def remember(self, xref):
        """MuPDF stores every picture again without loss, which makes a photo or a scan many times larger. Note the
        photos, and the pictures that are gray already, by what they will look like in gray."""
        def key(name):
            return self.doc.xref_get_key(xref, name)
        space = key("ColorSpace")[1]
        if key("ColorSpace")[0] == "xref":
            space = self.doc.xref_object(int(space.split()[0]), compressed=True)
        profile = re.fullmatch(r"\[\s*/ICCBased\s+(\d+) 0 R\s*\]", space)
        gray = bool(re.match(r"/DeviceGray|\[\s*/CalGray", space)
                    or (profile and self.doc.xref_get_key(int(profile[1]), "N")[1] == "1"))
        photo = re.search(r"/DCTDecode\s*\]?$", key("Filter")[1])
        if key("ImageMask")[1] == "true" or key("Mask")[0] == "array" or not (gray or photo):
            return
        try:
            picture = fitz.Pixmap(self.doc, xref)
        except Exception:       # a damaged picture: readers skip it, and so does MuPDF
            return
        if picture.colorspace and not picture.alpha:
            mark = _mark(fitz.Pixmap(fitz.csGRAY, picture))
            if gray or mark not in self.kept:       # the same picture in colour and in gray: the gray one is exact
                self.kept[mark] = xref, gray

    def settle(self, xref):
        """Give a picture that MuPDF stored again the size it had: the very same data if it was gray all along, and
        for a photo a gray JPEG as fine as the one it came from."""
        def key(name):
            return self.doc.xref_get_key(xref, name)
        try:
            picture = fitz.Pixmap(self.doc, xref)
        except Exception:
            return
        mask, mark = key("SMask")[1], _mark(picture)
        source, gray = self.kept.get(mark, (0, False))
        if mark in self.made or gray:
            self.doc.xref_copy(self.made.get(mark, source), xref)
            if key("SMask")[1] != mask:     # the same picture may be cut out in more than one way
                self.doc.xref_set_key(xref, "SMask", mask)
        elif source:
            try:
                stored = self.doc.xref_stream_raw(source)
                if not stored.startswith(b"\xff\xd8"):     # some programs wrap the JPEG in a second encoding
                    stored = self.doc.extract_image(source)["image"]
                fineness = Image.open(io.BytesIO(stored)).quantization[0]
                photo = io.BytesIO()
                Image.frombytes("L", mark[:2], picture.samples).save(photo, "JPEG", qtables=[fineness], optimize=True)
            except Exception:   # a kind of JPEG that Pillow cannot read: the exact pixels are kept
                source = 0
            else:
                self.doc.update_stream(xref, photo.getvalue(), compress=False)
                for name, value in (("Filter", "/DCTDecode"), ("DecodeParms", "null")):
                    self.doc.xref_set_key(xref, name, value)
        if key("ColorSpace")[0] != "null" and not gray:
            self.doc.xref_set_key(xref, "ColorSpace", "/DeviceGray")    # the plain gray that printers lay down in black alone
        if source:
            self.made.setdefault(mark, xref)

    def mend(self, number, done):
        """Put right two things in what MuPDF wrote. A gradient that fills a shape lost where it lies. And a hatch
        that takes its colour from the page kept that colour's numbers but not their meaning, so that it shows
        black in one reader and not at all in another."""
        if number in done:
            return
        done.add(number)
        holder = self.load(number)
        resources = mupdf.pdf_dict_gets(holder, "Resources")
        patterns, hatches = mupdf.pdf_dict_gets(resources, "Pattern"), []
        for i in range(mupdf.pdf_dict_len(patterns)):
            pattern = mupdf.pdf_dict_get_val(patterns, i)
            lies = self.placed.get(mupdf.pdf_to_num(mupdf.pdf_dict_gets(pattern, "Shading")))
            for key in ("Matrix", "ExtGState") if lies else ():
                if mupdf.pdf_dict_gets(self.load(lies), key).m_internal:
                    mupdf.pdf_dict_puts(pattern, key, mupdf.pdf_dict_gets(self.load(lies), key))
            if mupdf.pdf_to_int(mupdf.pdf_dict_gets(pattern, "PaintType")) == 2:
                hatches.append(mupdf.pdf_to_name(mupdf.pdf_dict_get_key(patterns, i)))
                if mupdf.pdf_to_num(pattern) in self.sources:       # MuPDF gave it a colour, which a hatch may not have
                    self.doc.xref_copy(self.sources[mupdf.pdf_to_num(pattern)], mupdf.pdf_to_num(pattern))
            elif mupdf.pdf_is_stream(pattern):
                self.mend(mupdf.pdf_to_num(pattern), done)
        forms = mupdf.pdf_dict_gets(resources, "XObject")
        for i in range(mupdf.pdf_dict_len(forms)):
            if mupdf.pdf_to_name(mupdf.pdf_dict_gets(mupdf.pdf_dict_get_val(forms, i), "Subtype")) == "Form":
                self.mend(mupdf.pdf_to_num(mupdf.pdf_dict_get_val(forms, i)), done)
        if hatches:
            self.hatch(number, holder, resources, hatches)

    def hatch(self, number, holder, resources, hatches):
        spaces = [mupdf.pdf_load_colorspace(space) for space in self.spaces.get(number, [])]

        def gray(found):
            parts = [float(part) for part in found[1].split()]
            given = next((space for space in spaces if mupdf.fz_colorspace_n(space) == len(parts)), None)
            if not given and len(parts) not in (1, 3, 4):
                return found[0]
            paint = found[3].decode()
            return f"/{HATCH} {'cs' if paint == 'scn' else 'CS'} {_gray(parts, given):g} /{found[2].decode()} {paint}".encode()

        used = re.compile(rb"(?<![^\s\[\]<>()])((?:" + NUMBER.encode() + rb")+)/("
                          + b"|".join(re.escape(name.encode()) for name in hatches) + rb")\s+(scn|SCN)(?![^\s\[\]<>()/])")
        drawing = None if self.doc.xref_is_stream(number) else mupdf.pdf_dict_gets(holder, "Contents")
        streams = ([number] if drawing is None else [mupdf.pdf_to_num(drawing)] if mupdf.pdf_is_stream(drawing)
                   else [mupdf.pdf_to_num(mupdf.pdf_array_get(drawing, i)) for i in range(mupdf.pdf_array_len(drawing))])
        for stream in streams:
            written = self.doc.xref_stream(stream) or b""
            if used.sub(gray, written) != written:
                self.doc.update_stream(stream, used.sub(gray, written))
        if not mupdf.pdf_is_dict(mupdf.pdf_dict_gets(resources, "ColorSpace")):
            mupdf.pdf_dict_puts(resources, "ColorSpace", mupdf.pdf_new_dict(self.pdf, 1))
        space = mupdf.pdf_new_array(self.pdf, 2)
        for name in ("Pattern", "DeviceGray"):
            mupdf.pdf_array_push(space, fitz.PDF_NAME(name))
        mupdf.pdf_dict_puts(mupdf.pdf_dict_gets(resources, "ColorSpace"), HATCH, space)

    def run(self, numbers):
        looks = []
        for number in numbers:
            page = self.doc[number]
            self.own(page.xref)
            sheet = self.load(page.xref)
            notes = mupdf.pdf_dict_gets(sheet, "Annots")
            for i in range(mupdf.pdf_array_len(notes)):
                self.plain_colours(mupdf.pdf_array_get(notes, i))
                looks += self.looks(mupdf.pdf_array_get(notes, i))
            mupdf.pdf_dict_dels(sheet, "Thumb")     # the small preview some programs store is in colour too
            for xref in {item[0] for item in page.get_images(full=True)} - self.seen:
                self.remember(xref)
                self.seen.add(xref)
            try:
                page.recolor(1)
            except Exception as error:
                raise ValueError(f"page {number + 1} could not be converted: {error}") from None
            for xref in {item[0] for item in page.get_images(full=True)} - self.seen:
                self.settle(xref)
                self.seen.add(xref)
        if len(numbers) == len(self.doc):
            _plain_text(mupdf.pdf_dict_getp(mupdf.pdf_trailer(self.pdf), "Root/AcroForm"))
        if looks:
            self.convert_looks(sorted(set(looks)))
        self.sources, done = {copy: source for source, copy in self.copies.items()}, set()
        for number in [self.doc.page_xref(number) for number in numbers] + looks:
            self.mend(number, done)


def write(inp, s, out_dir):
    out = os.path.join(out_dir, "grayscale.pdf")
    # With colour profiles MuPDF turns ink that is black alone into a dark gray, which a printer makes out of dots.
    # The plain conversion keeps black black and weighs red, green and blue the way a black and white copy does.
    fitz.TOOLS.set_icc(False)
    try:
        with fitz.open(inp) as doc:
            if not doc.is_pdf:
                raise ValueError("this file is not a PDF")
            if doc.needs_pass:
                raise ValueError("this PDF is password-protected; run document.pdf.decrypt on it first")
            numbers = chosen(s.get("pages", ""), len(doc))
            colourful = sum(shows_colour(doc[number]) for number in numbers)
            signed = doc.get_sigflags() > 0
            _Conversion(doc).run(numbers)
            doc.save(out, garbage=4, deflate=True, no_new_id=True, encryption=fitz.PDF_ENCRYPT_KEEP)
        with fitz.open(out) as made:
            left = [number + 1 for number in numbers if shows_colour(made[number])]
            props = {"format": "pdf", "pages": len(made), "converted": len(numbers), "colour_pages": colourful,
                     "bytes_in": os.path.getsize(inp), "bytes": os.path.getsize(out)}
    finally:
        fitz.TOOLS.set_icc(True)
    notes = []
    if signed:
        notes.append("This PDF was signed. The signature no longer holds, because the pages have changed.")
    if not colourful:
        notes.append("No colour showed on " + ("these pages" if len(numbers) > 1 else "this page") + " to begin with.")
    if left:
        notes.append(f"Colour is still left on page{'s' * (len(left) > 1)} {', '.join(map(str, left[:20]))}"
                     f"{' and more' * (len(left) > 20)}: something there could not be converted.")
    if notes:
        props["warnings"] = notes
    return {"document": {"path": out, "format": "pdf", "props": props}}
