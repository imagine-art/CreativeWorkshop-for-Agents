"""Weave the frames of a film into one picture that moves when a striped see-through sheet slides over it."""
import io
import os
import re
import zipfile

import fitz
from PIL import Image, ImageOps

MM = 72 / 25.4
EDGE = 8                    # millimetres that most printers leave white
NOTE = 8                    # room under the picture for a line of text
FINE = 4                    # dots across one stripe, so that every stripe begins on a whole dot
DOTS = 300 / 25.4           # dots for each millimetre from top to bottom
MOST_BYTES = 400 * 1024 * 1024


def _names(archive):
    """The pictures of a ZIP in the order of their names, 2 before 10."""
    entries = [e for e in archive.infolist() if re.search(r"\.(jpe?g|png|webp)$", e.filename, re.I)
               and "__MACOSX" not in e.filename and not os.path.basename(e.filename).startswith(".")]
    if sum(e.file_size for e in entries) > MOST_BYTES:
        raise ValueError("the pictures are larger than 400 MB in total. Make them smaller first")
    return sorted(entries, key=lambda e: [(1, int(part), "") if part.isdecimal() else (0, 0, part.lower())
                                          for part in re.split(r"(\d+)", e.filename) if part])


def chosen(count, steps, play):
    """Which picture each step shows. With few pictures there are fewer steps, so that none stands still."""
    if play == "back-and-forth":
        steps = min(steps, 2 * (count - 1))
        far = steps // 2
        return [round(min(n, steps - n) * (count - 1) / far) for n in range(steps)]
    steps = min(steps, count)
    # The first picture follows the last one, so the last step stops short of the end.
    return [n * count // steps for n in range(steps)]


def _opened(archive, entry):
    try:
        with archive.open(entry) as f, Image.open(f) as source:
            picture = ImageOps.exif_transpose(source)
            picture.load()
    except (OSError, SyntaxError) as exc:
        raise ValueError(f"{entry.filename} is damaged or not a picture. Extract the frames again as PNG") from exc
    if picture.mode.startswith("I;16"):         # convert() would clip 16-bit grays to white
        picture = picture.convert("I").point(lambda value: (value + 128) / 257).convert("L")
    picture = picture.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", picture.size, "white"), picture).convert("RGB")


def _shaped(picture, like):
    """Cut to the shape of the first picture, so that nothing is stretched."""
    return picture if picture.size == like else ImageOps.fit(picture, like, Image.Resampling.LANCZOS)


def _layout(shape, width, page):
    """The largest picture up to this width, and the paper lying or standing. Lying leaves more room to slide."""
    ways = []
    for wide, high in (sorted(page, reverse=True), sorted(page)):
        fits = min(width, wide - 2 * EDGE, (high - 2 * EDGE - NOTE) * shape[0] / shape[1])
        ways.append((fits, wide, high))
    return max(ways, key=lambda way: round(way[0], 6))


def _gaps(size, steps, step):
    """White where the sheet is clear after it has slid this many stripes to the right."""
    row = Image.new("L", (size[0], 1))
    for x in range(step * FINE, size[0], steps * FINE):
        row.paste(255, (x, 0, x + FINE, 1))
    return row.resize(size, Image.Resampling.NEAREST)


def weave(pictures):
    """One picture whose stripes come from each of the given pictures in turn."""
    woven = Image.new("RGB", pictures[0].size)
    for step, picture in enumerate(pictures):
        woven.paste(picture, (0, 0), _gaps(woven.size, len(pictures), step))
    return woven


def _seen(woven, steps, shape, out):
    """A GIF of what the eye sees through the gaps, one stripe further each time."""
    wide = min(woven.width, 720)
    size = (wide, max(1, round(wide * shape[1] / shape[0])))
    views = []
    for step in range(steps):
        view = Image.new("RGB", woven.size)
        view.paste(woven, (0, 0), _gaps(woven.size, steps, step))
        views.append(view.resize(size, Image.Resampling.BOX))
    views[0].save(out, save_all=True, append_images=views[1:], duration=120, loop=0)
    with Image.open(out) as made:           # equal pictures in a row are stored once
        return {"width": size[0], "height": size[1], "frames": made.n_frames, "format": "gif"}


def write(frames, s, out_dir):
    stripe, play = float(s.get("stripe", 0.5)), str(s.get("play", "loop"))
    paper = [length / MM for length in fitz.paper_size(str(s.get("paper", "a4")))]
    with zipfile.ZipFile(frames) as archive:
        names = _names(archive)
        if len(names) < 2:
            raise ValueError("a moving picture needs a ZIP with at least two JPEG or PNG pictures")
        order = chosen(len(names), int(s.get("steps", 6)), play)
        steps = len(order)
        first = _opened(archive, names[order[0]])
        fits, page_wide, page_high = _layout(first.size, float(s.get("width", 160)), paper)
        columns = int(fits / stripe + 1e-6)
        if columns < 4 * steps:
            raise ValueError(f"a picture {fits:.0f} mm wide has room for only {columns} stripes. Use a finer stripe, fewer steps or a wider picture")
        wide = columns * stripe
        high = wide * first.height / first.width
        size = (columns * FINE, max(1, round(high * DOTS)))
        ready = {number: _shaped(_opened(archive, names[number]), first.size).resize(size, Image.Resampling.LANCZOS) for number in set(order)}
    woven = weave([ready[number] for number in order])
    left, top = (page_wide - wide) / 2, (page_high - NOTE - high) / 2
    out, look = os.path.join(out_dir, "sliding-animation.pdf"), os.path.join(out_dir, "preview.gif")
    data = io.BytesIO()
    woven.save(data, "PNG")
    with fitz.open() as doc:
        for _ in range(2):
            doc.new_page(width=page_wide * MM, height=page_high * MM)
        place = fitz.Rect(left * MM, top * MM, (left + wide) * MM, (top + high) * MM)
        doc[0].insert_image(place, stream=data.getvalue(), keep_proportion=False)
        # The gaps of page 2 lie on the first picture when the sheets are laid edge on edge.
        turn = steps * stripe
        before = int((left - EDGE) / turn + 1e-6)
        bars = doc[1].new_shape()
        from_top, to_bottom = max(EDGE, top - 4), min(page_high - EDGE - NOTE, top + high + 4)
        x = left - before * turn + stripe
        while x < page_wide - EDGE - 1e-6:
            bars.draw_rect(fitz.Rect(x * MM, from_top * MM, min(x + turn - stripe, page_wide - EDGE) * MM, to_bottom * MM))
            x += turn
        bars.finish(color=None, fill=(0, 0, 0))
        bars.commit()
        for page, text in ((doc[0], "Picture: print on paper at 100 %, not fitted to the page."),
                           (doc[1], "Stripes: print on transparent film at 100 %. Lay them on the picture and slide them slowly to the right.")):
            page.insert_text((EDGE * MM, (page_high - EDGE) * MM - 2), text, fontsize=8, color=(0.35,) * 3)
        doc.save(out, garbage=3, deflate=True, no_new_id=True)
    seen = _seen(woven, steps, (wide, high), look)
    return {"document": {"path": out, "format": "pdf", "props": {
                "format": "pdf", "pages": 2, "steps": steps, "pictures_given": len(names), "picture_mm": [round(wide, 1), round(high, 1)],
                "slide_mm": round(turn, 2), "bytes": os.path.getsize(out)}},
            "preview": {"path": look, "format": "gif", "props": seen}}
