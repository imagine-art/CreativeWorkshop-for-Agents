"""Set pictures and the notes of a shot list into a storyboard."""
import csv
import io
import json
import os
import re
import sys
import tempfile
import zipfile
from collections import Counter

import typst

MOST_BYTES = 400_000_000
MOST_SHOTS = 1000
SHAPES = {"16:9": 16 / 9, "9:16": 9 / 16, "4:3": 4 / 3, "1:1": 1, "4:5": 4 / 5, "1.85:1": 1.85, "2.39:1": 2.39}
# What a column is called in the lists that people already have. Every other column is printed under its own name. When a list
# has several of these, the first one here counts: next to a duration, time is when the shot begins.
KNOWN = {"picture": "picture image file filename panel frame photo", "scene": "scene sc", "shot": "shot no number # nr",
         "seconds": "seconds duration length secs sec time", "action": "action description notes note what"}


class Stop(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.code, self.fix = "document.bad-storyboard", fix


def _natural(name):
    return [(1, int(part), "") if part.isdecimal() else (0, 0, part.lower()) for part in re.split(r"(\d+)", name) if part]


def read_pictures(path, folder):
    """Unpack the pictures in the order of their names. Returns (name in the ZIP, file) pairs, and what was left out."""
    try:
        archive = zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise Stop("the pictures are not a ZIP that can be opened", "put the pictures into a ZIP file") from exc
    found, other = [], []
    with archive:
        entries = [e for e in archive.infolist() if not e.is_dir() and "__MACOSX" not in e.filename
                   and not os.path.basename(e.filename).startswith(".")]
        if sum(e.file_size for e in entries) > MOST_BYTES:
            raise Stop("the pictures are larger than 400 MB in total", "make them smaller first")
        for entry in sorted(entries, key=lambda e: _natural(e.filename)):
            data = archive.read(entry)
            kind = ("jpg" if data[:2] == b"\xff\xd8" else "png" if data[:4] == b"\x89PNG" else "gif" if data[:3] == b"GIF"
                    else "webp" if data[8:12] == b"WEBP" else None)
            if kind is None:
                if re.search(r"\.(jpe?g|png|webp|gif|hei[cf]|tiff?|bmp|avif|psd|svg)$", entry.filename, re.I):
                    raise Stop(f"{entry.filename} is not a JPEG, PNG, WebP or GIF picture", "save it as PNG or JPEG")
                other.append(entry.filename)
                continue
            name = f"picture{len(found):04d}.{kind}"
            with open(os.path.join(folder, name), "wb") as f:
                f.write(data)
            found.append((entry.filename, name))
    if not found:
        raise Stop("the ZIP holds no pictures", "put JPEG, PNG, WebP or GIF pictures into it")
    return found, other


def seconds(text, row):
    """Seconds from 3, 2.5, 2,5, 3s, 3 sec or 1:05. Nothing for an empty cell."""
    if not text:
        return None
    plain = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(?:s|secs?|seconds?)?\.?", text, re.I)
    if plain:
        return float(plain[1].replace(",", "."))
    long = re.fullmatch(r"(\d+):([0-5]\d(?:[.,]\d+)?)", text)
    if long:
        return int(long[1]) * 60 + float(long[2].replace(",", "."))
    raise Stop(f"row {row} of the shot list has the length {text!r}, which cannot be read", "write seconds such as 3 or 2.5, or minutes and seconds such as 1:05")


def read_shots(text):
    """The rows of the shot list as dicts, and the headings in their order. The known headings get their plain names."""
    if not text.strip():
        raise Stop("the shot list is empty", "give a CSV with headings such as scene,shot,picture,action,dialogue,seconds")
    text = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\n")
    first = text.split("\n", 1)[0]
    rows = list(csv.reader(io.StringIO(text), delimiter=max(",;\t", key=re.sub(r'"[^"]*"', "", first).count)))
    heads, known = [cell.strip() for cell in rows[0]], {}
    plain = [re.sub(r"\s*\(.*\)$|[.:]$", "", head).strip().lower() for head in heads]
    for name, words in KNOWN.items():
        found = next((word for word in words.split() if word in plain), None)
        if found:
            known[name] = plain.index(found)
    if not any(re.search(r"\w", head) for head in heads) or not known:
        raise Stop(f"the first row of the shot list has no heading that is known: {', '.join(heads)[:100]}",
                   "begin the CSV with headings such as scene,shot,picture,action,dialogue,seconds")
    names = {n: name for name, n in known.items()}
    columns = [names.get(n, head) for n, head in enumerate(heads)]
    twice = [name for name, count in Counter(name.lower() for name in columns if name).items() if count > 1]
    if twice:
        raise Stop(f"the shot list has two columns called {twice[0]}", "give every column its own heading")
    shots = []
    for number, cells in enumerate(rows[1:], 2):
        cells = [cell.strip() for cell in cells]
        if not any(cells):
            continue
        extra = [n for n, cell in enumerate(cells) if cell and (n >= len(columns) or not columns[n])]
        if extra:
            raise Stop(f"row {number} of the shot list has {cells[extra[0]]!r} in a column without a heading",
                       "give the column a heading, or put text that contains the separator between quotes")
        shot = dict(zip([name for name in columns], cells + [""] * (len(columns) - len(cells))))
        shot.pop("", None)
        shot["row"], shot["length"] = number, seconds(shot.get("seconds", ""), number)
        shots.append(shot)
    if not shots:
        raise Stop("the shot list has headings but no shots", "add a row for each shot")
    if len(shots) > MOST_SHOTS:
        raise Stop(f"the shot list has {len(shots)} shots and a storyboard can have {MOST_SHOTS}", "split the list")
    return shots, [name for name in columns if name]


def match(shots, columns, pictures):
    """Give each shot its picture: by the name in its row, or one after the other when the list names none."""
    if "picture" not in columns or not any(shot["picture"] for shot in shots):
        if len(shots) != len(pictures):
            raise Stop(f"there are {len(pictures)} pictures and {len(shots)} shots, so it is not clear which belong together",
                       "add a column called picture with the file name of each shot, and leave it empty for a shot without one")
        return [file for _, file in pictures], []
    by_name = {}
    for name, file in pictures:
        base = os.path.basename(name).lower()
        for key in {name.lower(), base, os.path.splitext(base)[0]}:
            by_name.setdefault(key, set()).add(file)
    files = []
    for shot in shots:
        asked = shot["picture"].replace("\\", "/")
        fits = by_name.get(asked.lower(), set()) if asked else {None}
        if len(fits) != 1:
            raise Stop(f"row {shot['row']} of the shot list names the picture {asked!r}, and the ZIP has " + ("no such file" if not fits else "several of that name"),
                       "write the file name as it is in the ZIP" + (", with its folder" if fits else ""))
        files.append(next(iter(fits)))
    return files, [name for name, file in pictures if file not in files]


def clock(at):
    """0:07 or 1:02:30, with a fraction only where there is one."""
    at = round(at, 2)
    hours, minutes, rest = int(at // 3600), int(at // 60 % 60), at % 60
    rest = f"{rest:05.2f}".rstrip("0").rstrip(".") if round(rest % 1, 2) % 1 else f"{round(rest):02d}"
    return f"{hours}:{minutes:02d}:{rest}" if hours else f"{minutes}:{rest}"


TEMPLATE = r"""
#let board = json("board.json")
#let accent = rgb(board.accent)
#let quiet = luma(95)
#set document(date: none, title: board.title)
#set text(font: ("Lato",), size: board.size * 1pt, fallback: true)
#set par(leading: 0.5em, spacing: 0.7em)
#set page(
  paper: board.paper, flipped: board.wide, margin: (x: 12mm, top: 19mm, bottom: 12mm), header-ascent: 5mm,
  header: context grid(columns: (1fr, auto), align: (left + bottom, right + bottom),
    text(size: 1.45em, weight: "bold", board.title),
    text(fill: quiet, board.running + if board.running != "" { "   " } + str(counter(page).get().first()) + " / " + str(counter(page).final().first()))))

#let lines(words) = words.split("\n").join(linebreak())
#let ratio = if board.ratio != none { board.ratio } else { none }
#let first = board.shots.find(shot => shot.picture != none)

#let frame(shot, wide, high, shape) = {
  let w = calc.min(wide / 1mm, high / 1mm * shape) * 1mm
  let h = w / shape
  align(center, if shot.picture == none {
    rect(width: w, height: h, stroke: (paint: luma(150), thickness: 0.7pt, dash: "dashed"))
  } else {
    box(width: w, height: h, {
      box(width: w, height: h, clip: true, fill: luma(238), image(shot.picture, width: 100%, height: 100%, fit: board.fit))
      place(top + left, rect(width: w, height: h, stroke: 0.5pt + luma(120)))      // over the picture, so that every side shows
    })
  })
}

#let label(shot) = grid(columns: (1fr, auto), column-gutter: 2mm,
  text(weight: "bold", fill: accent, shot.name), text(fill: quiet, shot.time))

#let notes(shot) = for note in shot.notes {
  block(above: 0.65em, below: 0pt, {
    if note.name != "" { text(size: 0.8em, weight: "bold", fill: quiet, note.name + "  ") }
    lines(note.text)
  })
}

// Keep a shot in one piece, unless it is longer than a page.
#let whole(room, body) = block(width: 100%, breakable: measure(block(width: room.width, body)).height > room.height, body)

#context {
  let shape = if ratio != none { ratio } else if first == none { 16 / 9 } else {
    let size = measure(image(first.picture))
    size.width / size.height
  }
  layout(room => {
    let most = room.height * if shape < 1 { 0.42 } else { 0.62 }       // two rows of upright frames on a page
    if board.layout == "list" {
      let wide = room.width * 0.4
      for shot in board.shots {
        whole((width: room.width, height: room.height), grid(columns: (wide, 1fr), column-gutter: 6mm,
          frame(shot, wide, most, shape), { label(shot); notes(shot) }))
        v(3mm, weak: true)
        line(length: 100%, stroke: 0.4pt + luma(200))
        v(3mm, weak: true)
      }
    } else {
      let gap = 6mm
      let wide = (room.width - gap * (board.columns - 1)) / board.columns
      let rows = board.shots.chunks(board.columns)
      for row in rows {
        let cells = grid(columns: (1fr,) * board.columns, column-gutter: gap,
          ..row.map(shot => { frame(shot, wide, most, shape); v(1.8mm, weak: true); label(shot); notes(shot) }))
        whole(room, cells)
        v(6mm, weak: true)
      }
    }
  })
}
"""


def _opens(file, folder):
    """Whether Typst can place this picture."""
    source = os.path.join(folder, "one.typ")
    with open(source, "w", encoding="utf-8") as f:
        f.write(f'#image("{file}", width: 1cm)')
    try:
        typst.compile(source)
        return True
    except Exception:
        return False


def _titled(word, value):
    """Scene 4 or Shot 12A, but a longer name such as INT. HARBOUR as it is."""
    return f"{word} {value}" if value and len(value) <= 5 and word.lower() not in value.lower() else value


def write(pictures, listed, s, out_dir):
    accent = str(s.get("accent", "#B3261E")).strip()
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", accent):
        raise Stop(f"accent is {accent!r}, which is not a colour", "write it as hex, such as #B3261E")
    fonts = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    if not os.path.isfile(os.path.join(fonts, "Lato-Regular.ttf")):
        raise Stop("the font of the storyboard is not downloaded yet", "run: bin/cw add typst")
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        found, other = read_pictures(pictures, folder)
        notes = [f"{name} in the ZIP is not a picture and was left out" for name in other]
        if listed is None:
            shots, columns, files, unused = [{"length": None} for _ in found], [], [file for _, file in found], []
        else:
            shots, columns = read_shots(listed)
            files, unused = match(shots, columns, found)
        notes += [f"{name} is in no row of the shot list and was left out" for name in unused]
        at, timed, cards = 0.0, [shot["length"] for shot in shots if shot["length"] is not None], []
        complete = len(timed) == len(shots)
        for number, (shot, file) in enumerate(zip(shots, files), 1):
            length = shot["length"]
            scene, name = shot.get("scene", ""), shot.get("shot", "")
            name = _titled("Shot", name or str(number)) if name or not scene else ""
            time = "" if length is None else f"{length:g} s"
            if complete:        # with a gap in the lengths nobody can say when a shot starts
                time, at = f"{clock(at)} to {clock(at + length)}", at + length
            cards.append({"picture": file, "name": ", ".join(part for part in (_titled("Scene", scene), name) if part), "time": time,
                          "notes": [{"name": "" if column == "action" else column[:1].upper() + column[1:], "text": shot[column]}
                                    for column in columns if column not in ("picture", "scene", "shot", "seconds") and shot[column]]})
        total = sum(timed)
        if timed and not complete:
            notes.append(f"{len(shots) - len(timed)} of {len(shots)} shots have no length, so the storyboard shows no running time")
        wide = str(s.get("orientation", "landscape")) == "landscape"
        columns_wanted = int(s.get("columns", 0)) or (3 if wide else 2)
        shape = str(s.get("frame", "auto"))
        board = {"title": str(s.get("title", "Storyboard")).strip() or "Storyboard", "running": f"Running time {clock(total)}" if timed and complete else "",
                 "paper": {"letter": "us-letter"}.get(str(s.get("paper", "a4")), str(s.get("paper", "a4"))), "wide": wide, "accent": accent,
                 "ratio": SHAPES.get(shape), "fit": {"whole": "contain", "fill": "cover"}[str(s.get("picture_fit", "whole"))],
                 "layout": str(s.get("layout", "grid")), "columns": columns_wanted, "size": float(s.get("text_size", 9)), "shots": cards}
        with open(os.path.join(folder, "board.json"), "w", encoding="utf-8") as f:
            json.dump(board, f, ensure_ascii=False)
        source = os.path.join(folder, "board.typ")
        with open(source, "w", encoding="utf-8") as f:
            f.write(TEMPLATE)
        try:
            made = typst.compile(source, font_paths=[fonts])
        except Exception as exc:
            broken = [name for name, file in found if not _opens(file, folder)]
            if not broken:
                raise
            raise Stop(f"{broken[0]} is damaged and cannot be read", "save it again as PNG or JPEG") from exc
    out = os.path.join(out_dir, "storyboard.pdf")
    with open(out, "wb") as f:
        f.write(made)
    return {"document": {"path": out, "format": "pdf", "props": {
        "shots": len(cards), "pictures": sum(card["picture"] is not None for card in cards), "seconds": round(total, 2) if timed and complete else None,
        "notes": notes, "bytes": len(made)}}}
