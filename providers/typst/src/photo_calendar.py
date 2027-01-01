"""Set photos and the days of a year into a calendar, one page for each month."""
import calendar
import csv
import datetime
import io
import os
import re
import tempfile
import zipfile

import typst

PAPERS = {"a4": (210, 297), "a3": (297, 420), "a5": (148, 210), "letter": (215.9, 279.4), "square": (210, 210)}
MOST_BYTES = 400_000_000
# A day with its events. If they need more than its box, the calendar stops and names the day. The box itself hides nothing.
# For a word that is too wide, Typst reports just the width it was offered, so a text as wide as the whole box does not fit.
DAY = """#let day(date, body) = box(width: 100%, height: 100%, inset: (top: 0.8mm, x: 0.6mm, bottom: 0.3mm), align(center + top, layout(room => {
  let whole = room.width + 1.2mm
  if measure(width: whole, body).width >= whole or measure(width: room.width, body).height > room.height { panic("does-not-fit " + date) }
  body
})))"""
# Months, weekdays from Monday on, and the day a week begins with (0 is Monday).
WORDS = {
    "en": ("January February March April May June July August September October November December", "Mon Tue Wed Thu Fri Sat Sun", 6),
    "de": ("Januar Februar März April Mai Juni Juli August September Oktober November Dezember", "Mo Di Mi Do Fr Sa So", 0),
    "fr": ("janvier février mars avril mai juin juillet août septembre octobre novembre décembre", "lun mar mer jeu ven sam dim", 0),
    "es": ("enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre", "lun mar mié jue vie sáb dom", 0),
    "it": ("gennaio febbraio marzo aprile maggio giugno luglio agosto settembre ottobre novembre dicembre", "lun mar mer gio ven sab dom", 0),
    "pt": ("janeiro fevereiro março abril maio junho julho agosto setembro outubro novembro dezembro", "seg ter qua qui sex sáb dom", 6),
    "nl": ("januari februari maart april mei juni juli augustus september oktober november december", "ma di wo do vr za zo", 0),
    "tr": ("Ocak Şubat Mart Nisan Mayıs Haziran Temmuz Ağustos Eylül Ekim Kasım Aralık", "Pzt Sal Çar Per Cum Cmt Paz", 0),
    "pl": ("styczeń luty marzec kwiecień maj czerwiec lipiec sierpień wrzesień październik listopad grudzień", "pon wt śr czw pt sob ndz", 0),
}


def _photos(path, folder):
    """The pictures of a ZIP in the order of their names, 2 before 10, as files that can be placed."""
    found = []
    with zipfile.ZipFile(path) as archive:
        entries = [e for e in archive.infolist() if re.search(r"\.(jpe?g|png|webp|gif)$", e.filename, re.I)
                   and "__MACOSX" not in e.filename and not os.path.basename(e.filename).startswith(".")]
        if sum(e.file_size for e in entries) > MOST_BYTES:
            raise ValueError("the photos are larger than 400 MB in total. Make them smaller first")
        entries.sort(key=lambda e: [(1, int(part), "") if part.isdigit() else (0, 0, part.lower()) for part in re.split(r"(\d+)", e.filename) if part])
        for number, entry in enumerate(entries):
            data = archive.read(entry)
            kind = ("jpg" if data[:2] == b"\xff\xd8" else "png" if data[:4] == b"\x89PNG" else "gif" if data[:3] == b"GIF"
                    else "webp" if data[8:12] == b"WEBP" else None)
            if kind is None:
                raise ValueError(f"{entry.filename} is not a JPEG, PNG, WebP or GIF picture")
            name = f"photo{number:03d}.{kind}"
            with open(os.path.join(folder, name), "wb") as f:
                f.write(data)
            found.append(name)
    if not found:
        raise ValueError("the ZIP holds no photos")
    return found


def _events(text, year, months):
    """Rows of a date and a name. A date without a year, or a birthday with the year of birth, returns every year."""
    found = {}
    if not text.strip():
        return found
    text = text.replace("\r\n", "\n").replace("\r", "\n")       # Excel can save a CSV with the line ends of old Macs
    mark = max(",;\t", key=text.split("\n", 1)[0].count)
    for number, row in enumerate(csv.reader(io.StringIO(text), delimiter=mark), 1):
        cells = [cell.strip() for cell in row]
        if not any(cells):
            continue
        match = re.fullmatch(r"(?:(\d{4})-)?(\d{1,2})-(\d{1,2})", cells[0])
        if not match:
            if number == 1:
                continue                # the headings
            raise ValueError(f"row {number} of the events begins with {cells[0]!r}. Write dates as 2027-03-31, or 03-31 for every year")
        born, month, day = match[1] and int(match[1]), int(match[2]), int(match[3])
        name = cells[1] if len(cells) > 1 else ""
        yearly = born is None or len(cells) > 2 and cells[2].lower() in ("yearly", "birthday", "every year", "yes")
        for y, m in months:
            if m != month or not (yearly or born == y):
                continue
            try:
                occurrence = datetime.date(y, month, day).day
            except ValueError:
                if not yearly or (month, day) != (2, 29):
                    raise ValueError(f"row {number} of the events has a date that does not exist: {cells[0]}") from None
                occurrence = 28         # keep the original day for the next leap year
            age = f" ({y - born})" if born and len(cells) > 2 and cells[2].lower() == "birthday" and y > born else ""
            found.setdefault((y, m, occurrence), []).append(name + age)
    return found


def _quoted(text):
    """Any words as a string that the typesetter prints as they are."""
    return '"' + str(text).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'


def write(photos, events, s, out_dir, undated):
    language = str(s.get("language", "en"))
    names, days, begins = WORDS[language]
    names, days = names.split(), days.split()
    begins = {"auto": begins, "monday": 0, "sunday": 6, "saturday": 5}[str(s.get("week_starts", "auto"))]
    year, month, count = int(s.get("year", 0)) or datetime.date.today().year + 1, int(s.get("first_month", 1)), int(s.get("months", 12))
    months = [((year * 12 + month - 1 + n) // 12, (month - 1 + n) % 12 + 1) for n in range(count)]
    if months[-1][0] > 9998:
        raise ValueError("choose an earlier start so the calendar ends by December 9998")
    marked, weeks = _events(events, year, months), bool(s.get("week_numbers", False))
    width, height = PAPERS[str(s.get("paper", "a4"))]
    if str(s.get("orientation", "portrait")) == "landscape":
        width, height = height, width
    accent = str(s.get("accent", "#b3261e"))
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", accent):
        raise ValueError("accent must be a colour such as #b3261e")
    # Typst gets the margin with two decimals. Measure with the same number, or a Letter page is 0.01 mm too full and spills over.
    margin, base = round(min(width, height) * 0.05, 2), min(width, height) / 210
    beside = width > height * 1.2           # on wide paper the days stand next to the photo
    out = os.path.join(out_dir, "calendar.pdf")
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        files = _photos(photos, folder)
        cover = bool(s.get("cover", False))
        fit = _quoted({"fill": "cover", "whole": "contain"}[str(s.get("photo_fit", "fill"))])
        space = (width - 2 * margin, height - 2 * margin)
        area = (space[0] * 0.55, space[1]) if beside else (space[0], space[1] * 0.56)
        rest = (space[0] - area[0] - margin, space[1]) if beside else (space[0], space[1] - area[1] - margin * 0.6)
        parts = [undated, f"#set page(width: {width:g}mm, height: {height:g}mm, margin: {margin:.2f}mm)",
                 f'#set text(lang: "{language}", size: {11 * base:.2f}pt, fallback: true)', "#set par(leading: 0.35em)", DAY]

        def picture(name, size):
            return f"box(width: {size[0]:.2f}mm, height: {size[1]:.2f}mm, clip: true, image({_quoted(name)}, width: 100%, height: 100%, fit: {fit}))"

        pages = []
        if cover:
            title = str(s.get("title", "")).strip() or (str(months[0][0]) if months[0][0] == months[-1][0] else f"{months[0][0]} / {months[-1][0]}")
            pages.append(f"#{picture(files[0], (space[0], space[1] * 0.82))}\n#v(1fr)\n#align(center, text(size: {44 * base:.2f}pt, weight: \"bold\", {_quoted(title)}))\n#v(1fr)")
        pictures = files[1:] if cover and len(files) > 1 else files
        for number, (y, m) in enumerate(months):
            grid = calendar.Calendar(begins).monthdatescalendar(y, m)
            head = 10 * base
            row = (rest[1] - head * 2.2) / 6            # six weeks at most, so every month has the same rows
            cells = [f"grid.cell(align: center + horizon, text(size: {9 * base:.2f}pt, fill: {'rgb(' + _quoted(accent) + ')' if (begins + n) % 7 == 6 else 'luma(90)'}, "
                     f"{_quoted(days[(begins + n) % 7])}))" for n in range(7)]
            if weeks:
                cells.insert(0, "[]")
            for week in grid:
                if weeks:
                    # The number belongs to the week's Thursday, whatever day the week begins with.
                    thursday = next(day for day in week if day.weekday() == 3)
                    cells.append(f"align(center + top, pad(top: 1mm, text(size: {7 * base:.2f}pt, fill: luma(140), {_quoted(thursday.isocalendar()[1])})))")
                for day in week:
                    if day.month != m:
                        cells.append("[]")
                        continue
                    colour = f"rgb({_quoted(accent)})" if day.weekday() == 6 else "luma(20)"
                    notes = marked.get((day.year, day.month, day.day), [])
                    lines = "".join(f"#linebreak()#text(size: {6.5 * base:.2f}pt, fill: rgb({_quoted(accent)}), {_quoted(note)})" for note in notes)
                    cells.append(f'day("{day}")[#text(size: {15 * base:.2f}pt, fill: {colour}, {_quoted(day.day)}){lines}]')
            columns = "(7mm, " + "1fr, " * 7 + ")" if weeks else "(" + "1fr, " * 7 + ")"
            table = (f"block(width: {rest[0]:.2f}mm, height: {rest[1]:.2f}mm)[#text(size: {22 * base:.2f}pt, weight: \"bold\", {_quoted(names[m - 1] + ' ' + str(y))})\n"
                     f"#v(-0.4em)\n#grid(columns: {columns}, rows: ({head * 0.6:.2f}mm, ) + ({row:.2f}mm, ) * {len(grid)}, "
                     f"stroke: (x, y) => if y > 0 {{ (top: 0.3pt + luma(190)) }}, {', '.join(cells)})]")
            image = picture(pictures[number % len(pictures)], area)
            pages.append(f"#grid(columns: ({area[0]:.2f}mm, {rest[0]:.2f}mm), column-gutter: {margin:.2f}mm, {image}, {table})" if beside
                         else f"#{image}\n#v({margin * 0.6:.2f}mm, weak: true)\n#{table}")
        source = os.path.join(folder, "calendar.typ")
        with open(source, "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(parts) + "\n" + "\n#pagebreak()\n".join(pages) + "\n")
        try:
            made = typst.compile(source)
        except typst.TypstError as exc:
            full = re.search(r"does-not-fit ([\d-]+)", str(exc))
            if not full:
                raise
            raise ValueError(f"the events on {full[1]} do not fit into the space for one day. Use shorter names, "
                             "or write some in one row, such as Dan and Eve") from None
    with open(out, "wb") as f:
        f.write(made)
    return {"document": {"path": out, "format": "pdf", "props": {
        "pages": len(months) + cover, "first": f"{months[0][0]}-{months[0][1]:02d}", "last": f"{months[-1][0]}-{months[-1][1]:02d}",
        "photos": len(files), "events": sum(map(len, marked.values())), "bytes": len(made)}}}
