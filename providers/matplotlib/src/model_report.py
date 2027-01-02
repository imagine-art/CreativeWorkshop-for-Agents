"""Score a classifier from its true and predicted labels, and draw the confusion matrix.

Every square is coloured by its share of its row, so that a rare class can be read as well as a common one. The sums are
those of scikit-learn: a class that was never predicted has a precision of zero and counts in the averages.
"""
import csv
import io
import json
import logging
import os
import re
import sys
import unicodedata
import warnings

import matplotlib
matplotlib.use("svg")
from matplotlib import collections, colors, font_manager, patches, path, pyplot as plt, textpath, transforms  # noqa: E402
import numpy as np  # noqa: E402

from chart import THEMES  # noqa: E402
from table import Stop, _rows, _text  # noqa: E402

TRUE = (("true", "actual", "ytrue", "truth", "groundtruth", "truelabel", "actuallabel", "trueclass", "actualclass", "gold"),
        ("label", "target", "expected", "reference", "class"))           # the second group only if none of the first is there
PREDICTED = (("predicted", "prediction", "predictions", "pred", "preds", "ypred", "predictedlabel", "predictedclass", "predlabel"),
             ("output", "guess", "result"))
MISSING = {"", "nan", "null", "n/a", "na", "#n/a", "<na>"}         # none is not here, because it can be a real class
MOST_CLASSES = 150
SMALLEST = 6                            # letters in pixels that can still be read
BLUES = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
ARABIC = re.compile("[\u0600-\u06ff\u0750-\u077f\ufb50-\ufdff\ufe70-\ufeff]")
NOTHING = {"light": "#f4f4f4", "dark": "#262626"}
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)          # Vazirmatn has no bold letters here, and that is fine


# ---------------------------------------------------------------- reading

def _plain(heading):
    return "".join(c for c in heading.casefold() if c.isalnum())


def _named(head, wanted):
    found = [i for i, name in enumerate(head) if name.casefold() == wanted.strip().casefold()]
    if len(found) != 1:
        raise Stop("setting.invalid", f"there {'are several columns' if found else 'is no column'} called {wanted.strip()!r}",
                   "give the columns different headings" if found else "columns in this table: " + ", ".join(filter(None, head)))
    return found[0]


def _usual(head, groups, taken):
    for names in groups:
        found = [i for i, name in enumerate(head) if i != taken and _plain(name) in names]
        if found:
            return found[0] if len(found) == 1 else None
    return None


def _columns(head, true, predicted):
    """(place of the true labels, place of the predicted labels), None for what cannot be known."""
    a = _named(head, true) if true.strip() else None
    b = _named(head, predicted) if predicted.strip() else None
    if a is not None and a == b:
        raise Stop("setting.invalid", "the true and the predicted labels cannot be the same column", "name two different columns")
    if b is None:
        b = _usual(head, PREDICTED, a)
    if a is None:
        a = _usual(head, TRUE, b)
    if len(head) == 2:
        a, b = (0 if b is None else 1 - b) if a is None else a, (1 if a is None else 1 - a) if b is None else b
    return a, b


def read(table, true="", predicted=""):
    """(true labels, predicted labels, their headings, what was left out). Rows with a missing label are left out."""
    text = _text(table)
    try:
        separator = _rows(text)[1]
    except Stop as stop:
        if stop.code != "table.one-column":
            raise
        raise Stop("table.one-column", "the table needs a column with true labels and one with predicted labels",
                   "use a CSV such as: true,predicted") from None
    rows, lines = [], csv.reader(io.StringIO(text), delimiter=separator)
    for row in lines:
        if len(row) > 1 or any(cell.strip() for cell in row):
            rows.append((lines.line_num, [" ".join(cell.split()) for cell in row]))
    head, body = rows[0][1], rows[1:]
    a, b = _columns(head, true, predicted)
    if a is None or b is None:
        raise Stop("table.which-columns", f"it is not clear which column holds the {'true' if a is None else 'predicted'} labels",
                   "name it with true_column and predicted_column; the columns are: " + ", ".join(filter(None, head)))
    known = true.strip() or predicted.strip() or any(_plain(name) in names for name in head for names in TRUE + PREDICTED)
    if len(head) == 2 and not known:            # the first line may be an example, and losing it would change the scores
        later = {cell for _, row in body for cell in row}
        if any(cell in later for cell in head):
            if not all(cell in later for cell in head):
                raise Stop("table.headings", f"the first line, {head[0]!r} and {head[1]!r}, could be headings or an example", "add a first line: true,predicted")
            head, body = ["True", "Predicted"], rows
    for line, row in body:
        if any(row[len(head):]):
            raise Stop("table.broken-line", f"line {line} has more cells than the first line", "put labels that contain the separator in quotes")
    pairs, missing, words = [], {"rows": 0, "true": 0, "predicted": 0}, set()
    for _, row in body:
        pair = [row[at] if at < len(row) else "" for at in (a, b)]
        gone = [label.casefold() in MISSING for label in pair]
        if any(gone):
            missing["rows"] += 1
            missing["true"] += gone[0]
            missing["predicted"] += gone[1]
            words.update(label for label, lost in zip(pair, gone) if lost)
        else:
            pairs.append(pair)
    if not pairs:
        raise Stop("table.empty", "no line has both a true and a predicted label", "add at least one line with both")
    if all(re.fullmatch(r"-?\d+(\.0+)?", label) for pair in pairs for label in pair):
        pairs = [[label.split(".")[0] for label in pair] for pair in pairs]         # a column with gaps is often saved as 1.0
    missing["written_as"] = sorted(words)
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs], (head[a] or "True", head[b] or "Predicted"), missing


# ---------------------------------------------------------------- scoring

def _order(labels):
    if all(re.fullmatch(r"-?\d+(\.\d+)?", label) for label in labels):
        return sorted(labels, key=lambda label: (float(label), label))
    return sorted(labels, key=lambda label: ([(0, int(part), "") if part.isdecimal() else (1, 0, part) for part in re.split(r"(\d+)", label) if part], label))


def _alike(labels):
    """Labels that are probably one class, written in different ways: Cat and cat, or an Arabic and an Urdu keyboard."""
    groups = {}
    for label in labels:
        key = unicodedata.normalize("NFKC", label).casefold().translate({0x064A: 0x06CC, 0x0649: 0x06CC, 0x0643: 0x06A9, 0x200C: None, 0x200B: None})
        groups.setdefault(key, []).append(label)
    return [group for group in groups.values() if len(group) > 1]


def score(true, predicted):
    labels = _order(set(true) | set(predicted))
    if len(labels) > MOST_CLASSES:
        raise Stop("table.too-many-classes", f"there are {len(labels)} different labels, and at most {MOST_CLASSES} can be drawn",
                   "check that the columns hold classes and not measurements or names of files")
    place = {label: i for i, label in enumerate(labels)}
    counts = np.zeros((len(labels), len(labels)), int)
    np.add.at(counts, ([place[label] for label in true], [place[label] for label in predicted]), 1)
    right, given, guessed = counts.diagonal(), counts.sum(axis=1), counts.sum(axis=0)
    scores = {"precision": right / np.maximum(guessed, 1), "recall": right / np.maximum(given, 1), "f1": 2 * right / (given + guessed)}
    total = int(counts.sum())
    return counts, {
        "accuracy": int(right.sum()) / total, "examples": total, "correct": int(right.sum()),
        "classes": [{"name": label, **{name: float(values[i]) for name, values in scores.items()},
                     "examples": int(given[i]), "predicted": int(guessed[i]), "correct": int(right[i])} for i, label in enumerate(labels)],
        "averages": {"every_class_counts_the_same": {name: float(values.mean()) for name, values in scores.items()},
                     "weighted_by_examples": {name: float((values * given).sum() / total) for name, values in scores.items()}},
        "never_predicted": [label for label, n in zip(labels, guessed) if not n],
        "never_true": [label for label, n in zip(labels, given) if not n],
        "labels_to_check": _alike(labels),
        "matrix": {"rows": "true", "columns": "predicted", "labels": labels, "counts": counts.tolist()}}


# ---------------------------------------------------------------- drawing

class Letters:
    """Gives each text one font that has all its letters, because the letters of an Urdu word only join within one font."""

    def __init__(self, own=None):
        bundled = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "font", "Vazirmatn.ttf")
        self.fonts, self.known, self.own = [], {}, bool(own)
        for file in ([own] if own else []) + [font_manager.findfont("DejaVu Sans"), bundled]:
            try:
                font_manager.fontManager.addfont(file)
                self.fonts.append((font_manager.FontProperties(fname=file).get_name(), set(font_manager.get_font(file).get_charmap())))
            except (OSError, RuntimeError):
                if file != own:
                    raise
                raise Stop("font.unreadable", "this font cannot be used for a picture", "give a TTF or OTF font") from None

    def family(self, text):
        if text not in self.known:
            self.known[text] = self._family(text)
        return self.known[text]

    def _family(self, text):
        needed = {ord(c) for c in text if not unicodedata.category(c).startswith(("C", "Z"))}
        lost = [needed - letters for _, letters in self.fonts]
        if set.intersection(*lost):
            raise Stop("font.missing-letter", f"the font has no {chr(min(set.intersection(*lost)))!r}", "give a font that has this letter as the font input")
        order = list(range(len(lost)))
        if ARABIC.search(text):
            order[self.own:] = order[:self.own - 1:-1] if self.own else order[::-1]           # one look for all Urdu names
        order.sort(key=lambda i: len(lost[i]))
        return [self.fonts[i][0] for i in (order if lost[order[0]] else order[:1])]           # more fonts than needed cost time


def _share(count, total):
    if not total:
        return "\u2013"
    share = 100 * count / total
    text = f"{share:.1f}".removesuffix(".0")
    return "<0.1%" if count and text == "0" else ">99.9%" if count < total and text == "100" else text + "%"


class Matrix:
    def __init__(self, counts, labels, headings, numbers, title, theme, width, font=None):
        self.counts, self.labels, self.headings, self.title = counts, labels, headings, " ".join(title.split())
        self.theme, self.nothing, self.width = THEMES[theme], NOTHING[theme], width
        self.ramp = colors.LinearSegmentedColormap.from_list("blues", BLUES if theme == "light" else BLUES[::-1])
        self.letters, self.size = Letters(font), 9 + width / 180
        totals = counts.sum(axis=1)
        self.shares = counts / np.maximum(totals, 1)[:, None]
        self.texts = [[f"{n:,}" if numbers == "count" else _share(n, total) for n in row] for row, total in zip(counts.tolist(), totals.tolist())]
        plt.rcdefaults()
        plt.rcParams.update({"svg.fonttype": "path", "svg.hashsalt": "chart", "text.parse_math": False, "figure.facecolor": self.theme["paper"]})
        self.figure = plt.figure(figsize=(width / 72, 1), dpi=72)
        self.axes = self.figure.add_axes((0, 0, 1, 1))
        self.axes.axis("off")

    def _wide(self, text, size, **style):
        drawn = self.figure.text(0, 0, text, fontsize=size, family=self.letters.family(text), **style)
        width = drawn.get_window_extent().width
        drawn.remove()
        return width

    def _short(self, text, room, size, **style):
        """Cut out the middle, because the ends are what tells long names apart."""
        keep, cut = len(text), text
        while self._wide(cut, size, **style) > room and keep > 2:
            keep = max(2, min(keep - 1, int(keep * 0.9)))
            cut = text[:-(-keep // 2)].rstrip() + "\u2026" + text[len(text) - keep // 2:].lstrip()
        return cut

    def _write(self, x, y, text, size, colour, **style):
        self.axes.text(x, y, text, fontsize=size, color=colour, family=self.letters.family(text), **style)

    def _repeat(self, shape, places):
        """Draw one shape at every (x, y, colour)."""
        self.axes.add_collection(collections.PathCollection(
            [shape], offsets=[place[:2] for place in places], offset_transform=self.axes.transData, transform=transforms.Affine2D(),
            facecolors=[place[2] for place in places], linewidths=0), autolim=False)

    def _stamp(self, written):
        """Write the numbers. Most squares share a few of them, so each is made once and used wherever it is needed."""
        half = None
        for text, places in written.items():
            font = font_manager.FontProperties(family=self.letters.family(text))
            half = half or textpath.TextPath((0, 0), "0", size=self.numbers, prop=font).get_extents().y1 / 2
            shape = textpath.TextPath((0, 0), text, size=self.numbers, prop=font)
            box = shape.get_extents()
            shape = transforms.Affine2D().translate(-(box.x0 + box.x1) / 2, -half).transform_path(shape)
            self._repeat(shape, places)

    def _layout(self):
        n, size, pad = len(self.labels), self.size, self.size * 1.5
        # names and squares depend on each other: start with the full size and make the letters smaller until a row holds them
        for _ in range(4):
            names = [self._short(name, self.width * 0.25, size) for name in self.labels]
            widths = [self._wide(name, size) for name in names]
            heading = self._wide(self.headings[0], self.size, fontweight="bold") + self.size * 1.3
            side = max(*widths, min(heading, self.width * 0.25)) + self.size * 0.7
            tilted = max(widths) > (self.width - 2 * pad - side) / n - size * 0.6
            steep = tilted and (self.width - 2 * pad - side) / n < 2 * size
            cell = (self.width - 2 * pad - side) / n
            if tilted and not steep:            # slanting names may reach past the last column
                cell = min(cell, *((self.width - pad * 0.5 - pad - side - wide * 0.71 - size * 0.5) / (i + 0.5) for i, wide in enumerate(widths)))
            fits = min(self.size, cell * 0.85)
            if size <= fits * 1.001:
                break
            size = fits
        if size < SMALLEST:
            need = int(np.ceil(self.width * SMALLEST / size / 50) * 50)
            raise Stop("setting.too-small", f"the names of {n} classes cannot be read in a picture {self.width} pixels wide",
                       f"choose a width of about {need}" if need <= 4000 else "put rare classes together")
        above = size * 1.5 if not tilted else max(widths) * (1 if steep else 0.71) + size * 1.2
        return names, size, side, cell, max(min(cell, 7 * self.size), cell / 2), above, tilted, steep

    def draw(self, out):
        names, small, side, cell, tall, above, tilted, steep = self._layout()
        n, size, pad, ink, soft = len(names), self.size, self.size * 1.5, self.theme["ink"], self.theme["soft"]
        left, top = pad + side, pad
        if self.title:
            self._write(pad, top, self._short(self.title, self.width - 2 * pad, size * 1.45, fontweight="bold"), size * 1.45, ink, fontweight="bold", va="top")
            top += size * 2.8
        room = self.width - pad - left
        bold = {"fontweight": "bold", "va": "baseline"}
        down, along = self._short(self.headings[0], self.width * 0.25 - size * 1.3, size, **bold), self._short(self.headings[1], room - size * 1.3, size, **bold)
        top += size                 # the arrows are texts of their own, or an Urdu heading would turn them around
        self._write(left, top, along, size, soft, **bold)
        self._write(left + self._wide(along, size, **bold) + size * 0.3, top, "\u2192", size, soft, **bold)
        top += size * 0.6 + above
        self._write(left - size * 0.7, top - size * 0.5, "\u2193", size, soft, ha="right", **bold)
        self._write(left - size * 1.8, top - size * 0.5, down, size, soft, ha="right", **bold)
        gap, squares, written = min(2, cell * 0.08), [], {}
        paints = self.ramp(self.shares)
        paints[self.counts == 0] = colors.to_rgba(self.nothing)
        self.numbers = min(size * 1.1, size * 1.1 * (cell - gap) * 0.84 / max(self._wide(t, size * 1.1) for t in {t for row in self.texts for t in row}), tall * 0.7)
        shown = bool(self.numbers >= SMALLEST)
        for i, name in enumerate(names):
            self._write(left - size * 0.7, top + (i + 0.5) * tall, name, small, ink, ha="right", va="center_baseline")
            x = left + (i + 0.5) * cell
            if steep:
                self._write(x, top - small * 0.5, name, small, ink, rotation=90, ha="center", va="bottom")
            elif tilted:
                self._write(x - small * 0.2, top - small * 0.4, name, small, ink, rotation=45, ha="left", va="bottom", rotation_mode="anchor")
            else:
                self._write(x, top - small * 0.6, name, small, ink, ha="center", va="baseline")
            for j in range(n):
                place = left + (j + 0.5) * cell, top + (i + 0.5) * tall
                squares.append((*place, paints[i, j]))
                if shown:
                    written.setdefault(self.texts[i][j], []).append((*place, _readable(paints[i, j]) if self.counts[i, j] else soft))
        wide, high = (cell - gap) / 2, (tall - gap) / 2
        self._repeat(path.Path([(-wide, -high), (wide, -high), (wide, high), (-wide, high), (-wide, -high)], closed=True), squares)
        self._stamp(written)
        top += n * tall + size * 1.3
        x, step = left + self._wide("0%", size * 0.85) + size * 0.5, size * 9 / len(BLUES)
        self._write(left, top + size * 0.4, "0%", size * 0.85, soft, va="center_baseline")
        for i in range(len(BLUES)):
            last = i == len(BLUES) - 1
            self.axes.add_patch(patches.Rectangle((x + i * step, top), step + (0 if last else 0.5), size * 0.8, facecolor=self.ramp(i / (len(BLUES) - 1)), linewidth=0))
        self._write(x + size * 9.5, top + size * 0.4, "100% of the row", size * 0.85, soft, va="center_baseline")
        height = int(np.ceil(top + size * 0.8 + pad))
        self.figure.set_size_inches(self.width / 72, height / 72)
        self.axes.set_xlim(0, self.width)
        self.axes.set_ylim(height, 0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.figure.savefig(out, format="svg", metadata={"Title": self.title or "Confusion matrix", "Date": None, "Creator": None})
        plt.close(self.figure)
        return height, shown


def _readable(colour):
    """Black or white, whichever stands out more."""
    red, green, blue = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in colour[:3])
    return "#ffffff" if 0.2126 * red + 0.7152 * green + 0.0722 * blue < 0.179 else "#000000"


def write(table, settings, out_dir, font=None):
    true, predicted, headings, missing = read(table, str(settings.get("true_column", "")), str(settings.get("predicted_column", "")))
    counts, report = score(true, predicted)
    report.update(missing=missing, columns={"true": headings[0], "predicted": headings[1]})
    width = int(settings.get("width", 960))
    picture, data = os.path.join(out_dir, "confusion-matrix.svg"), os.path.join(out_dir, "report.json")
    height, shown = Matrix(counts, report["matrix"]["labels"], headings, settings.get("numbers", "count"), str(settings.get("title", "")),
                           settings.get("theme", "light"), width, font).draw(picture)
    with open(picture, encoding="utf-8") as f:
        svg = f.read()
    # One unit of the drawing is one pixel, and not one point.
    svg = re.sub(r'(<svg [^>]*?)width="[\d.]+pt" height="[\d.]+pt"', rf'\1width="{width}" height="{height}"', svg, count=1)
    with open(picture, "w", encoding="utf-8", newline="\n") as f:
        f.write(svg)
    with open(data, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    props = {"accuracy": round(report["accuracy"], 4), "examples": report["examples"], "classes": len(counts), "left_out": missing["rows"]}
    for name in ("never_predicted", "labels_to_check"):
        if report[name]:
            props[name] = report[name]
    return {"vector": {"path": picture, "format": "svg", "props": {"width": width, "height": height, "numbers_shown": shown}},
            "report": {"path": data, "format": "json", "props": props}}
