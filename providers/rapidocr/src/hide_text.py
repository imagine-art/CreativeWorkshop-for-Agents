"""Find emails and phone, ID card, bank card and bank account numbers in a screenshot and cover them in solid black.

Nothing here may put the text it finds into a message, an error or the result: only how many there were.
"""
import os
import re

import numpy as np
from PIL import Image, ImageOps

KINDS = ("emails", "bank_accounts", "id_numbers", "phones", "cards")
NAMES = {"emails": ("email", "emails"), "phones": ("phone number", "phone numbers"),
         "id_numbers": ("ID number", "ID numbers"), "cards": ("card number", "card numbers"),
         "bank_accounts": ("bank account number", "bank account numbers")}
STRIP, OVERLAP = 1000, 300      # pixels. The reader shrinks tall pictures, so they are read in parts that overlap
SMALL = 30                      # lines lower than this are read a second time at double size
CHECKS = 4

# What may stand between two digits of one number. A number can continue on the next line once.
_GAP = r"[ .()\u2010-\u2015-]{0,3}(?:\n ?)?"


_ENDING = r"\.(?:com|net|org|edu|gov|info|co|io|me|app|dev|pk|uk|in|ae|us|ca|au|de|fr)\b(?:\.[\w-]+)*"


def _digits(pattern):
    """~ is a gap. The new line may also fall inside a group of digits."""
    inside = re.sub(r"\\d\{(\d)(?:,(\d))?\}", lambda m: r"\d(?:\n?\d){%s}" % ",".join(str(int(n) - 1) for n in m.groups() if n), pattern)
    return re.compile(inside.replace("~", _GAP))


_PATTERNS = {
    "emails": [
        # A long address can start on the line above. Only a word with a dot or a dash in it is taken for
        # its first part, and not a date or a phone number.
        re.compile(r"(?<![\w.%+@-])(?=[^\s@]*[^\W\d_])(?![^\s@]*[\d-]{7})[\w%+-]+(?:[._+-][\w%+-]*)+\n[\w.%+-]+@[\w-]+(?:\.[\w-]+)+"),
        re.compile(r"[\w.%+-]+\s?[\[({]\s?at\s?[\])}]\s?[\w-]+(?:\s?(?:[\[({]\s?dot\s?[\])}]|\.)\s?[\w-]+)+", re.IGNORECASE),
        re.compile(r"[\w.%+-]+ at [\w-]+(?: dot [\w-]+)+", re.IGNORECASE),
        re.compile(r"[\w.%+-]+\n?@\s?[\w-]+(?:\n[\w-]+)?(?:\s?\.\s?|,)[^\W\d][\w-]+(?:\.[\w-]+)*"),
        re.compile(r"[\w.%+-]+ @ [\w-]+(?:\.[\w-]+)+"),
        re.compile(r"[\w.%+-]+ @[\w-]+" + _ENDING),               # not a user name in a chat, such as @sana.k
        re.compile(r"[\w.%+-]+@[\w-]*(?:\.{2,}|\u2026)"),         # cut short by the app
        re.compile(r"[a-z0-9._%+-]*[a-z0-9](?:[GQ\u00a9\u00ae]|\(a\))[a-z0-9-]+" + _ENDING),        # a blurry @
    ],
    "bank_accounts": [          # IBAN
        _digits(r"PK~\d\d~[A-Z0-9]{4}(?:~\d){13,16}(?!\d)"),
        re.compile(r"(?<![^\W_])(?=(?:[A-Z\s]*\d){10})[A-Z]{2}\d\d(?:[ -]?\n?[A-Z0-9]{4}){2,7}(?:[ -]?\n?[A-Z0-9]{1,3})?(?![^\W_])"),
    ],
    "id_numbers": [
        re.compile(r"\d{5}-\d{7}-\d"),
        _digits(r"(?<!\d)[1-7]\d{4}~\d{7}~\d(?!\d)"),
    ],
    "phones": [
        re.compile(r"03\d\d-\d{7}"),
        _digits(r"(?<!\d)(?:(?:(?:\+|00)~)?92~(?:0~)?|0~)3(?:~\d){9}(?!\d)"),                      # Pakistani mobile
        re.compile(r"(?<!\d)3\d\d[ -]\d{7}(?!\d)"),
        _digits(r"(?:\+|(?<!\d)00)~[1-9](?:~\d){6,14}(?!\d)"),                                     # any other country
        _digits(r"(?<!\d)(?!\d\d[-. ]\d\d[-. ](?:19|20)\d\d)(?!0\.)0[1-9](?:~\d){8,9}(?!\d)"),     # but not a date
        re.compile(r"(?<!\d)(?:\(\d{3}\) ?|[2-9]\d\d[-.])\d{3}[-. ]\d{4}(?!\d)"),
        re.compile(r"(?<!\d)[6-9]\d{4}[ -]\d{5}(?!\d)"),
        re.compile(r"(?<!\d)(?:111[ -]\d{3}[ -]\d{3}|0[89]00[ -]?\d{5})(?!\d)"),                   # company numbers
    ],
    # The check digit is not used: one misread digit would leave a real card number in sight.
    "cards": [
        _digits(r"(?<!\d)(?=[3-6]|2[2-7])\d{4}(?:~\d{3,5}){2}~\d{3,4}(?!\d)"),
        _digits(r"(?<!\d)3\d{3}~\d{6}~\d{4,5}(?!\d)"),
    ],
}
_LOOKALIKE = str.maketrans("OoQlI|", "000111")


def find(text):
    """Every private detail in the text, as (kind, start, end)."""
    text = "".join(str(int(c)) if c.isdecimal() else c for c in text)       # full-width and Arabic digits too
    text = re.sub(r"(?<=\d)0(?=r(?:\b|[ +\d]))", "o", text)                 # "0300-1234567 or" is often read as "0r"
    text = re.sub(r"(?<=\d)[OoQlI|]+(?=[ -]?\d)", lambda m: m[0].translate(_LOOKALIKE), text)
    # The minutes of a clock followed by a date can look like an international prefix.
    text = re.sub(r"(?<=\d:)00(?=[ \n]*(?:19|20)\d\d-\d\d-\d\d\b)", "xx", text)
    found = []
    for kind in KINDS:
        # Check both patterns on the complete number. A phone can be a suffix of a card.
        if kind == "phones":
            numbers = text
        elif kind == "cards":
            text = numbers
        for pattern in _PATTERNS[kind]:
            for match in pattern.finditer(text):
                found.append((kind, *match.span()))
            text = pattern.sub(lambda m: re.sub(r"[^\n]", "\0", m[0]), text)
    cards = [(left, right) for kind, left, right in found if kind == "cards"]
    return [(kind, start, end) for kind, start, end in found
            if kind != "phones" or not any(left <= start and end <= right for left, right in cards)]


class _Line:
    """Letters in reading order, each with its box (left, top, right, bottom), or None for a space that was added."""

    def __init__(self, text, boxes, box, height):
        self.text, self.boxes, self.box, self.height = text, boxes, box, height

    def joined(self, other, between):
        box = (min(self.box[0], other.box[0]), min(self.box[1], other.box[1]),
               max(self.box[2], other.box[2]), max(self.box[3], other.box[3]))
        return _Line(self.text + between + other.text, [*self.boxes, None, *other.boxes], box, max(self.height, other.height))


def _bounds(points):
    points = np.asarray(points, dtype=float)
    return (*points.min(axis=0), *points.max(axis=0))


def _is_turned(engine, picture, corners):
    """The reader turns sideways and upside-down lines by itself, but then gives the places of the letters mirrored."""
    across, down = corners[1] - corners[0], corners[3] - corners[0]
    if np.hypot(*down) > 1.2 * np.hypot(*across):
        return True
    _, [(label, _score)], _ = engine.text_cls(engine.get_crop_img_list(picture, [corners.astype(np.float32)]))
    return label == "180"


def _read(engine, rgb, scale):
    """The lines of each part of the picture, in the coordinates of the picture."""
    height, width = rgb.shape[:2]
    tops = list(range(0, max(1, height - STRIP), STRIP - OVERLAP))
    if height > STRIP:
        tops.append(height - STRIP)
    for top in dict.fromkeys(tops):
        part = rgb[top:top + STRIP]
        size = (max(1, round(width * scale)), max(1, round(part.shape[0] * scale)))
        if scale != 1:
            part = np.asarray(Image.fromarray(part).resize(size, Image.Resampling.LANCZOS))
        # A margin helps with text at the edge, and keeps a very narrow picture from being enlarged without end.
        side = 24 + max(0, (size[1] // 4 - size[0]) // 2)
        paper = np.median(part.reshape(-1, 3), axis=0).astype(np.uint8)
        framed = np.empty((size[1] + 48, size[0] + 2 * side, 3), np.uint8)
        framed[:] = paper
        framed[24:24 + size[1], side:side + size[0]] = part
        framed = framed[..., ::-1].copy()
        result, _ = engine(framed, return_word_box=True, text_score=0.3)
        lines = []
        for corners, text, _score, letters, *_ in result or []:
            place = lambda points: _bounds((np.asarray(points, dtype=float) - (side, 24)) / scale + (0, top))  # noqa: E731
            corners = np.asarray(corners, dtype=float)
            box = place(corners)
            line_height = min(np.hypot(*(corners[1] - corners[0])), np.hypot(*(corners[3] - corners[0]))) / scale
            cut = top > 0 and box[1] < top + 2 or top + STRIP < height and box[3] > top + STRIP - 2
            if cut and line_height < OVERLAP / 2:
                continue            # the part above or below shows the whole line
            whole = len(letters) != len(text) or any(find(text)) and _is_turned(engine, framed, corners)
            lines.append(_Line(text, [box] * len(text) if whole else [place(letter) for letter in letters], box, line_height))
        yield lines


def _rows(lines):
    """Join pieces that stand close together on one row."""
    rows = []
    for line in sorted(lines, key=lambda line: line.box[0]):
        for i, row in enumerate(rows):
            shared = min(row.box[3], line.box[3]) - max(row.box[1], line.box[1])
            gap = line.box[0] - row.box[2]
            if shared > 0.6 * min(row.height, line.height) and -0.5 * line.height < gap < line.height:
                rows[i] = row.joined(line, " ")
                break
        else:
            rows.append(line)
    return rows


def _matches(lines):
    """Every private detail as (kind, [(areas, whole line, line height), ...]), with one entry for each line it is on."""
    rows = _rows(lines)
    for row in rows:
        for kind, start, end in find(row.text):
            yield kind, [_area(row, start, end)]
    for row in rows:
        for below in rows:
            gap = below.box[1] - row.box[3]
            low, high = sorted((row.height, below.height))
            if (below is not row and -0.4 * low < gap < 1.5 * low and high < 1.7 * low
                    and min(row.box[2], below.box[2]) > max(row.box[0], below.box[0])):
                split = len(row.text)
                for kind, start, end in find(f"{row.text}\n{below.text}"):
                    # Less than three digits before the break are more likely the end of a time or a price.
                    if start < split < end - 1 and (kind == "emails" or sum(c.isdigit() for c in row.text[start:]) > 2):
                        yield kind, [_area(row, start, split), _area(below, 0, end - split - 1)]


def _area(line, start, end):
    """Two letters at a time, so that nothing between them stays in sight and a tilted line does not take a large box."""
    boxes = [box for box in line.boxes[start:end] if box]
    return [_bounds([a[:2], a[2:], b[:2], b[2:]]) for a, b in zip(boxes, boxes[1:] or boxes)], line.box, line.height


def _overlap(a, b):
    """How much of the smaller area lies in the other one, from 0 to 1."""
    width, height = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0
    return width * height / max(1e-6, min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1])))


class _Covers:
    def __init__(self, shape):
        self.mask = np.zeros(shape, bool)
        self.found = []         # (kind, areas) of every detail, once each

    def add(self, kind, places, whole):
        for areas, line, height in places:
            across, down = 0.35 * height, 0.16 * height
            for left, top, right, bottom in [line] if whole else areas:
                self.mask[max(0, int(top - down)):max(0, int(np.ceil(bottom + down))),
                          max(0, int(left - across)):max(0, int(np.ceil(right + across)))] = True
        areas = [area for areas, _, _ in places for area in areas]
        same = [entry for entry in self.found if any(_overlap(a, b) > 0.5 for a in areas for b in entry[1])]
        # The longest match says what it is: the second half of a bank account number can look like a phone number.
        if all(len(areas) > len(known) for _, known in same):
            self.found = [entry for entry in self.found if entry not in same] + [(kind, areas)]


def _views(rgb, alpha):
    """What a person can see. Text in a see-through picture may only show on a light or on a dark page."""
    if alpha is None or alpha.min() == 255:
        return [rgb]
    share = alpha[..., None] / 255
    return [np.rint(rgb * share + page * (1 - share)).astype(np.uint8) for page in (255, 0)]


def _load(path, from_32bit):
    with Image.open(path) as picture:
        if getattr(picture, "n_frames", 1) > 1 and picture.format != "MPO":
            raise ValueError("this file holds several pictures, such as an animation or a scan with pages. "
                             "Save the one to cover as a PNG first")
        icc = picture.info.get("icc_profile")
        picture = ImageOps.exif_transpose(picture)
        if picture.mode in ("I", "F"):
            picture = from_32bit(picture)
        if picture.mode.startswith("I;16"):
            picture = Image.fromarray((np.asarray(picture) >> 8).astype(np.uint8))
        if picture.mode not in ("RGB", "RGBA"):
            icc = icc if picture.mode == "P" else None      # a profile for gray or for ink does not fit RGB
            clear = picture.mode in ("LA", "PA", "La", "RGBa") or "transparency" in picture.info
            picture = picture.convert("RGBA" if clear else "RGB")
        elif "transparency" in picture.info:
            picture = picture.convert("RGBA")
        pixels = np.array(picture)
    return pixels[..., :3].copy(), pixels[..., 3].copy() if pixels.shape[2] == 4 else None, icc


def hide(path, settings, out_dir, engine, from_32bit):
    rgb, alpha, icc = _load(path, from_32bit)
    chosen = [kind for kind in KINDS if settings.get(kind, True)]
    if not chosen:
        raise ValueError("every kind of detail is switched off, so there is nothing to look for. Switch on at least one")
    if alpha is not None:
        rgb[alpha == 0] = 0         # the file still stores what stood in the parts that are see-through now
    covers = _Covers(rgb.shape[:2])

    def look(scale, whole=False):
        new = 0
        for view in _views(rgb, alpha):
            for lines in _read(engine, view, scale):
                heights.extend(line.height for line in lines)
                for kind, places in _matches(lines):
                    if kind in chosen:
                        covers.add(kind, places, whole)
                        new += 1
        rgb[covers.mask] = 0
        if alpha is not None:
            alpha[covers.mask] = 255
        return new

    heights = []
    look(1)
    small = not heights or min(heights) < SMALL
    if small:
        look(2)
    # Read the covered picture again, at another size so that it can also notice what was missed.
    # What is still found then was covered in the wrong place, as in a picture that is upside down.
    for attempt in range(CHECKS):
        if not look(1.5 if small else 0.75, whole=attempt > 0):
            break
    else:
        raise ValueError("some private text could still be read after covering it, so no picture was written")

    result = rgb if alpha is None else np.dstack([rgb, alpha])
    out = os.path.join(out_dir, "hidden.png")
    Image.fromarray(result).save(out, icc_profile=icc)      # only the picture and its colours: no small copy, no location
    hidden = {kind: sum(known == kind for known, _ in covers.found) for kind in NAMES}
    return {"path": out, "format": "png", "props": {
        "width": rgb.shape[1], "height": rgb.shape[0], "hidden": hidden, "warnings": [_report(hidden)]}}


def _report(hidden):
    parts = [f"{count} {NAMES[kind][count != 1]}" for kind, count in hidden.items() if count]
    if not parts:
        return ("found nothing to hide, so the picture looks the same. "
                "Private text can be missed: check the picture yourself before you share it")
    listed = " and ".join([", ".join(parts[:-1]), parts[-1]] if len(parts) > 1 else parts)
    return f"hid {listed}. Private text can be missed: check the picture yourself before you share it"
