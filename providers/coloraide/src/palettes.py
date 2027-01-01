"""Palette files of design apps: Adobe Swatch Exchange, Photoshop swatches, GIMP palettes, CSS variables and JSON.

A palette is a list of entries, in the order of the file. An entry is what our JSON palettes hold for a colour: hex
and rgb, and where they are known name, group, alpha and kind (global or spot). A colour that was not given in RGB
also keeps its own numbers: cmyk in percent of ink, lab (D50, as Adobe has it), or gray in percent of light.

ASE: http://www.selapa.net/swatches/colors/fileformats.php#adobe_ase
ACO: https://www.adobe.com/devnet-apps/photoshop/fileformatashtml/ ("Color swatches file format")
"""
import codecs
import json
import math
import re
import struct

from coloraide import Color

OWN = {"cmyk": 4, "lab": 3, "gray": 1}          # numbers a colour can have besides RGB
KINDS = ("global", "spot", None)                # as ASE counts them; None is an ordinary colour
INK_BOOKS = {3: "Pantone", 4: "Focoltone", 5: "Trumatch", 6: "Toyo", 10: "HKS"}


# ---------------------------------------------------------------- colours

def read_text(path):
    """The text of a file. PowerShell and Notepad also save UTF-16, and older programs Windows-1252."""
    with open(path, "rb") as f:
        return as_text(f.read())


def as_text(data):
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1252", "replace")


def parse_color(text):
    """A colour as people paste it: with spaces around it, or a hex code without its #."""
    text = text.strip()
    bare = re.fullmatch(r"(?:[0-9a-fA-F]{3,4}){1,2}", text)
    return Color("#" + text if bare else text)


def own_color(entry):
    """The colour from its own numbers, exact and maybe outside what a screen shows. None for one that is just RGB."""
    if "cmyk" in entry:         # without the profile of a printer this is only near what comes out of it
        c, m, y, k = (part / 100 for part in entry["cmyk"])
        return Color("srgb", [(1 - ink) * (1 - k) for ink in (c, m, y)])
    if "lab" in entry:
        return Color("lab", entry["lab"])
    if "gray" in entry:
        return Color("srgb", [entry["gray"] / 100] * 3)
    return None


def on_screen(color):
    """The three sRGB channels, 0 to 1, of the nearest colour a screen can show."""
    srgb = color.clone().fit("srgb", method="oklch-chroma").convert("srgb")
    return [max(0.0, min(1.0, float(part))) for part in srgb.coords(nans=False)]


def entry_of(color=None, **known):
    """An entry from a colour, or from a colour's own numbers."""
    entry = {key: value for key, value in known.items() if value not in (None, "")}
    color = own_color(entry) if color is None else color
    rgb = [round(part * 255) for part in on_screen(color)]
    entry = {"hex": "#" + "".join(f"{part:02x}" for part in rgb), "rgb": rgb, **entry}
    alpha = float(color.alpha(nans=False))
    if alpha < 1:
        entry["alpha"] = round(alpha, 4)
    return entry


def _numbers(values, low, high):
    if not all(math.isfinite(value) for value in values):
        raise ValueError("this palette has a colour that is not a number")
    return [round(max(low, min(high, value)), 4) + 0.0 for value in values]


# ---------------------------------------------------------------- reading

def read(path):
    """The entries of any palette file, and notes on what in it could not be read. Its content tells the kind."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] == b"ASEF":
        return "ase", *_read_ase(data)
    if data[4:6] == b"\xe0\xa5" and str(path).lower().endswith((".ase", ".aseprite")):
        raise ValueError("this .ase file is a drawing made in Aseprite, not an Adobe palette; save its palette as GPL there")
    if data[:2] in (b"\0\1", b"\0\2"):
        return "aco", *_read_aco(data)
    text = as_text(data)
    if text.startswith("GIMP Palette"):
        return "gpl", read_gpl(text), []
    if str(path).lower().endswith(".css"):
        return "css", *_read_css(text)
    return "palette", None, []          # JSON, which the adapter reads for all its utilities


def _utf16(data):
    return data.decode("utf-16-be", "replace").split("\0")[0].strip()


def _read_ase(data):
    entries, group, at = [], None, 12
    try:
        blocks, = struct.unpack_from(">I", data, 8)
        for _ in range(blocks):
            if at == len(data):
                break           # some programs count the ends of groups and leave them out
            block, length = struct.unpack_from(">HI", data, at)
            body, at = data[at + 6:at + 6 + length], at + 6 + length
            if len(body) < length:
                raise struct.error
            if block == 0xC002:
                group = None
            if block not in (0xC001, 1):
                continue
            letters, = struct.unpack_from(">H", body)
            name, rest = _utf16(body[2:2 + 2 * letters]), body[2 + 2 * letters:]
            if block == 0xC001:
                group = name
                continue
            model = rest[:4].decode("latin-1").strip().lower()
            count = {"rgb": 3, "cmyk": 4, "lab": 3, "gray": 1}.get(model)
            if not count:
                raise ValueError(f"this palette has a colour of an unknown kind ({model!r})")
            values = struct.unpack_from(f">{count}f", rest, 4)
            kind = struct.unpack_from(">H", rest, 4 + 4 * count)[0] if len(rest) >= 6 + 4 * count else 2
            known = {"name": name, "group": group, "kind": KINDS[kind] if kind < 3 else None}
            if model == "rgb":
                entries.append(entry_of(Color("srgb", _numbers(values, 0, 1)), **known))
            elif model == "lab":
                entries.append(entry_of(lab=_numbers([values[0] * 100], 0, 100) + _numbers(values[1:], -128, 128), **known))
            else:
                percent = _numbers([value * 100 for value in values], 0, 100)
                entries.append(entry_of(**{model: percent if model == "cmyk" else percent[0]}, **known))
    except struct.error:
        raise ValueError("this ASE file is cut off or damaged") from None
    return entries, []


def _read_aco(data):
    """Version 1 has only colours. Version 2 follows it with the same colours and their names."""
    try:
        version, count = struct.unpack_from(">HH", data)
        at, second = 4, 4 + 10 * count
        if version == 1 and data[second:second + 2] == b"\0\2":
            version, count = struct.unpack_from(">HH", data, second)
            at = second + 4
        entries, skipped = [], []
        for _ in range(count):
            space, *values = struct.unpack_from(">H4H", data, at)
            signed = struct.unpack_from(">4h", data, at + 2)
            at, name = at + 10, ""
            if version == 2:
                letters, = struct.unpack_from(">I", data, at)
                if at + 4 + 2 * letters > len(data):
                    raise struct.error
                name, at = _utf16(data[at + 4:at + 4 + 2 * letters]), at + 4 + 2 * letters
            if space == 0:
                entries.append(entry_of(Color("srgb", [value / 65535 for value in values[:3]]), name=name))
            elif space == 1:
                hue, saturation, brightness = (value / 65535 for value in values[:3])
                entries.append(entry_of(Color("hsv", [hue * 360, saturation, brightness]), name=name))
            elif space == 2:        # here 0 is full ink
                entries.append(entry_of(cmyk=_numbers([100 - value / 655.35 for value in values], 0, 100), name=name))
            elif space == 7:
                entries.append(entry_of(lab=_numbers([values[0] / 100], 0, 100) + _numbers([value / 100 for value in signed[1:3]], -128, 127), name=name))
            elif space == 8:
                entries.append(entry_of(gray=_numbers([values[0] / 100], 0, 100)[0], name=name))
            else:
                skipped.append(f"{name or 'a colour without a name'} ({INK_BOOKS.get(space, 'unknown colour system')})")
    except struct.error:
        raise ValueError("this ACO file is cut off or damaged") from None
    return entries, skipped


def read_gpl(text):
    """The palette file of GIMP, Inkscape and Krita: red, green, blue and an optional name on each line."""
    lines = text.splitlines()
    if not lines or not lines[0].startswith("GIMP Palette"):
        return None
    see_through = any(re.match(r"Channels:\s*RGBA\s*$", line) for line in lines[1:6])       # as Aseprite writes
    rows = [re.match(r"\s*(\d+)\s+(\d+)\s+(\d+)" + (r"\s+(\d+)" if see_through else "()") + r"(?:\s+(.*\S))?", line) for line in lines[1:]]
    return [{"rgb": [int(row[n]) for n in (1, 2, 3)], **({"name": row[5]} if row[5] else {}),
             **({"alpha": round(int(row[4]) / 255, 4)} if row[4] and int(row[4]) < 255 else {})} for row in rows if row]


COLOR_FUNCTIONS = r"(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color|color-mix|light-dark)"
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?"
BARE_HSL = re.compile(rf"({NUMBER})(?:deg)?[\s,]+({NUMBER})%[\s,]+{NUMBER}%\s*(?:/\s*{NUMBER}%?)?")
LAYOUT = {"basis", "columns", "gap", "gutter", "height", "indent", "inset", "margin", "offset", "origin", "padding", "position", "radius",
          "rows", "size", "space", "spacing", "translate", "width"}
SPACES = {"lab": "lab", "oklab": "oklab", "lch": "lch", "oklch": "oklch", "hsl": "hsl", "hwb": "hwb", "srgb": "srgb",
          "srgb-linear": "srgb-linear", "display-p3": "display-p3", "xyz": "xyz-d65", "xyz-d65": "xyz-d65", "xyz-d50": "xyz-d50"}


def _read_css(text):
    """Every variable that holds a colour. When a dark theme sets one again, the first value counts."""
    text = re.sub(r"/\*.*?\*/", " ", text, flags=re.DOTALL)
    values, again = {}, []
    for name, value in re.findall(r"(?<![\w-])--([\w-]+)\s*:\s*((?:\"[^\"]*\"|'[^']*'|[^;}\"'])*)", text):
        value = re.sub(r"\s*!important\s*$", "", value).strip()
        if name not in values:
            values[name] = value
        elif values[name] != value:
            again.append(name)
    # What a theme wraps around a variable that holds bare numbers, as in hsl(var(--primary))
    wraps = {}
    for function, name in re.findall(rf"(?<![\w-])({COLOR_FUNCTIONS})\(\s*var\(\s*--([\w-]+)\s*\)", text):
        wraps.setdefault(name, function)
    # Distances look the same: padding can also be 0 5% 10%. So see where a variable is used, and if the file keeps other colours like this.
    lengths = {name for found in re.finditer(rf"(?<![\w-])(?:[a-z][a-z-]*)?(?:{'|'.join(sorted(LAYOUT))})[a-z-]*\s*:([^;{{}}]*)", text)
               for name in re.findall(r"var\(\s*--([\w-]+)", found[1])}
    for _ in range(20):                 # and the variables that those take their value from
        lengths |= {link for name in lengths for link in re.findall(r"var\(\s*--([\w-]+)", values.get(name, ""))}
    numbers = [(name, BARE_HSL.fullmatch(value)) for name, value in values.items()]
    sure = any(found and (float(found[1]) or not float(found[2]) and not _is_length(name, lengths)) for name, found in numbers) or any(wraps.get(name) in ("hsl", "hsla") for name in values)
    entries, unread = [], []
    for name in values:
        color = _css_color(name, values, wraps, lengths, sure)
        if color:
            entries.append(entry_of(color, name=name))
        elif re.match(COLOR_FUNCTIONS + r"\(", values[name]) or BARE_HSL.fullmatch(values[name]) and not _is_length(name, lengths):
            unread.append(f"--{name}: {' '.join(values[name].split())[:60]}")
    found = {entry["name"] for entry in entries}
    return entries, [f"another value of --{name}" for name in again if name in found] + unread


def _is_length(name, lengths):
    """Whether a variable is for distances and not for a colour, by where it is used and by its name."""
    words = set(re.split(r"[-_]", name.lower()))
    return name in lengths or bool(words & LAYOUT) and not words & {"color", "colour"}


def _css_color(name, values, wraps, lengths, sure):
    value = _filled_in(f"var(--{name})", values)
    if value is None:
        return None
    color = _css_value(value)
    if color:
        return color
    # Themes for Tailwind keep only the numbers of a colour, such as 222.2 47.4% 11.2%, to add an opacity later.
    length = _is_length(name, lengths)
    while name not in wraps and (link := re.fullmatch(r"var\(\s*--([\w-]+)\s*\)", values.get(name, ""))):
        name = link[1]          # named after another variable, whose use tells what its numbers mean
    function = wraps.get(name)
    parts = re.split(r"[\s,]+", value.partition("/")[0].strip())
    if not function:
        bare = BARE_HSL.fullmatch(value)
        if bare and float(bare[1]):             # 0 is the only distance without a unit, so any other first number is a hue
            function = "hsl"
        elif length or _is_length(name, lengths):
            return None
        elif bare:
            function = "hsl" if sure or not float(bare[2]) else None
        elif "color" in re.split(r"[-_]", name) and re.fullmatch(r"\d{1,3}(?:(?:\s+|\s*,\s*)\d{1,3}){2}", value) \
                and all(int(part) <= 255 for part in parts):
            function = "rgb"
    return _css_value(f"{function}({value})") if function and len(parts) == 3 else None


def _filled_in(value, values, behind=()):
    """The value with every var(--name, fallback) replaced, or None where one has no value or leads back to itself."""
    while found := re.search(r"(?<![\w-])var\(", value):
        end = _closing(value, found.end())
        if end is None:
            return None
        name, comma, fallback = value[found.end():end].partition(",")
        name = name.strip().removeprefix("--")
        known = name in values and name not in behind
        inner = _filled_in(values[name], values, (*behind, name)) if known else None
        if inner is None and comma:
            inner = _filled_in(fallback.strip(), values, behind)
        if inner is None or len(value) > 5000:
            return None
        value = value[:found.start()] + inner + value[end + 1:]
    return value


def _closing(text, at):
    """Where the bracket closes that opened just before this place."""
    depth = 1
    for index in range(at, len(text)):
        depth += {"(": 1, ")": -1}.get(text[index], 0)
        if not depth:
            return index
    return None


def _parts(text):
    """The text between the commas that are not inside brackets."""
    parts, depth = [""], 0
    for letter in text:
        depth += {"(": 1, ")": -1}.get(letter, 0)
        if letter == "," and not depth:
            parts.append("")
        else:
            parts[-1] += letter
    return [part.strip() for part in parts]


def _css_value(value):
    """The colour a value means by itself, or None."""
    value = value.strip()
    call = re.match(r"(color-mix|light-dark)\(", value)
    if call:
        if _closing(value, call.end()) != len(value) - 1:
            return None
        parts = _parts(value[call.end():-1])
        if call[1] == "light-dark":             # the light theme, as with a variable that is set twice
            return _css_value(parts[0]) if len(parts) == 2 else None
        return _css_mix(parts)
    try:
        return Color(value) if value and Color.match(value, fullmatch=True) else None
    except ValueError:
        return None


def _css_mix(parts):
    """color-mix(in oklab, red 30%, blue): what the two colours leave out of 100% is see-through."""
    way = re.fullmatch(r"in\s+([\w-]+)(?:\s+(shorter|longer|increasing|decreasing)\s+hue)?", parts[0])
    if len(parts) != 3 or not way or way[1] not in SPACES:
        return None
    colors, shares = [], []
    for part in parts[1:]:
        share = re.match(rf"({NUMBER})%\s+", part) or re.search(rf"\s+({NUMBER})%$", part)      # before or after the colour
        colors.append(_css_value(part[:share.start()] + part[share.end():] if share else part))
        shares.append(float(share[1]) if share else None)
    if None in colors or any(share is not None and not 0 <= share <= 100 for share in shares):
        return None
    if shares[0] is None:
        shares[0] = 50 if shares[1] is None else 100 - shares[1]
    if shares[1] is None:
        shares[1] = 100 - shares[0]
    whole = sum(shares)
    if not whole:
        return None
    mixed = colors[0].mix(colors[1], shares[1] / whole, space=SPACES[way[1]], hue=way[2] or "shorter", premultiplied=True,
                          powerless=True)           # white, gray and black have no hue, also when they are written with one
    return mixed.set("alpha", mixed.alpha(nans=False) * min(1, whole / 100))


# ---------------------------------------------------------------- writing
# Each writer returns the content of the file.

def _letters(name, size, limit):
    text = name.replace("\0", " ").encode("utf-16-be", "replace")[:2 * limit].decode("utf-16-be", "ignore") + "\0"
    data = text.encode("utf-16-be")
    return struct.pack(size, len(data) // 2) + data


def write_ase(entries, colors):
    blocks, group = [], None
    block = lambda kind, body=b"": blocks.append(struct.pack(">HI", kind, len(body)) + body)       # noqa: E731
    for entry, color in zip(entries, colors):
        if entry.get("group") != group:
            if group:
                block(0xC002)
            group = entry.get("group")
            if group:
                block(0xC001, _letters(group, ">H", 30000))
        if "cmyk" in entry:
            values = b"CMYK" + struct.pack(">4f", *(part / 100 for part in entry["cmyk"]))
        elif "lab" in entry:
            values = b"LAB " + struct.pack(">3f", entry["lab"][0] / 100, *entry["lab"][1:])
        elif "gray" in entry:
            values = b"Gray" + struct.pack(">f", entry["gray"] / 100)
        else:
            values = b"RGB " + struct.pack(">3f", *on_screen(color))
        block(1, _letters(entry.get("name") or entry["hex"], ">H", 30000) + values + struct.pack(">H", KINDS.index(entry.get("kind"))))
    if group:
        block(0xC002)
    return b"ASEF" + struct.pack(">HHI", 1, 0, len(blocks)) + b"".join(blocks)


def write_aco(entries, colors):
    if len(entries) > 65535:
        raise ValueError("an ACO file holds at most 65535 colours")
    plain, named = b"", b""
    for entry, color in zip(entries, colors):
        if "cmyk" in entry:
            body = struct.pack(">H4H", 2, *(round((100 - part) * 655.35) for part in entry["cmyk"]))
        elif "lab" in entry:
            light, a, b = entry["lab"]
            body = struct.pack(">HH2hH", 7, round(light * 100), *(max(-12800, min(12700, round(part * 100))) for part in (a, b)), 0)
        elif "gray" in entry:
            body = struct.pack(">H4H", 8, round(entry["gray"] * 100), 0, 0, 0)
        else:
            body = struct.pack(">H4H", 0, *(round(part * 65535) for part in on_screen(color)), 0)
        plain += body
        named += body + _letters(entry.get("name") or entry["hex"], ">I", 30000)
    return struct.pack(">HH", 1, len(entries)) + plain + struct.pack(">HH", 2, len(entries)) + named


def write_gpl(entries, title):
    line = lambda text: " ".join(text.split())       # noqa: E731
    rows = ["{:3d} {:3d} {:3d}\t{}".format(*entry["rgb"], line(entry.get("name") or entry["hex"])) for entry in entries]
    return "\n".join(["GIMP Palette", f"Name: {line(title) or 'Palette'}", "Columns: 0", "#", *rows, ""]).encode()


def _slug(text):
    return re.sub(r"[\W_]+", "-", text.lower()).strip("-")


def write_css(entries, prefix):
    lines, used, group = [":root {"], set(), None
    for number, entry in enumerate(entries, 1):
        if entry.get("group") != group:
            group = entry.get("group")
            if group:
                lines.append(f"  /* {' '.join(group.replace('*/', '* /').split())} */")
        parts = [_slug(prefix), _slug(entry.get("group") or ""), _slug(entry.get("name") or "") or str(number)]
        name = parts[2]
        for part in (parts[1], parts[0]):           # not twice, when the name already starts with it
            if part and name != part and not name.startswith(part + "-"):
                name = f"{part}-{name}"
        if name[0].isdigit():
            name = f"color-{name}"
        free, again = name, 2
        while free in used:
            free, again = f"{name}-{again}", again + 1
        used.add(free)
        alpha = entry.get("alpha", 1)
        lines.append(f"  --{free}: {entry['hex']}{f'{round(alpha * 255):02x}' if alpha < 1 else ''};")
    return "\n".join([*lines, "}", ""]).encode()


# ---------------------------------------------------------------- what a file cannot hold

def losses(entries, colors, format):
    """What the new file leaves out, as {what: number of colours}."""
    count = lambda test: sum(1 for entry in entries if test(entry))       # noqa: E731
    lost = {}
    if format in ("gpl", "css"):
        lost["print_colours_now_rgb"] = count(lambda entry: "cmyk" in entry)
        lost["lab_colours_now_rgb"] = count(lambda entry: "lab" in entry)
    if format in ("aco", "gpl"):
        lost["groups"] = count(lambda entry: entry.get("group"))
    if format in ("ase", "aco", "gpl"):
        lost["transparency"] = count(lambda entry: "alpha" in entry)
    if format in ("aco", "gpl", "css"):
        lost["spot_or_global"] = count(lambda entry: entry.get("kind"))
    # Lab and print colours stay whole in files that hold their numbers.
    whole = ("lab",) if format in ("ase", "aco") else ()
    lost["brighter_than_a_screen_shows"] = sum(1 for entry, color in zip(entries, colors)
                                               if not any(key in entry for key in whole) and not color.in_gamut("srgb", tolerance=0.002))
    return {what: number for what, number in lost.items() if number}
