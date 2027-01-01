"""Split a font by alphabet, so that a web page loads only the part its text needs."""
import html
import io
import json
import os
import re
import zipfile

from fontTools import subset
from fontTools.ttLib import TTFont

# In this order: a character goes to the first part that lists it.
PARTS = (
    ("latin", "0020-007E 00A0-00FF 0131 0152-0153 02BB-02BC 02C6 02DA 02DC 2000-200B 2010-2015 2018-201E 2020-2022 2026 2030 "
              "2039-203A 2044 2074 20AC 2122 2190-2193 2212 2215 FEFF FFFD"),
    ("vietnamese", "0102-0103 0110-0111 0128-0129 0168-0169 01A0-01A1 01AF-01B0 0300-0301 0303-0304 0308-0309 0323 0329 1EA0-1EF9 20AB"),
    ("latin-ext", "0100-02BA 02BD-02C5 02C7-02CC 02CE-02D7 02DD-02FF 0300-036F 1D00-1DBF 1E00-1EFF 2070-209C 20A0-20C0 2113 2C60-2C7F A720-A7FF"),
    ("greek", "0370-03FF"),
    ("greek-ext", "1F00-1FFF"),
    ("cyrillic", "0400-045F 0490-0491 04B0-04B1 2116"),
    ("cyrillic-ext", "0460-052F 1C80-1C88 2DE0-2DFF A640-A69F"),
    ("hebrew", "0590-05FF 20AA FB1D-FB4F"),
    ("arabic", "0600-06FF 0750-077F 0870-08FF 200C-200F FB50-FDFF FE70-FEFC"),
    ("devanagari", "0900-097F 1CD0-1CF9 20B9 A830-A839 A8E0-A8FF"),
    ("bengali", "0980-09FE"), ("gurmukhi", "0A01-0A76"), ("gujarati", "0A80-0AFF"), ("tamil", "0B82-0BFA"),
    ("telugu", "0C00-0C7F"), ("kannada", "0C80-0CF3"), ("malayalam", "0D00-0D7F"), ("sinhala", "0D81-0DF4"),
    ("thai", "0E01-0E5B"), ("georgian", "10A0-10FF 1C90-1CBF 2D00-2D2D"), ("armenian", "0530-058F FB13-FB17"),
    ("ethiopic", "1200-139F 2D80-2DDE AB00-AB2F"), ("khmer", "1780-17FF 19E0-19FF"),
    ("math", "2100-214F 2190-22FF 27C0-27EF 2900-2AFF 1D400-1D7FF"),
    ("symbols", "2000-206F 2300-27BF 2B00-2BFF 1F000-1FAFF"),
)
WIDTHS = {1: 50, 2: 62.5, 3: 75, 4: 87.5, 6: 112.5, 7: 125, 8: 150, 9: 200}      # narrow and wide fonts; 5 is normal
CHUNK = 220         # Chinese, Japanese and Korean have too many characters for one file
STAMP = (2020, 1, 1, 0, 0, 0)
JOINERS = {0x20, 0x25CC, 0x200C, 0x200D}      # scripts that join or stack letters need these next to them


def _codes(text):
    for part in text.split():
        first, _, last = part.partition("-")
        yield from range(int(first, 16), int(last or first, 16) + 1)


def divide(available):
    """The characters of a font as (name, set), only parts that have any."""
    left, parts = set(available), []
    for name, text in PARTS:
        found = left & set(_codes(text))
        if found:
            parts.append((name, found))
            left -= found
    rest = sorted(left)
    small = [code for code in rest if not _large(code)]
    large = [code for code in rest if _large(code)]
    if small:
        parts.append(("other", set(small)))
    for number, start in enumerate(range(0, len(large), CHUNK), 1):
        parts.append((f"east-asian-{number:02d}", set(large[start:start + CHUNK])))
    return parts


def _large(code):
    return 0x2E80 <= code <= 0x9FFF or 0xAC00 <= code <= 0xD7AF or 0xF900 <= code <= 0xFAFF or 0xFF00 <= code <= 0xFFEF or 0x20000 <= code <= 0x3FFFF


def ranges(codes):
    """U+20-7E, U+A0: how a style sheet writes a set of characters."""
    runs = []
    for code in sorted(codes):
        if runs and code == runs[-1][1] + 1:
            runs[-1][1] = code
        else:
            runs.append([code, code])
    return ", ".join(f"U+{a:X}" if a == b else f"U+{a:X}-{b:X}" for a, b in runs)


def _face(font):
    """What a style sheet has to say about the font: weight, width and slope, or their limits in a variable font."""
    os2, axes = font.get("OS/2"), {axis.axisTag: axis for axis in font["fvar"].axes} if "fvar" in font else {}
    weight = str(max(1, min(1000, os2.usWeightClass))) if os2 else "400"
    lines = {}
    if "wght" in axes:
        weight = f"{axes['wght'].minValue:g} {axes['wght'].maxValue:g}"
    if "wdth" in axes:
        lines["font-stretch"] = f"{axes['wdth'].minValue:g}% {axes['wdth'].maxValue:g}%"
    elif os2 and os2.usWidthClass in WIDTHS:
        lines["font-stretch"] = f"{WIDTHS[os2.usWidthClass]:g}%"
    italic = bool(os2 and os2.fsSelection & 1) or bool(font["head"].macStyle & 2)
    slope = "italic" if italic else "normal"
    if "slnt" in axes and axes["slnt"].minValue != axes["slnt"].maxValue:
        slope = f"oblique {-axes['slnt'].maxValue:g}deg {-axes['slnt'].minValue:g}deg"
    return {"font-style": slope, "font-weight": weight, **lines}


def _allowed(font):
    """Fonts say in a few bits what their maker permits. Splitting makes subsets, which is a permission of its own."""
    bits = font["OS/2"].fsType if font.get("OS/2") else 0
    if bits & 0x0002 and not bits & 0x000C:
        raise ValueError("this font says it may not be embedded in web pages. Ask its maker for a web licence")
    if bits & 0x0100:
        raise ValueError("this font says it may not be cut into parts. Use the whole font, or ask its maker for a licence that allows it")
    if bits & 0x0200:
        raise ValueError("this font says that only its bitmaps may be embedded, not its outlines. Ask its maker for a web licence")


def _quoted(name):
    """A name as a string of a style sheet, which may also stand inside an HTML page, where </style> would end it."""
    return '"' + "".join(c if c.isprintable() and c not in '"\\<>&' else f"\\{ord(c):x} " for c in name) + '"'


def _cut(data, codes, whole):
    options = subset.Options()
    options.flavor, options.layout_features, options.notdef_outline = "woff2", ["*"], True
    options.name_IDs, options.ignore_missing_unicodes = ["*"], True
    font = TTFont(io.BytesIO(data), recalcTimestamp=False)
    cutter = subset.Subsetter(options=options)
    cutter.populate(unicodes=codes | (JOINERS & whole))
    cutter.subset(font)
    made = io.BytesIO()
    subset.save_font(font, made, options)
    return made.getvalue()


def write(path, s, out_dir, characters, name_of):
    with open(path, "rb") as f:
        data = f.read()
    font = TTFont(io.BytesIO(data), recalcTimestamp=False)
    _allowed(font)
    whole = set(characters(font))
    if not whole:
        raise ValueError("the font shows no characters")
    family = str(s.get("family", "")).strip() or name_of(font, 16) or name_of(font, 1) or "Font"
    family = re.sub(r"[\x00-\x1f]", " ", str(family))
    wanted = {part.strip().lower() for part in str(s.get("keep", "")).split(",") if part.strip()}
    parts, names = divide(whole), []
    groups = {re.sub(r"^(east-asian)-\d+$", r"\1", name) for name, _ in parts}
    if wanted - groups:
        raise ValueError(f"the font has no part named {', '.join(sorted(wanted - groups))}. It has: {', '.join(sorted(groups))}")
    if wanted:
        parts = [(name, codes) for name, codes in parts if re.sub(r"^(east-asian)-\d+$", r"\1", name) in wanted]
    face, base = _face(font), str(s.get("url", "")).strip()
    if base and not base.endswith("/"):
        base += "/"
    if re.search(r"[\"\\\n]", base):
        raise ValueError("url must be a plain address")
    style = "-italic" if face["font-style"] != "normal" else ""
    weight = "variable" if " " in face["font-weight"] else face["font-weight"]
    stem = re.sub(r"[^a-z0-9]+", "-", family.lower()).strip("-") or "font"
    quoted = _quoted(family)
    rules, files = [], {}
    for name, codes in parts:
        file = f"{stem}-{weight}{style}-{name}.woff2"
        files[file] = _cut(data, codes, whole)
        lines = {"font-family": quoted, **face, "font-display": str(s.get("display", "swap")),
                 "src": f'url("{base}{file}") format("woff2")', "unicode-range": ranges(codes)}
        rules.append(f"/* {name} */\n@font-face {{\n" + "".join(f"  {k}: {v};\n" for k, v in lines.items()) + "}\n")
        names.append({"part": name, "file": file, "characters": len(codes), "bytes": len(files[file])})
    # The last rule wins where two list a character, and browsers look at the most used part first.
    css = "\n".join(reversed(rules))
    sample = "\n".join(f"<p><small>{name}</small>{html.escape(''.join(map(chr, [c for c in sorted(codes) if c > 0x20 and c not in (0x7F, 0xFEFF)][:60])))}</p>"
                       for name, codes in parts)
    local = css.replace(f'url("{base}', 'url("') if base else css
    page = (f'<!doctype html>\n<html lang="en"><meta charset="utf-8"><title>{html.escape(family)}</title>\n<style>\n{local}'
            f'body{{font:24px {quoted},serif;margin:2rem;overflow-wrap:anywhere}}small{{display:block;font:12px sans-serif;color:#666}}\n</style>\n{sample}\n</html>\n')
    out = os.path.join(out_dir, "web-font.zip")
    listing = json.dumps({"family": family, "parts": names}, indent=2, ensure_ascii=False)
    with zipfile.ZipFile(out, "w") as archive:
        for name, body in (("fonts.css", css), ("preview.html", page), ("parts.json", listing), *files.items()):
            archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), body, zipfile.ZIP_STORED if name.endswith("woff2") else zipfile.ZIP_DEFLATED)
    return {"archive": {"path": out, "format": "zip", "props": {
        "family": family, "parts": len(parts), "names": [name for name, _ in parts][:40], "largest_part_bytes": max(map(len, files.values())),
        "bytes": os.path.getsize(out)}}}
