"""What changed between two versions of a font, and whether text set in it will move."""
import hashlib
import json
import os
import re
import unicodedata

from fontTools.pens.recordingPen import DecomposingRecordingPen
from fontTools.ttLib import TTFont

MOST = 200              # rows of a list; the counts are always complete
MOST_KERNED = 1200      # characters whose pairs are all compared
# Only on request, so they do not move text that is already set.
OPTIONAL = re.compile(r"smcp|c2sc|pcap|c2pc|unic|onum|lnum|tnum|pnum|frac|afrc|ordn|sups|subs|sinf|dnom|numr|zero|case|cpsp|salt|"
                      r"ss\d\d|cv\d\d|swsh|cswh|titl|hist|hlig|dlig|aalt|nalt|ornm|size|vert|vrt2|vkrn|vpal|vhal|halt|palt|fwid|hwid|pwid|twid|qwid|ruby|trad|smpl|jp\d\d")
LENGTHS = {"XAdvance", "YAdvance", "XPlacement", "YPlacement", "XCoordinate", "YCoordinate"}
KINDS = {"kern": "kerning", "liga": "ligatures", "mark": "marks", "smcp": "small capitals", "tnum": "table figures",
         "onum": "old style figures", "frac": "fractions", "case": "capital punctuation", "zero": "slashed zero"}


class _Shape:
    """The outline of a glyph in shares of the em, so that fonts with 1000 and 2048 units can be compared."""

    def __init__(self, font):
        self.glyphs, self.em = font.getGlyphSet(), font["head"].unitsPerEm

    def width(self, name):
        return self.glyphs[name].width / self.em

    def drawn(self, name):
        pen = DecomposingRecordingPen(self.glyphs)
        self.glyphs[name].draw(pen)
        return [(step, tuple(None if point is None else (point[0] / self.em, point[1] / self.em) for point in points))
                for step, points in pen.value]


def _apart(one, two, slack):
    """Whether two outlines differ by more than rounding."""
    if len(one) != len(two):
        return True
    for (step, points), (other, moved) in zip(one, two):
        if step != other or len(points) != len(moved):
            return True
        for a, b in zip(points, moved):
            if (a is None) != (b is None) or a and max(abs(a[0] - b[0]), abs(a[1] - b[1])) > slack:
                return True
    return False


def _row(code, **more):
    try:
        name = unicodedata.name(chr(code)).capitalize()
    except ValueError:
        name = ""
    return {"character": chr(code) if chr(code).isprintable() else "", "code": f"U+{code:04X}", "name": name, **more}


def _lines(font):
    """What decides the distance between two lines of text, in shares of the em."""
    em, os2, hhea = font["head"].unitsPerEm, font.get("OS/2"), font["hhea"]
    found = {"ascent": hhea.ascent, "descent": hhea.descent, "line_gap": hhea.lineGap}
    if os2:
        found.update(typo_ascent=os2.sTypoAscender, typo_descent=os2.sTypoDescender, typo_line_gap=os2.sTypoLineGap,
                     windows_ascent=os2.usWinAscent, windows_descent=os2.usWinDescent,
                     **({"x_height": os2.sxHeight, "capital_height": os2.sCapHeight} if os2.version >= 2 else {}))
    return {key: round(value / em, 4) for key, value in found.items()}


def _features(font):
    return {record.FeatureTag for tag in ("GSUB", "GPOS") if tag in font and font[tag].table and font[tag].table.FeatureList
            for record in font[tag].table.FeatureList.FeatureRecord} | ({"kern"} if "kern" in font else set())


def _canonical(value, name, em, layout, memo):
    """A layout rule without what may differ between two files that do the same: glyph names, units and lookup numbers."""
    if isinstance(value, str):
        return name(value)
    if isinstance(value, dict):
        return tuple(sorted((name(key) if isinstance(key, str) else str(key), _canonical(item, name, em, layout, memo))
                            for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_canonical(item, name, em, layout, memo) for item in value)
    if value is None or isinstance(value, (int, float)):
        return value
    if hasattr(value, "ensureDecompiled"):
        value.ensureDecompiled()
    found = []
    for key, item in sorted(vars(value).items()):
        if key in ("reader", "font", "compileStatus", "LookupOrder") or key.endswith("Count"):
            continue
        if key == "LookupListIndex":                # a rule that calls another: what that one does counts, not its number
            item = [_lookup(layout, at, name, em, memo) for at in item] if isinstance(item, list) else _lookup(layout, item, name, em, memo)
        elif key in LENGTHS and isinstance(item, (int, float)):
            item = round(item / em, 4)
        else:
            item = _canonical(item, name, em, layout, memo)
        found.append((key, item))
    return type(value).__name__, tuple(found)


def _lookup(layout, number, name, em, memo):
    if number not in memo:
        memo[number] = "itself"                     # rules may call themselves
        rule = _canonical(layout.LookupList.Lookup[number], name, em, layout, memo)
        memo[number] = hashlib.sha256(repr(rule).encode()).hexdigest()
    return memo[number]


def _automatic(font, tag, names):
    """The rules that programs apply without being asked, for every script and language, as something to compare."""
    if tag not in font or not font[tag].table or not font[tag].table.ScriptList:
        return {}
    layout, em, memo, found = font[tag].table, font["head"].unitsPerEm, {}, {}
    if not layout.LookupList or not layout.FeatureList:
        return {}

    def name(glyph):
        return names.get(glyph, glyph)

    for script in layout.ScriptList.ScriptRecord:
        systems = [(row.LangSysTag, row.LangSys) for row in script.Script.LangSysRecord]
        for language, system in [("dflt", script.Script.DefaultLangSys), *systems]:
            if system is None:
                continue
            wanted = [*system.FeatureIndex, *([system.ReqFeatureIndex] if system.ReqFeatureIndex != 0xFFFF else [])]
            for number in wanted:
                record = layout.FeatureList.FeatureRecord[number]
                if not OPTIONAL.fullmatch(record.FeatureTag):
                    rules = [_lookup(layout, at, name, em, memo) for at in sorted(record.Feature.LookupListIndex)]
                    if rules:
                        found.setdefault((script.ScriptTag, language), {}).setdefault(record.FeatureTag, []).extend(rules)
    if getattr(layout, "FeatureVariations", None) and layout.FeatureVariations.FeatureVariationRecord:
        found["variations"] = _canonical(layout.FeatureVariations, name, em, layout, memo)
    return found


class _Kerning:
    """The space that a font adds or takes between two letters, in shares of the em."""

    def __init__(self, font):
        self.em, self.rules, self.old, self.plain = font["head"].unitsPerEm, [], {}, True
        layout = font["GPOS"].table if "GPOS" in font else None
        if layout and layout.FeatureList and layout.LookupList:
            numbers = {n for record in layout.FeatureList.FeatureRecord if record.FeatureTag == "kern" for n in record.Feature.LookupListIndex}
            for number in sorted(numbers):
                tables = [getattr(table, "ExtSubTable", table) for table in layout.LookupList.Lookup[number].SubTable]
                self.rules.append([table for table in tables if table.LookupType == 2])
                # Rules that look at more than two letters, or move the second one, are not followed here.
                self.plain &= all(table.LookupType == 2 and not table.ValueFormat2 for table in tables)
        if not self.rules and "kern" in font:       # programs look at the old table only when there are no rules
            for table in font["kern"].kernTables:
                self.old.update(getattr(table, "kernTable", {}))

    def after(self, first):
        """A function from the second letter to the space between both."""
        chains = []
        for tables in self.rules:
            chain = []
            for table in tables:
                if first not in table.Coverage.glyphs:
                    continue
                if table.Format == 1:
                    pairs = table.PairSet[table.Coverage.glyphs.index(first)].PairValueRecord
                    chain.append(({row.SecondGlyph: _advance(row.Value1) for row in pairs}, None))
                else:
                    row = table.Class1Record[table.ClassDef1.classDefs.get(first, 0)].Class2Record
                    chain.append((table.ClassDef2.classDefs, [_advance(cell.Value1) for cell in row]))
                    break                           # classes cover every second letter, so nothing after them is asked
            if chain:
                chains.append(chain)

        def space(second):
            if self.old:
                return self.old.get((first, second), 0) / self.em
            total = 0
            for chain in chains:
                for values, classes in chain:
                    if classes is not None:
                        total += classes[values.get(second, 0)]
                        break
                    if second in values:
                        total += values[second]
                        break
            return total / self.em

        return space if chains or self.old else None


def _advance(value):
    return getattr(value, "XAdvance", 0) or 0 if value else 0


def _spaces(old, new, chars, other, both, slack):
    """The pairs of characters that stand closer or farther apart, and whether that is all their kerning does."""
    one, two, found, count = _Kerning(old), _Kerning(new), [], 0
    letters = both[:MOST_KERNED]
    for first in letters:
        before, after = one.after(chars[first]), two.after(other[first])
        if before is None and after is None:
            continue
        for second in letters:
            space = before(chars[second]) if before else 0
            moved = after(other[second]) if after else 0
            if abs(space - moved) > slack:
                count += 1
                if len(found) < MOST:
                    found.append({"pair": chr(first) + chr(second), "before": round(space, 4), "after": round(moved, 4)})
    return found, count, len(both) <= MOST_KERNED and one.plain and two.plain


def _unknown(old, new, chars, other, kerned):
    """What differs between the rules of two fonts and may move text, but is not followed to its result here."""
    names = [{glyph: f"U+{code:04X}" for code, glyph in sorted(table.items(), reverse=True)} for table in (chars, other)]
    found = set()
    for tag in ("GSUB", "GPOS"):
        one, two = _automatic(old, tag, names[0]), _automatic(new, tag, names[1])
        if one == two:
            continue
        kinds = set()
        for place in {*one, *two}:
            a, b = one.get(place, {}), two.get(place, {})
            if place == "variations":
                kinds.add("variations")
                continue
            kinds |= {feature for feature in {*a, *b} if a.get(feature) != b.get(feature)}
        if kerned:          # every pair of characters was compared, which says more than the rules do
            kinds.discard("kern")
        found |= {f"{kind} ({KINDS[kind]})" if kind in KINDS else kind for kind in kinds}
    if "fvar" in old or "fvar" in new:
        if any((old.reader[tag] if tag in old.reader else None) != (new.reader[tag] if tag in new.reader else None)
               for tag in ("fvar", "avar", "HVAR", "MVAR", "gvar", "CFF2", "GDEF")):
            found.add("other weights and widths of a variable font")
    return sorted(found)


def _facts(font, name_of):
    os2 = font.get("OS/2")
    axes = [f"{axis.axisTag} {axis.minValue:g} to {axis.maxValue:g}" for axis in font["fvar"].axes] if "fvar" in font else []
    return {"family": str(name_of(font, 16) or name_of(font, 1) or ""), "style": str(name_of(font, 17) or name_of(font, 2) or ""),
            "version": str(name_of(font, 5) or ""), "copyright": str(name_of(font, 0) or ""), "license": str(name_of(font, 13) or ""),
            "weight": os2.usWeightClass if os2 else None, "units_per_em": font["head"].unitsPerEm, "variable_axes": axes}


def _changed(one, two):
    return {key: {"before": one.get(key), "after": two.get(key)} for key in [*one, *(k for k in two if k not in one)]
            if one.get(key) != two.get(key)}


def write(before, after, s, out_dir, characters, name_of):
    slack = float(s.get("tolerance", 0.1)) / 100
    with TTFont(before) as old, TTFont(after) as new:
        chars, other = characters(old), characters(new)
        if not chars or not other:
            raise ValueError("a font that shows no characters cannot be compared")
        both = sorted(set(chars) & set(other))
        shapes, news = _Shape(old), _Shape(new)
        moved, drawn, seen = [], [], {}
        for code in both:
            pair = chars[code], other[code]
            if pair not in seen:                # Latin A and Greek Alpha often share one glyph
                seen[pair] = (shapes.width(pair[0]), news.width(pair[1]), _apart(shapes.drawn(pair[0]), news.drawn(pair[1]), slack))
            wide, wider, redrawn = seen[pair]
            if abs(wide - wider) > slack:
                moved.append(_row(code, before=round(wide, 4), after=round(wider, 4)))
            if redrawn:
                drawn.append(_row(code))
        gone, added = sorted(set(chars) - set(other)), sorted(set(other) - set(chars))
        pairs, spaced, every = _spaces(old, new, chars, other, both, slack)
        unknown = _unknown(old, new, chars, other, every)
        lines, features = _changed(_lines(old), _lines(new)), (_features(old), _features(new))
        report = {
            # true and false are certain; null is for rules that differ but were not followed to their result.
            "same_layout": False if gone or moved or lines or spaced else None if unknown else True,
            "not_checked": unknown,
            "characters": {"before": len(chars), "after": len(other), "removed": len(gone), "added": len(added),
                           "new_width": len(moved), "redrawn": len(drawn), "new_kerning": spaced},
            "removed": [_row(code) for code in gone[:MOST]], "added": [_row(code) for code in added[:MOST]],
            "new_width": moved[:MOST], "redrawn": drawn[:MOST], "new_kerning": pairs, "line_height": lines,
            "features": {"removed": [f"{tag} ({KINDS[tag]})" if tag in KINDS else tag for tag in sorted(features[0] - features[1])],
                         "added": [f"{tag} ({KINDS[tag]})" if tag in KINDS else tag for tag in sorted(features[1] - features[0])]},
            "facts": _changed(_facts(old, name_of), _facts(new, name_of)),
        }
    count = report["characters"]
    advice = []
    if gone:
        advice.append(f"{len(gone)} characters are gone. Text that uses them will show another font or empty boxes.")
    if moved:
        advice.append(f"{len(moved)} characters have a new width, so lines of text will break in other places.")
    if lines:
        advice.append("The line height changed, so text blocks become taller or shorter.")
    if "kern" in features[0] - features[1]:
        advice.append("The kerning is gone, so pairs such as AV stand farther apart.")
    elif spaced:
        advice.append(f"{spaced} pairs of characters stand closer or farther apart, so lines of text can break in other places.")
    if drawn and not moved:
        advice.append(f"{len(drawn)} characters were redrawn at the same width. "
                      + ("Text stays in place but looks different." if report["same_layout"] else "Text looks different."))
    if report["same_layout"] is None:
        advice.append(f"The rules for {', '.join(unknown)} differ, and what they do to your text was not checked. Compare a page of it "
                      "in both fonts.")
    if not advice:
        advice.append("Text will look and break as before.")
    report = {"advice": advice, **report}
    out = os.path.join(out_dir, "font-changes.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"report": {"path": out, "format": "json", "props": {"same_layout": report["same_layout"], **{
        key: count[key] for key in ("removed", "added", "new_width", "redrawn")}}}}
