"""hyperglot provider: speaks provider-protocol@1 to say which languages a font can write."""

import json
import logging
import os
import pickle
import re
import sys
import tempfile
import types
import unicodedata

import hyperglot.language
from fontTools.ttLib import TTFont
from hyperglot import SupportLevel
from hyperglot.checker import FontChecker, _load_check_modules
from hyperglot.language import Language
from hyperglot.languages import Languages
from hyperglot.parse import get_joining_type

PROVIDER = "hyperglot"
UPSTREAM_VERSION = "0.8.2"
SAME_SHAPE = {0x0637, 0x0638, 0x069F}       # tah and its kin: the upright letter looks the same wherever it joins
SAME_AT_THE_START = {0x06BE}                # heh doachashmee often starts a word in the shape it has alone
ZWJ = "\u200d"                              # joins the letter next to it, and draws nothing
SHAPING_THRESHOLD = 0.01                    # what Hyperglot's own list of languages uses for rare joined letters
MOST_CLUSTERS = 12                          # joined letters named in a problem; a font can lack hundreds
# The data files these under one of their members: what people type, and the member it means here.
ALIASES = {"ara": "arb", "arabic": "arb", "fas": "pes", "persian": "pes", "farsi": "pes", "msa": "zsm",
           "malay": "zsm", "chinese": "cmn", "greek": "ell", "nepali": "npi"}

# Hyperglot would otherwise leave a pickle in whatever folder it is run from.
hyperglot.language.LANGUAGE_CACHE_FILE = os.devnull
# It would still pickle the growing cache once for each language: half the run time.
hyperglot.language.pickle = types.SimpleNamespace(load=pickle.load, dump=lambda *args, **kwargs: None)


def _letter_glyphs(shaper, before, letter, after):
    """The glyphs drawn for one letter, between joiners or alone."""
    unseen = {0, shaper.font.get_nominal_glyph(ord(" ")), shaper.font.get_nominal_glyph(ord(ZWJ))}
    unseen.update(glyph.codepoint for glyph in shaper.get_glyph_infos(ZWJ))
    return [glyph.codepoint for glyph in shaper.get_glyph_infos(before + letter + after)
            if glyph.codepoint not in unseen]


def _joins(_check, codepoint, shaper):
    """Whether a letter takes its joined shapes.

    Hyperglot 0.8.2 wants every joined shape to differ from the letter alone. Good fonts, Arial among them, use one
    glyph where two look the same, and were reported as unable to write Arabic or Urdu at all. A letter that joins
    on both sides must change at the start of a word and in the middle; its last shape, and a letter that joins on
    one side only, may keep the shape it has alone.
    """
    letter = chr(codepoint)
    if get_joining_type(letter) not in ("D", "L", "R", "T"):
        return True
    if not shaper.font.get_nominal_glyph(codepoint):
        return False
    if get_joining_type(letter) != "D" or codepoint in SAME_SHAPE:
        return True
    alone = _letter_glyphs(shaper, "", letter, "")
    positions = [(ZWJ, ZWJ)] if codepoint in SAME_AT_THE_START else [("", ZWJ), (ZWJ, ZWJ)]
    return all(_letter_glyphs(shaper, before, letter, after) != alone for before, after in positions)


def _attaches(original):
    def check(self, text, shaper):
        """Hyperglot reorders accents before shaping, so a font's ready-made letter was not found. Try it first."""
        glyphs = shaper.get_glyph_infos(unicodedata.normalize("NFD", text))
        return len(glyphs) == 1 and glyphs[0].codepoint != 0 or original(self, text, shaper)
    return check


_checks = dict(_load_check_modules())
for _name in ("check_joining", "check_mark_attachment"):
    if _name not in _checks or not callable(getattr(_checks[_name].Check, _name, None)):
        raise RuntimeError(f"Hyperglot {UPSTREAM_VERSION} requires the {_name} check")
_checks["check_joining"].Check.check_joining = _joins
_marks = _checks["check_mark_attachment"].Check
_marks.check_mark_attachment = _attaches(_marks.check_mark_attachment)


def _open_face(path, face, folder):
    """The chosen font as a plain .ttf or .otf file, its family name and the characters it maps."""
    with open(path, "rb") as f:
        tag = f.read(4)
    collection = tag == b"ttcf"
    if face and not collection:
        raise ValueError("this file holds one font; leave face at 0")
    try:
        font = TTFont(path, fontNumber=face if collection else -1, recalcBBoxes=False, recalcTimestamp=False)
    except Exception as exc:
        raise ValueError(f"this font could not be read: {exc}") from exc
    with font:
        cmap = font.getBestCmap() if "cmap" in font else None
        if not cmap:
            raise ValueError("this font maps no Unicode characters, so no language can be checked")
        family = font["name"].getBestFamilyName() if "name" in font else None
        plain = path
        if collection or tag in (b"wOFF", b"wOF2"):     # the shaper reads only one face in the plain form
            font.flavor = None
            plain = os.path.join(folder, "face.otf" if "CFF " in font or "CFF2" in font else "face.ttf")
            font.save(plain)
    return plain, family, set(cmap)


def _wanted(text):
    """Codes for the languages a person typed, by code or by English name."""
    asked = [part.strip() for part in str(text).split(",") if part.strip()]
    if not asked:
        return []
    codes = list(Languages())
    names = {str(Language(code).get_name()).casefold(): code for code in codes}
    found, unknown = [], []
    for part in asked:
        word = part.casefold()
        # "tem" is the code for Timne and "Tem" the name of another language: only small letters mean a code.
        code = part if part in codes else ALIASES.get(word) or names.get(word) or (word if word in codes else None)
        found.append(code) if code else unknown.append(part)
    if unknown:
        raise ValueError(f"unknown language: {', '.join(unknown)}. Use an ISO 639-3 code such as urd, hin or vie")
    return list(dict.fromkeys(found))


class _Reasons(logging.Handler):
    """Collects what Hyperglot says a font lacks."""

    def __init__(self):
        super().__init__()
        self.letters, self.clusters = [], []

    def emit(self, record):
        message = record.getMessage()
        cluster = re.match(r"Conjunct '(.+?)' .*is required", message)
        if cluster:
            self.clusters.append(cluster[1])
        elif ": missing " in message:
            self.letters.append(message.split(": ", 1)[1])


def _support(orthography, checker):
    """Whether the font can write this one way of spelling a language, and if not, what Hyperglot says it lacks.

    Its own answer is by script, so two ways of writing in one script could not be told apart.
    """
    reasons = _Reasons()
    logs = [logging.getLogger(name) for name in ("hyperglot.reporting", "check_brahmi_conjuncts")]
    for log in logs:
        log.addHandler(reasons)
    try:
        supported = True
        # Equal priorities otherwise follow filesystem order. Report conjuncts before half forms.
        checks = checker._get_checks_for_orthography(orthography, True)
        for _name, _priority, check in sorted(checks, key=lambda item: (item[1], item[0])):
            supported = check.check(orthography, checker, marks=False, check=SupportLevel.parse(["base"]),
                                    decomposed=False, validity="draft", threshold=SHAPING_THRESHOLD)
            if not supported:
                for logger, level, _count, message in check.logs:
                    logger.log(level, f"font: {message}")
                break
    finally:
        for log in logs:
            log.removeHandler(reasons)
    found = list(dict.fromkeys(reasons.letters))
    clusters = list(dict.fromkeys(reasons.clusters))
    if clusters:
        more = f" and {len(clusters) - MOST_CLUSTERS} more" if len(clusters) > MOST_CLUSTERS else ""
        found.append(f"these letters do not join: {', '.join(clusters[:MOST_CLUSTERS])}{more}")
    return bool(supported), "; ".join(found)


def _explain(code, checker, characters):
    language = Language(code)
    orthographies = []
    for orthography in language.get_check_orthographies(["primary"]):
        missing = [f"U+{ord(c):04X} {c}" for c in sorted({c for text in orthography.get_chars("base", False)
                                                          for c in text}) if ord(c) not in characters]
        supported, reason = _support(orthography, checker)
        entry = {"script": orthography.script, "supported": supported, "missing_characters": missing}
        if not supported and not missing:
            why = reason or "the font does not join or combine them as this needs"
            entry["problem"] = f"every character is there, but {why}"
        orthographies.append(entry)
    known = bool(orthographies) and language.get("validity", "todo") != "todo"
    return {"code": code, "name": language.get_name(), "data": language.get("validity", "todo"),
            "supported": any(o["supported"] for o in orthographies) if known else None,    # None: not known
            "orthographies": orthographies}


def inspect_languages(inp, s, out_dir):
    face = s.get("face", 0)
    if type(face) is not int or face < 0:
        raise ValueError("face must be a whole number from 0")
    wanted = _wanted(s.get("languages", ""))
    with tempfile.TemporaryDirectory(dir=out_dir) as folder:
        plain, family, characters = _open_face(inp, face, folder)
        checker = FontChecker(plain)
        try:
            scripts = {}
            listed = checker.get_supported_languages(shaping_threshold=SHAPING_THRESHOLD)
            for script, found in sorted(listed.items()):
                entries = [{"code": code, "name": language.get_name(), "speakers": language.speakers or None}
                           for code, language in found.items()]
                scripts[script] = sorted(entries, key=lambda e: (-(e["speakers"] or 0), e["code"]))
            total = len({entry["code"] for entries in scripts.values() for entry in entries})
            report = {"font": family, "languages": total, "scripts": scripts,
                      "checked": [_explain(code, checker, characters) for code in wanted]}
        finally:
            # Windows cannot delete the temporary face while FontTools or HarfBuzz holds it.
            checker.font.close()
            if checker.shaper is not None:
                checker.shaper.ttf.close()
                checker.shaper.font = None  # cached shaping methods retain the shaper
    path = os.path.join(out_dir, "languages.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"report": {"path": path, "format": "json",
                       "props": {"languages": total, "scripts": len(scripts), "bytes": os.path.getsize(path)}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "font.inspect.languages":
        raise LookupError(cap)
    return {"outputs": inspect_languages(params["inputs"]["font"]["path"], params.get("settings") or {},
                                         params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": UPSTREAM_VERSION, "bindings": ["font.inspect.languages@1"]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}",
                              "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"hyperglot does not implement {exc}", "check machine.yaml")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check the font and the settings")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
