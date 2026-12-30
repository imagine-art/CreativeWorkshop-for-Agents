"""Change the colours, words and speed of a Lottie animation, leaving the rest of the file as it was."""
import json
import os
import gzip
import re
import zipfile
from collections import Counter

import lottie_convert
import lottie_file
from lottie_file import Stop

SOLID, SOUND, TEXT = 1, 6, 5                # layer types
GRADIENTS = ("gf", "gs")
COLOUR_CONTROL = 2                          # an effect's colour setting
ABOVE_ONE = 1.001                           # a channel above this means the file counts to 255
LARGEST_PACKAGE = 200 * 1024 * 1024         # unpacked bytes of a .lottie
HEX = re.compile(r"#[0-9a-fA-F]{6}")


def edit(path, settings, out_dir):
    colours = _colour_pairs(settings["colors"])
    words = _word_pairs(settings["text"])
    speed, tolerance = settings["speed"], settings["tolerance"]
    package = zipfile.is_zipfile(path)
    with open(path, "rb") as f:
        sticker = f.read(2) == b"\x1f\x8b"
    if package:
        _check_size(path)
    found = _Found(colours, words, tolerance)
    try:
        lotties = _load(path, package)
        if package and _has_themes(path):
            found.warnings.add("The colours of the package's themes are not changed, and a theme may override these.")
        for lottie in lotties.values():
            found.walk(lottie)
            if speed != 1:
                _change_speed(lottie, speed, sticker)
        found.check_all_were_there()
        first = next(iter(lotties.values()))
        seconds = round((first["op"] - first["ip"]) / first["fr"], 3)
        extension = "lottie" if package else "tgs" if sticker else "json"
        out = os.path.join(out_dir, f"animation.{extension}")
        _save(out, path, lotties, package, sticker)
    except lottie_file.DAMAGED:
        raise lottie_file.damaged() from None
    if sticker and seconds > lottie_convert.LONGEST + 0.001:
        found.warnings.add("The sticker is longer than the 3 seconds Telegram takes.")
    if sticker and os.path.getsize(out) > lottie_convert.LARGEST:
        found.warnings.add("The sticker is over 64 KB, which Telegram does not take.")
    counts = {"colors": found.colours_changed, "texts": found.texts_changed}
    report = {"seconds": seconds, "fps": first["fr"], "width": first["w"], "height": first["h"],
              "colors": [{"color": c, "uses": n} for c, n in sorted(found.colours.items(), key=lambda i: (-i[1], i[0]))],
              "texts": list(dict.fromkeys(found.texts)), "changed": counts, "warnings": sorted(found.warnings)}
    report_path = os.path.join(out_dir, "report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    props = {"width": first["w"], "height": first["h"], "fps": first["fr"], "duration_sec": seconds}
    if found.warnings:
        props["warnings"] = sorted(found.warnings)
    return {"animation": {"path": out, "format": extension, "props": props},
            "report": {"path": report_path, "format": "json", "props": counts}}


def _colour_pairs(text):
    pairs = []
    for part in filter(None, (p.strip() for p in str(text).split(","))):
        old, _, new = (side.strip() for side in part.partition("="))
        if not HEX.fullmatch(old) or not HEX.fullmatch(new):
            raise Stop("settings.invalid", f"{part!r} is not a pair of colours", "write each as #e84d3d=#1d4ed8")
        pairs.append((_channels(old), _channels(new)))
    return pairs


def _channels(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def _word_pairs(text):
    pairs = []
    for part in filter(str.strip, str(text).split(";")):
        old, equals, new = part.partition("=")
        if not equals or not old.strip():
            raise Stop("settings.invalid", f"{part.strip()!r} does not say what to replace with what",
                       "write each as Hello=Welcome, with ; between pairs")
        pairs.append((old.strip(), new.strip()))
    return pairs


class _Found:
    """Goes through an animation, changing what was asked and noting everything it has."""

    def __init__(self, colours, words, tolerance):
        self.wanted, self.words, self.tolerance = colours, words, tolerance
        order = sorted(range(len(words)), key=lambda i: -len(words[i][0]))     # the longest first
        self.pattern = re.compile("|".join(f"({re.escape(words[i][0])})" for i in order)) if words else None
        self.order = order
        self.colours, self.texts, self.warnings = Counter(), [], set()
        self.colours_changed = self.texts_changed = 0
        self.matched_colours, self.matched_words, self.colours_before, self.texts_before = set(), set(), set(), []
        self.new_letters = set()                    # (font, letter) that changed words bring in

    def match(self, now):
        return next((i for i, (old, _) in enumerate(self.wanted)
                     if all(abs(a - b) <= self.tolerance for a, b in zip(now, old))), None)

    def colour_lists(self, lists):
        """The colours of one property: each list is the file's own, starting with red, green and blue."""
        lists = [values for values in lists if _is_numbers(values) and len(values) >= 3]
        if not lists:
            return
        scale = 255 if any(max(values[:3]) > ABOVE_ONE for values in lists) else 1
        shown = [_seen(values, scale) for values in lists]
        if scale == 255 and any(self.match(now) is not None for now in shown):
            for values in lists:        # near black, 0 to 255 would read as 0 to 1: write the whole property that way
                values[:] = [_tidy(v / 255) if v > ABOVE_ONE or i < 3 else v for i, v in enumerate(values)]
            scale = 1
        for values, now in zip(lists, shown):
            self.colours_before.add(_hex(now))
            index = self.match(now)
            if index is not None:
                now = self.wanted[index][1]
                values[:3] = [_tidy(channel * scale / 255) for channel in now]
                self.matched_colours.add(index)
                self.colours_changed += 1
            self.colours[_hex(now)] += 1

    def property(self, part, slots=None):
        """A colour that stands still or moves through keyframes, or is kept in a slot."""
        if not isinstance(part, dict):
            return
        if slots and part.get("sid") in slots:
            return                  # the slot's value is what is shown; it is edited once, with the slots
        if _is_numbers(part.get("k")):
            self.colour_lists([part["k"]])
        else:
            self.colour_lists([key.get(end) for key in part.get("k") or [] for end in ("s", "e")])

    def gradient(self, stops, part):
        if "k" not in part:
            return
        keys = [part["k"]] if _is_numbers(part["k"]) else [key.get(end) for key in part["k"] for end in ("s", "e")]
        for values in filter(None, keys):
            for at in range(0, min(stops * 4, len(values)), 4):     # place, red, green, blue; opacities follow
                stop = values[at + 1:at + 4]
                self.colour_lists([stop])
                values[at + 1:at + 4] = stop

    def document(self, document, font_letters=True):
        """The words of a text layer, with their colours, at each moment they change."""
        for key in document.get("k") or []:
            words = key["s"]
            old = words["t"]
            self.texts_before.append(old.replace("\r", "\n"))
            new = self.pattern.sub(self._replacement, old) if self.pattern else old
            if new != old:
                words["t"] = new
                self.texts_changed += 1
                self.new_letters.update((words["f"], char) for char in set(new) - set(old))
                self.new_letters.add((words["f"], None))
            self.texts.append(new.replace("\r", "\n"))
            for paint in ("fc", "sc"):
                self.colour_lists([words.get(paint)])

    def _replacement(self, found):
        index = self.order[found.lastindex - 1]
        self.matched_words.add(index)
        return self.words[index][1].replace("\n", "\r")

    def walk(self, lottie):
        layers = lottie_convert._layers(lottie)
        self.new_letters = set()
        slots = lottie.get("slots") or {}
        colour_slots, gradient_slots, text_slots = set(), {}, set()
        for layer in layers:
            if layer.get("ty") == SOLID and HEX.fullmatch(layer.get("sc") or ""):
                values = list(_channels(layer["sc"]))
                before = list(values)
                self.colour_lists_at_255(values)
                if values != before:
                    layer["sc"] = _hex(values)
            elif layer.get("ty") == TEXT:
                text = layer["t"]
                sid = text["d"].get("sid")
                if sid in slots:
                    text_slots.add(sid)
                else:
                    self.document(text["d"])
                for animator in text.get("a") or []:
                    for paint in ("fc", "sc"):
                        self._painted((animator.get("a") or {}).get(paint), slots, colour_slots)
            elif layer.get("ty") == SOUND:
                self.warnings.add("The animation has sound, which keeps its own speed.")
            for style in layer.get("sy") or []:
                self._painted(style.get("c"), slots, colour_slots)
            for part in lottie_convert._parts(layer):
                kind = part.get("ty")
                if kind in ("fl", "st") and "c" in part:
                    self._painted(part["c"], slots, colour_slots)
                elif kind in GRADIENTS and "g" in part:
                    gradient = part["g"]
                    sid = gradient["k"].get("sid") or gradient.get("sid")
                    if sid in slots:
                        gradient_slots[sid] = gradient["p"]
                    else:
                        self.gradient(gradient["p"], gradient["k"])
                elif kind == COLOUR_CONTROL and isinstance(part.get("v"), dict):
                    self._painted(part["v"], slots, colour_slots)
                if isinstance(part.get("x"), str) and "k" in part:
                    self.warnings.add("The animation has expressions, which may set colours or words of their own.")
        for sid in sorted(colour_slots):
            self.property(slots[sid].get("p"))
        for sid, stops in sorted(gradient_slots.items()):
            value = slots[sid]["p"]
            self.gradient(value.get("p", stops), value["k"] if "p" in value else value)
        for sid in sorted(text_slots):
            self.document(slots[sid]["p"])
        if self.new_letters:
            self._check_letters(lottie)

    def _painted(self, part, slots, colour_slots):
        if isinstance(part, dict) and part.get("sid") in slots:
            colour_slots.add(part["sid"])
        self.property(part, slots)

    def colour_lists_at_255(self, values):
        """A solid layer's colour, which is always whole channels."""
        now = tuple(values)
        self.colours_before.add(_hex(now))
        index = self.match(now)
        if index is not None:
            now = self.wanted[index][1]
            values[:] = now
            self.matched_colours.add(index)
            self.colours_changed += 1
        self.colours[_hex(now)] += 1

    def _check_letters(self, lottie):
        """A file that carries letter shapes must carry those the new words bring in."""
        if not lottie.get("chars"):
            self.warnings.add("The words are drawn with the player's own font, which this file does not carry.")
            return
        fonts = {f["fName"]: (f["fFamily"], f.get("fStyle")) for f in (lottie.get("fonts") or {}).get("list", [])}
        carried = {(g["fFamily"], g.get("style"), g["ch"]) for g in lottie["chars"]}
        missing = set()
        for name, char in self.new_letters:
            family, style = fonts.get(name, (name, None))
            if char and lottie_file._is_drawn(char) and (family, style, char) not in carried:
                missing.add(f"{char!r} in {family}")
        if missing:
            raise Stop("animation.missing-font", f"the file has no shape for {', '.join(sorted(missing))}",
                       "use letters the animation already has, or export it again with all the glyphs")

    def check_all_were_there(self):
        for index, (old, _) in enumerate(self.wanted):
            if index not in self.matched_colours:
                have = ", ".join(sorted(self.colours_before)) or "none"
                raise Stop("settings.not-found", f"#{bytes(old).hex()} is not in the animation. Its colours are: {have}",
                           "name one of those, or raise tolerance")
        for index, (old, _) in enumerate(self.words):
            if index not in self.matched_words:
                have = " | ".join(dict.fromkeys(self.texts_before)) or "none, so its words may be drawn shapes"
                raise Stop("settings.not-found", f"no text layer has {old!r}. The texts are: {have}",
                           "copy the words as they are written, with the same capitals")


def _is_numbers(value):
    return isinstance(value, list) and bool(value) and all(isinstance(v, (int, float)) for v in value)


def _seen(values, scale):
    return tuple(min(255, max(0, round(v * 255 / scale))) for v in values[:3])


def _hex(colour):
    return "#%02x%02x%02x" % tuple(int(v) for v in colour)


def _tidy(number):
    number = round(number, 4)
    return int(number) if number == int(number) else number


def _change_speed(lottie, speed, sticker):
    layers = lottie_convert._layers(lottie)
    assets = lottie.get("assets") or []
    if sticker and lottie["fr"] == lottie_convert.SPEED:    # Telegram takes 60 frames a second, so move the keyframes
        rates = [asset.get("fr") for asset in assets]
        lottie_convert._retime(lottie, 1 / speed)
        for asset, rate in zip(assets, rates):
            if rate is not None:
                asset["fr"] = rate
        for part in lottie_convert._parts(lottie.get("slots")):
            for key in part.get("k") if isinstance(part.get("k"), list) else []:
                if isinstance(key, dict) and "t" in key:
                    key["t"] = _tidy(key["t"] / speed)
    else:
        lottie["fr"] = _tidy(lottie["fr"] * speed)
        for asset in assets:
            if asset.get("fr"):
                asset["fr"] = _tidy(asset["fr"] * speed)
    for layer in layers:                        # time remapping is written in seconds, which now pass differently
        remap = layer.get("tm")
        if isinstance(remap, dict):
            if isinstance(remap.get("k"), (int, float)):
                remap["k"] = _tidy(remap["k"] / speed)
            for key in remap.get("k") if isinstance(remap.get("k"), list) else []:
                if isinstance(key, dict):
                    for end in ("s", "e"):
                        if end in key:
                            key[end] = [_tidy(v / speed) for v in key[end]] if isinstance(key[end], list) else _tidy(key[end] / speed)
                elif isinstance(key, (int, float)):
                    remap["k"] = [_tidy(v / speed) for v in remap["k"]]
                    break


def _check_size(path):
    with zipfile.ZipFile(path) as archive:
        if sum(info.file_size for info in archive.infolist()) > LARGEST_PACKAGE:
            raise Stop("animation.too-large", "the package unpacks to more than 200 MB",
                       "it is probably damaged; export it again")


def _has_themes(path):
    with zipfile.ZipFile(path) as archive:
        return any(name.split("/")[0] in ("themes", "t") and name.endswith(".json") for name in archive.namelist())


def _load(path, package):
    """Every animation in the file, by its name in a package."""
    if not package:
        return {"": lottie_file.load(path)[0]}
    main = lottie_file.load(path)[0]        # the one the package opens with
    with zipfile.ZipFile(path) as archive:
        lotties = {name: json.loads(archive.read(name)) for name in archive.namelist()
                   if name.endswith(".json") and name.split("/")[0] in ("animations", "a")}
    return dict(sorted(lotties.items(), key=lambda item: item[1] != main))


def _save(out, path, lotties, package, sticker):
    if package:
        with zipfile.ZipFile(path) as archive:
            files = {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}
        files.update((name, lottie_convert._json(lottie)) for name, lottie in lotties.items())
        data = lottie_convert._zip(files)
    else:
        lottie = lotties[""]
        data = gzip.compress(lottie_convert._json(lottie), 9, mtime=0) if sticker else lottie_convert._json(lottie)
    with open(out, "wb") as f:
        f.write(data)
