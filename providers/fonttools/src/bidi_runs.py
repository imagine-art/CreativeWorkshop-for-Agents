"""Order one line of mixed directions into runs of one direction each, as Unicode's bidirectional algorithm does.

It wraps python-bidi's older module, `bidi.algorithm`, the one providers/robust-video-matting/src/title.py uses.
That module predates two parts Unicode 6.3 added to the algorithm: the bracket-pair rule is applied here, between
its weak and neutral rules, and lines with isolates are refused rather than laid out wrong."""
import functools
import unicodedata

import bidi as _engine     # python-bidi's complete engine, in Rust: its Unicode data is newer than Python's
from bidi import algorithm as _bidi
from bidi.mirror import MIRRORED

ISOLATES = "\u2066\u2067\u2068\u2069"
# the pairs of Unicode's BidiMirroring.txt 15.0, the version of Python 3.12's data, that python-bidi's table lacks
NEWER_MIRRORS = (
    (0x221F, 0x2BFE), (0x2220, 0x29A3), (0x2221, 0x299B), (0x2222, 0x29A0), (0x2224, 0x2AEE), (0x2245, 0x224C),
    (0x22B8, 0x27DC), (0x27CB, 0x27CD), (0x29A4, 0x29A5), (0x29A8, 0x29A9), (0x29AA, 0x29AB), (0x29AC, 0x29AD),
    (0x29AE, 0x29AF), (0x29E8, 0x29E9), (0x2A7B, 0x2A7C), (0x2A85, 0x2A86), (0x2A87, 0x2A88), (0x2A89, 0x2A8A),
    (0x2A8D, 0x2A8E), (0x2A8F, 0x2A90), (0x2A9D, 0x2A9E), (0x2A9F, 0x2AA0), (0x2AB1, 0x2AB2), (0x2AB5, 0x2AB6),
    (0x2AB7, 0x2AB8), (0x2AB9, 0x2ABA), (0x2AC7, 0x2AC8), (0x2AC9, 0x2ACA), (0x2ACB, 0x2ACC), (0x2E55, 0x2E56),
    (0x2E57, 0x2E58), (0x2E59, 0x2E5A), (0x2E5B, 0x2E5C)
)
MIRRORS = {**MIRRORED, **{chr(a): chr(b) for a, b in NEWER_MIRRORS}, **{chr(b): chr(a) for a, b in NEWER_MIRRORS}}
EQUIVALENT = {"\u2329": "\u3008", "\u232a": "\u3009"}     # brackets pair by their canonical equivalents (BD16)
# one character of each bidi class, none of them in the probe lines, which tell the classes apart when the Rust engine
# orders them (whitespace orders as other neutrals do, apart from trailing whitespace)
CLASSES = {"L": "b", "R": "\u05d1", "AL": "\u062a", "EN": "3", "ES": "-", "ET": "%", "AN": "\u0663", "CS": ".",
           "NSM": "\u0300", "BN": "\u200b", "ON": "!"}
PROBES = ("X", "X\u05d0", "aX", "\u05d0X", "X1+2", "aX\u05d0", "a X \u0661", "\u05d0 1X2", "\u05d0 \u0661X\u0662", "1X2",
          "\u0661X\u0662", "\u05d0X1", "\u0628X1", "aX1", "1X", "\u05d0X ", "X \u05d0", "a X\u05d0", "\u05d0 1X$", "\u05d0X\u05d0")


def _ordering(char):
    """How the Rust engine orders char in each probe line, as written and with each base direction, with char shown
    as X (None where it drew a mirrored form instead), and each line's base level."""
    seen = []
    for probe in PROBES:
        line = probe.replace("X", char)
        for base in (None, "L", "R"):
            shown = _engine.get_display(line, base_dir=base)
            seen.append(shown.replace(char, "X") if char in shown else None)
        seen.append(_engine.get_base_level(line))
    return tuple(seen)


@functools.lru_cache(maxsize=None)
def _orderings():
    return {_ordering(char): char for char in CLASSES.values()}


@functools.lru_cache(maxsize=None)
def _stand_in(char):
    """A character python-bidi's older module knows that goes the same way as char, a code point newer than Python's
    Unicode data, which a newer font can draw; None if none does. It is the character of CLASSES that the Rust
    engine orders as it orders char. Tried on every code point Python 3.12 knows, it finds Python's class for all
    but the probe lines' own characters, whitespace (found as other neutrals) and six that Unicode 16 moved to
    another class (found in the new one)."""
    if 0x20A0 <= ord(char) <= 0x20CF:
        return "%"              # Unicode's class for currency signs still to come
    return _orderings().get(_ordering(char))


def is_mark(char):
    """A combining mark (nonspacing, spacing or enclosing), a newer one included: a code point Python's data does not
    know that the Rust engine orders as a nonspacing mark."""
    category = unicodedata.category(char)
    return category in ("Mn", "Mc", "Me") or (category == "Cn" and _stand_in(char) == CLASSES["NSM"])


def _bracket_types(text, runs, kept):
    """The direction, L or R, that the bracket-pair rule (UAX #9 BD16 and N0) gives each bracket it pairs, by index,
    or None when a run holds more than 63 open brackets at once, where BD16 stops pairing. kept lists (index, type,
    embedding level) after the weak rules, in logical order; runs are the module's level runs over it."""
    strong = {"L": "L", "R": "R", "AL": "R", "EN": "R", "AN": "R"}       # N0 counts numbers as right to left
    decided = {}
    for run in runs:
        chars = kept[run["start"]:run["start"] + run["length"]]
        if not chars:
            continue
        level = chars[0][2]
        embedding = "R" if level % 2 else "L"
        types = [strong.get(kind) for _, kind, _ in chars]
        stack, pairs = [], []
        for position, (index, kind, _) in enumerate(chars):
            char = text[index]
            if kind != "ON":
                continue        # only a bracket still neutral pairs (BD14, BD15): an override makes it a letter
            if unicodedata.category(char) == "Ps" and char in MIRRORS:
                if len(stack) == 63:
                    return None
                stack.append((EQUIVALENT.get(MIRRORS[char], MIRRORS[char]), position))
            elif unicodedata.category(char) == "Pe":
                for depth in range(len(stack) - 1, -1, -1):
                    if stack[depth][0] == EQUIVALENT.get(char, char):
                        pairs.append((stack[depth][1], position))
                        del stack[depth:]
                        break
        for opening, closing in sorted(pairs):
            inside = {kind for kind in types[opening + 1:closing] if kind}
            if embedding in inside:                                     # N0 b
                pair = embedding
            elif inside:                                                # N0 c: the context before the opening bracket
                before = next((kind for kind in reversed(types[:opening]) if kind), run["sor"])
                pair = before
            else:                                                       # N0 d: left to the neutral rules
                continue
            types[opening] = types[closing] = pair       # a later pair sees these as strong (N0)
            decided[chars[opening][0]] = decided[chars[closing][0]] = pair
    return decided


def visual_runs(text, hidden=lambda char: False):
    """The runs of one line as (level, start, end), from left to right. Each text[start:end] is in logical order, an
    odd level reads from the right, and the runs cover the whole text. Characters the algorithm removes (boundary
    neutrals such as the zero-width non-joiner, and the embedding and override controls) join the run of the nearest
    kept character before them, or the first run of the line when none comes before them, so they still reach
    HarfBuzz with their neighbours. Lines python-bidi cannot order are refused: those with isolates, those nested
    past its deepest level, those with more brackets open at once than BD16 pairs, and those with a character newer
    than Python's Unicode data whose class cannot be told. hidden says which characters draw nothing."""
    if any(char in ISOLATES for char in text):
        raise ValueError("direction isolates (U+2066 to U+2069) are not supported yet. Remove them, or use the "
                         "embedding controls U+202A to U+202E")
    unknown = {char: "\u200b" if hidden(char) else _stand_in(char)      # a hidden one counts as boundary neutral
               for char in text if unicodedata.bidirectional(char) == ""}
    if None in unknown.values():
        raise ValueError("these characters are newer than the tool's Unicode data, and it cannot tell which way "
                         f"they go: {''.join(char for char, stand_in in unknown.items() if stand_in is None)!r}. "
                         "Leave them out")
    probe = "".join(unknown.get(char, char) for char in text)
    storage = _bidi.get_empty_storage()
    storage["base_level"] = _bidi.get_base_level(probe)
    storage["base_dir"] = ("L", "R")[storage["base_level"]]
    _bidi.get_embedding_levels(probe, storage)
    for index, char in enumerate(storage["chars"]):
        char["index"] = index
    _bidi.explicit_embed_and_overrides(storage)
    if any(char["level"] >= 60 for char in storage["chars"]):
        # the module stops at level 61, where Unicode 6.3 and later go on to 125, so the two can differ from 60 up
        raise ValueError("the line nests direction controls more deeply than the tool supports. Use fewer of the "
                         "controls U+202A to U+202E")
    _bidi.resolve_weak_types(storage)
    kept = [(char["index"], char["type"], char["level"]) for char in storage["chars"]]
    decided = _bracket_types(text, [dict(run) for run in storage["runs"]], kept)
    if decided is None:
        raise ValueError("the line has more than 63 brackets open at once, more than Unicode's bracket rule pairs. "
                         "Use fewer nested brackets")
    after = None        # (direction, level) of the bracket just before, for the marks that follow it
    for char in storage["chars"]:
        if char["index"] in decided:
            after = (decided[char["index"]], char["level"])
            char["type"] = after[0]
        elif after and char["orig"] == "NSM" and char["level"] == after[1]:
            char["type"] = after[0]     # a mark after a bracket, in its run, takes the bracket's direction (N0)
        else:
            after = None
    _bidi.resolve_neutral_types(storage, False)
    _bidi.resolve_implicit_levels(storage, False)
    _bidi.reorder_resolved_levels(storage, False)

    # a run grows only by logical neighbours among the kept characters, so a removed character between two letters
    # (a soft hyphen, a joiner) does not split them
    rank = {index: number for number, index in enumerate(sorted(char["index"] for char in storage["chars"]))}
    runs = []       # [level, first index, last index], in visual order
    for char in storage["chars"]:
        level, index = char["level"], char["index"]
        step = -1 if level % 2 else 1
        if runs and runs[-1][0] == level and rank[index] == rank[runs[-1][2]] + step:
            runs[-1][2] = index
        else:
            runs.append([level, index, index])
    if not runs:        # nothing but removed characters
        return [(storage["base_level"], 0, len(text))]

    owner = {}
    for number, (_, first, last) in enumerate(runs):
        for index in range(min(first, last), max(first, last) + 1):
            owner[index] = number
    current = owner[min(owner)]
    spans = [[min(first, last), max(first, last) + 1] for _, first, last in runs]
    for index in range(len(text)):
        if index in owner:
            current = owner[index]
        else:
            spans[current][0] = min(spans[current][0], index)
            spans[current][1] = max(spans[current][1], index + 1)
    return [(level, start, end) for (level, _, _), (start, end) in zip(runs, spans)]
