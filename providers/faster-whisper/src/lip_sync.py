"""Speech word timings -> timed mouth-shape (viseme) cues for character animation.

Uses the standard 9-shape Preston Blair / Rhubarb-compatible viseme set:
  X  Closed rest mouth (silence / pauses)
  A  Closed lips pressed together (P, B, M)
  B  Slightly open mouth, clenched teeth (most consonants: K, S, T, D, N, R, and short/long I)
  C  Open mouth (mid vowels: EH, AE, UH, ER)
  D  Wide-open mouth (low open vowels: AA, AI)
  E  Slightly rounded open mouth (O, AO, AW)
  F  Puckered rounded lips (OO, UW, W)
  G  Upper teeth on lower lip (F, V); collapses to B when extended_shapes is false
  H  Tongue raised behind upper teeth (L); collapses to C when extended_shapes is false

Supported range: English speech written in the Latin script (a-z, with accents folded),
plus decimal digits in any script, which are read as English number words. Words with
letters from any other script are not guessed: they keep their time span as a closed
rest mouth (X) marked "unknown", and are listed in a warning (or stop the run).
"""
from __future__ import annotations

import unicodedata

VALID_EXPORT_FORMATS = ("none", "tsv", "dat", "all")
VALID_ON_UNSUPPORTED = ("warn", "error")

# The declared supported range, reported in every result.
SUPPORTED_LANGUAGES = ("en",)
SUPPORTED_SCRIPTS = ("Latin",)
SUPPORTED_RANGE = "English speech written in the Latin script, plus decimal digits in any script"


class UnsupportedWordsError(ValueError):
    """Raised when on_unsupported is 'error' and some words are outside the supported range."""

    def __init__(self, words: list[str]):
        self.words = list(words)
        listed = ", ".join(repr(w) for w in self.words)
        super().__init__((
            f"{len(self.words)} word(s) are outside the supported range ({SUPPORTED_RANGE}): {listed}",
            "use an English recording, or set on_unsupported to warn to keep these words as a closed rest mouth marked unknown",
        ))

VISEME_LEGEND = {
    "X": "Closed rest mouth during silence or pauses",
    "A": "Closed pressed lips (P, B, M)",
    "B": "Slightly open mouth with clenched teeth (K, S, T, D, N, R, I/EE)",
    "C": "Open mouth (EH, AE, UH, ER)",
    "D": "Wide-open mouth (AA, AI, open A)",
    "E": "Slightly rounded open mouth (O, AO, AW)",
    "F": "Puckered rounded lips (OO, UW, W)",
    "G": "Upper teeth touching lower lip (F, V)",
    "H": "Tongue raised behind upper teeth (L)",
}

# Relative acoustic duration weights used to allocate time across visemes in a word.
VISEME_WEIGHTS = {
    "A": 0.7,
    "B": 0.9,
    "C": 1.5,
    "D": 1.7,
    "E": 1.6,
    "F": 1.5,
    "G": 1.0,
    "H": 1.0,
    "X": 1.0,
}

EXTENDED_FALLBACK = {"G": "B", "H": "C"}

# High-frequency English words whose pronunciation diverges from spelling.
IRREGULAR_WORDS = {
    "a": ("C",),
    "all": ("E", "H"),
    "america": ("C", "A", "C", "B", "B", "C"),
    "americans": ("C", "A", "C", "B", "B", "C", "B"),
    "an": ("C", "B"),
    "and": ("C", "B"),
    "are": ("D", "B"),
    "ask": ("C", "B"),
    "be": ("A", "B"),
    "been": ("A", "B"),
    "build": ("A", "B", "H", "B"),
    "busy": ("A", "B"),
    "by": ("A", "D", "B"),
    "can": ("B", "C", "B"),
    "could": ("B", "F", "B"),
    "country": ("B", "C", "B"),
    "do": ("B", "F"),
    "does": ("B", "C", "B"),
    "done": ("B", "C", "B"),
    "eight": ("C", "B"),
    "enough": ("B", "C", "G"),
    "eye": ("D", "B"),
    "eyes": ("D", "B"),
    "fellow": ("G", "C", "H", "E"),
    "for": ("G", "E", "B"),
    "four": ("G", "E", "B"),
    "from": ("G", "B", "C", "A"),
    "future": ("G", "B", "F", "B", "C", "B"),
    "give": ("B", "G"),
    "go": ("B", "E"),
    "have": ("B", "C", "G"),
    "he": ("B",),
    "her": ("B", "C", "B"),
    "here": ("B", "C", "B"),
    "honest": ("D", "B", "C", "B"),
    "hour": ("D", "F", "B"),
    "how": ("B", "D", "F"),
    "i": ("D", "B"),
    "island": ("D", "B", "H", "C", "B"),
    "knew": ("B", "F"),
    "knife": ("B", "D", "B", "G"),
    "knight": ("B", "D", "B"),
    "know": ("B", "E"),
    "laugh": ("H", "C", "G"),
    "live": ("H", "B", "G"),
    "love": ("H", "C", "G"),
    "me": ("A", "B"),
    "move": ("A", "F", "G"),
    "my": ("A", "D", "B"),
    "nature": ("B", "C", "B", "C", "B"),
    "no": ("B", "E"),
    "not": ("B", "D", "B"),
    "now": ("B", "D", "F"),
    "ocean": ("E", "B", "C", "B"),
    "of": ("C", "G"),
    "one": ("F", "C", "B"),
    "only": ("E", "B", "H", "B"),
    "our": ("D", "F", "B"),
    "people": ("A", "B", "A", "H"),
    "phone": ("G", "E", "B"),
    "photo": ("G", "E", "B", "E"),
    "put": ("A", "F", "B"),
    "said": ("B", "C", "B"),
    "says": ("B", "C", "B"),
    "she": ("B",),
    "should": ("B", "F", "B"),
    "so": ("B", "E"),
    "some": ("B", "C", "A"),
    "sugar": ("B", "F", "B", "C", "B"),
    "sure": ("B", "F", "B"),
    "the": ("B", "C"),
    "their": ("B", "C", "B"),
    "there": ("B", "C", "B"),
    "they": ("B", "C", "B"),
    "though": ("B", "E"),
    "thought": ("B", "E", "B"),
    "through": ("B", "F"),
    "to": ("B", "F"),
    "two": ("B", "F"),
    "was": ("F", "C", "B"),
    "water": ("F", "E", "B", "C", "B"),
    "we": ("F", "B"),
    "were": ("F", "C", "B"),
    "what": ("F", "C", "B"),
    "where": ("F", "C", "B"),
    "who": ("B", "F"),
    "whose": ("B", "F", "B"),
    "woman": ("F", "F", "A", "C", "B"),
    "women": ("F", "B", "A", "C", "B"),
    "would": ("F", "F", "B"),
    "write": ("B", "D", "B"),
    "wrong": ("B", "E", "B"),
    "you": ("B", "F"),
    "your": ("B", "E", "B"),
}

DIGIT_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

TEENS = {
    10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
    15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen", 19: "nineteen",
}

TENS = {
    2: "twenty", 3: "thirty", 4: "forty", 5: "fifty",
    6: "sixty", 7: "seventy", 8: "eighty", 9: "ninety",
}

# Ordered longest-match-first grapheme patterns for Latin-script words.
MULTIGRAPH_RULES = (
    ("tion", ("B", "C", "B")),
    ("sion", ("B", "C", "B")),
    ("ture", ("B", "C", "B")),
    ("ough", ("E",)),
    ("ould", ("F", "B")),
    ("ight", ("D", "B")),
    ("igh", ("D", "B")),
    ("tch", ("B",)),
    ("sch", ("B",)),
    ("eau", ("E",)),
    ("ph", ("G",)),
    ("qu", ("B", "F")),
    ("wh", ("F",)),
    ("th", ("B",)),
    ("sh", ("B",)),
    ("ch", ("B",)),
    ("ck", ("B",)),
    ("ng", ("B",)),
    ("dg", ("B",)),
    ("gh", ()),
    ("oo", ("F",)),
    ("ew", ("F",)),
    ("ue", ("F",)),
    ("ui", ("F",)),
    ("ou", ("D", "F")),
    ("ow", ("D", "F")),
    ("aw", ("E",)),
    ("au", ("E",)),
    ("oa", ("E",)),
    ("oe", ("E",)),
    ("oi", ("E", "B")),
    ("oy", ("E", "B")),
    ("ai", ("C", "B")),
    ("ay", ("C", "B")),
    ("ei", ("C", "B")),
    ("ey", ("C", "B")),
    ("ea", ("B",)),
    ("ee", ("B",)),
    ("ie", ("B",)),
    ("ar", ("D", "B")),
    ("or", ("E", "B")),
    ("er", ("C", "B")),
    ("ir", ("C", "B")),
    ("ur", ("C", "B")),
)

SINGLE_LATIN = {
    "a": "D", "b": "A", "c": "B", "d": "B", "e": "C",
    "f": "G", "g": "B", "h": "B", "i": "B", "j": "B",
    "k": "B", "l": "H", "m": "A", "n": "B", "o": "E",
    "p": "A", "q": "B", "r": "B", "s": "B", "t": "B",
    "u": "C", "v": "G", "w": "F", "x": "B", "y": "B",
    "z": "B",
}

# Latin letters that Unicode does not split into a base letter and an accent.
_LATIN_FOLDS = str.maketrans({
    "ß": "ss", "æ": "ae", "œ": "oe", "ø": "o", "ð": "d", "þ": "th", "ł": "l",
    "đ": "d", "ħ": "h", "ı": "i", "ŋ": "ng",
})

_LATIN_VOWELS = frozenset("aeiouy")


def validate_settings(settings: dict) -> dict:
    """Validate and normalize lip-sync settings; raise ValueError with (message, fix) on error."""
    fps = float(settings.get("fps", 24.0))
    if not (1.0 <= fps <= 120.0):
        raise ValueError(("fps must be between 1 and 120", "use a frame rate such as 24, 25, 30 or 60"))

    min_hold = float(settings.get("min_hold", 0.04))
    if not (0.01 <= min_hold <= 0.5):
        raise ValueError(("min_hold must be between 0.01 and 0.5 seconds", "use a value such as 0.04"))

    silence_threshold = float(settings.get("silence_threshold", 0.12))
    if not (0.02 <= silence_threshold <= 2.0):
        raise ValueError(("silence_threshold must be between 0.02 and 2.0 seconds", "use a value such as 0.12"))

    extended_shapes = bool(settings.get("extended_shapes", True))

    export_format = str(settings.get("export_format", "none")).strip().lower()
    if export_format not in VALID_EXPORT_FORMATS:
        raise ValueError((
            f"unknown export_format {export_format!r}",
            "use none, tsv, dat or all",
        ))

    on_unsupported = str(settings.get("on_unsupported", "warn")).strip().lower()
    if on_unsupported not in VALID_ON_UNSUPPORTED:
        raise ValueError((
            f"unknown on_unsupported {on_unsupported!r}",
            "use warn to keep going with a warning, or error to stop",
        ))

    return {
        "language": str(settings.get("language", "auto")).strip().lower(),
        "fps": fps,
        "min_hold": min_hold,
        "silence_threshold": silence_threshold,
        "extended_shapes": extended_shapes,
        "export_format": export_format,
        "on_unsupported": on_unsupported,
    }


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _digit_value(ch: str) -> int | None:
    """Decimal value of an ASCII or Unicode decimal digit (for example Arabic-Indic ١), else None."""
    if "0" <= ch <= "9":
        return ord(ch) - ord("0")
    try:
        return unicodedata.decimal(ch)
    except (TypeError, ValueError):
        return None


def _ascii_digits(token: str) -> str | None:
    """Return token rewritten with ASCII digits, or None when it is not all decimal digits."""
    if not token:
        return None
    out = []
    for ch in token:
        value = _digit_value(ch)
        if value is None:
            return None
        out.append(str(value))
    return "".join(out)


def _expand_digits(token: str) -> list[str]:
    ascii_token = _ascii_digits(token)
    if ascii_token is None:
        return [token]
    value = int(ascii_token)
    if 10 <= value <= 19:
        return [TEENS[value]]
    if 20 <= value <= 99:
        tens_part = TENS[value // 10]
        ones = value % 10
        return [tens_part, DIGIT_WORDS[str(ones)]] if ones else [tens_part]
    return [DIGIT_WORDS[ch] for ch in ascii_token]


def _collapse(shapes: list[str], extended_shapes: bool) -> list[str]:
    out: list[str] = []
    for shape in shapes:
        mapped = shape if extended_shapes else EXTENDED_FALLBACK.get(shape, shape)
        if not out or out[-1] != mapped:
            out.append(mapped)
    return out


def _latin_word_to_visemes(word: str) -> list[str]:
    if word in IRREGULAR_WORDS:
        return list(IRREGULAR_WORDS[word])

    out: list[str] = []
    i = 0
    n = len(word)

    # Silent-letter word openings.
    if word.startswith(("kn", "gn", "wr", "ps")):
        out.append("B")
        i = 2

    while i < n:
        remaining = word[i:]
        # Silent trailing 'e' after consonant when an earlier vowel exists (e.g. "make", "time").
        if i == n - 1 and word[i] == "e" and n >= 3 and word[i - 1] not in _LATIN_VOWELS:
            if any(ch in _LATIN_VOWELS for ch in word[:i]):
                break
        # Silent trailing 'b' in '-mb' (e.g. "lamb", "climb").
        if remaining == "mb" and n >= 3:
            out.append("A")
            break
        # Syllabic '-le' at word end (e.g. "table", "little").
        if remaining == "le" and i > 0 and word[i - 1] not in _LATIN_VOWELS:
            out.append("H")
            break

        matched = False
        for pattern, shapes in MULTIGRAPH_RULES:
            if remaining.startswith(pattern):
                out.extend(shapes)
                i += len(pattern)
                matched = True
                break
        if matched:
            continue

        ch = word[i]
        if ch in SINGLE_LATIN:
            out.append(SINGLE_LATIN[ch])
        i += 1

    return out or ["C"]


def _classify_word(text: str) -> tuple[str, list[str]]:
    """Return (kind, parts) for a word token.

    kind is "supported" with Latin letter / ASCII digit parts, "unsupported" when the
    word holds letters or symbols outside the supported range, or "empty" when the
    token is only punctuation.
    """
    cleaned = _strip_accents(text).lower().strip().translate(_LATIN_FOLDS)
    parts: list[str] = []
    unsupported = False
    current = ""
    current_kind = ""
    for ch in cleaned:
        digit = _digit_value(ch)
        if "a" <= ch <= "z":
            kind, piece = "latin", ch
        elif digit is not None:
            kind, piece = "digit", str(digit)
        elif unicodedata.category(ch)[0] in ("P", "Z") or ch in "'_\u2019":
            kind, piece = "sep", ""
        else:
            kind, piece = "other", ""
            unsupported = True
        if kind in ("latin", "digit"):
            if current and current_kind != kind:
                parts.append(current)
                current = ""
            current += piece
            current_kind = kind
        elif current:
            parts.append(current)
            current = ""
            current_kind = ""
    if current:
        parts.append(current)
    if unsupported:
        return "unsupported", parts
    if not parts:
        return "empty", []
    return "supported", parts


def word_support(text: str) -> str:
    """'supported', 'unsupported' or 'empty' for a word token."""
    return _classify_word(text)[0]


def word_to_visemes(text: str, *, extended_shapes: bool = True) -> list[str]:
    """Map a spoken word token to an ordered list of Preston Blair / Rhubarb viseme codes.

    Words outside the supported range (English / Latin script) get no invented shapes;
    they return a single closed rest shape "X".
    """
    kind, parts = _classify_word(text)
    if kind == "unsupported":
        return ["X"]
    if kind == "empty":
        return []

    raw: list[str] = []
    for part in parts:
        if part.isdigit():
            for spoken_num in _expand_digits(part):
                raw.extend(_latin_word_to_visemes(spoken_num))
        else:
            raw.extend(_latin_word_to_visemes(part))

    return _collapse(raw, extended_shapes)


def _allocate_word_cues(visemes: list[str], start: float, end: float) -> list[dict]:
    """Distribute [start, end] across visemes proportionally to acoustic duration weights."""
    if not visemes or end <= start:
        return []
    weights = [VISEME_WEIGHTS.get(v, 1.0) for v in visemes]
    total_weight = sum(weights)
    duration = end - start
    cues: list[dict] = []
    cursor = start
    acc_weight = 0.0
    for idx, (viseme, weight) in enumerate(zip(visemes, weights)):
        acc_weight += weight
        next_t = end if idx == len(visemes) - 1 else round(start + duration * (acc_weight / total_weight), 3)
        next_t = max(cursor, min(end, next_t))
        if next_t > cursor:
            cues.append({"start": round(cursor, 3), "end": round(next_t, 3), "viseme": viseme})
            cursor = next_t
    if not cues:
        cues.append({"start": round(start, 3), "end": round(end, 3), "viseme": visemes[0]})
    return cues


def _coalesce(cues: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for cue in cues:
        if cue["end"] <= cue["start"]:
            continue
        if (merged and merged[-1]["viseme"] == cue["viseme"]
                and bool(merged[-1].get("unknown")) == bool(cue.get("unknown"))):
            merged[-1]["end"] = cue["end"]
        else:
            merged.append(dict(cue))
    return merged


def smooth_cues(cues: list[dict], min_hold: float) -> list[dict]:
    """Merge cues shorter than min_hold into their dominant neighbor while keeping timeline contiguous."""
    items = _coalesce(cues)
    if len(items) <= 1 or min_hold <= 0:
        return items

    changed = True
    while changed and len(items) > 1:
        changed = False
        # Pick the shortest cue below min_hold first so smoothing is order-independent.
        short_idx = None
        short_dur = min_hold
        for idx, cue in enumerate(items):
            if cue.get("unknown"):
                continue
            # A cue bounded by unknown words or the ends of the track must stay in place.
            if ((idx == 0 or items[idx - 1].get("unknown"))
                    and (idx + 1 == len(items) or items[idx + 1].get("unknown"))):
                continue
            dur = cue["end"] - cue["start"]
            if dur < short_dur - 1e-9:
                short_dur = dur
                short_idx = idx
        if short_idx is None:
            break

        left = items[short_idx - 1] if short_idx > 0 else None
        right = items[short_idx + 1] if short_idx + 1 < len(items) else None
        cue = items[short_idx]

        # Unknown spans keep their exact time, so never stretch them over a neighbour.
        left_ok = left is not None and not left.get("unknown")
        right_ok = right is not None and not right.get("unknown")
        # Choose neighbor: prefer non-rest neighbor when absorbing a speech shape; otherwise longer neighbor.
        if not left_ok:
            right["start"] = cue["start"]
        elif not right_ok:
            left["end"] = cue["end"]
        else:
            left_dur = left["end"] - left["start"]
            right_dur = right["end"] - right["start"]
            if cue["viseme"] != "X" and (left["viseme"] == "X") != (right["viseme"] == "X"):
                if left["viseme"] != "X":
                    left["end"] = cue["end"]
                else:
                    right["start"] = cue["start"]
            elif left_dur >= right_dur:
                left["end"] = cue["end"]
            else:
                right["start"] = cue["start"]

        items.pop(short_idx)
        items = _coalesce(items)
        changed = True

    return items


def words_to_cues(
    words: list[tuple[str, float, float]],
    duration: float,
    *,
    fps: float = 24.0,
    min_hold: float = 0.04,
    silence_threshold: float = 0.12,
    extended_shapes: bool = True,
    unsupported_words: list[str] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Convert [(text, start, end)] word timings into smoothed cues and per-word breakdown.

    Words outside the supported range keep their time span as a closed rest mouth (X)
    marked "unknown"; their text is appended to unsupported_words when given.
    """
    total_duration = round(max(0.0, float(duration)), 3)
    raw_cues: list[dict] = []
    word_entries: list[dict] = []

    cursor = 0.0
    for text, w_start, w_end in words:
        w_start = round(max(cursor, float(w_start)), 3)
        w_end = round(max(w_start, min(total_duration, float(w_end))), 3) if total_duration > 0 else round(max(w_start, float(w_end)), 3)
        support = word_support(text)
        unknown = support == "unsupported"
        visemes = word_to_visemes(text, extended_shapes=extended_shapes)
        if not visemes or w_end <= w_start:
            continue
        if unknown and unsupported_words is not None:
            unsupported_words.append(text.strip())

        gap = w_start - cursor
        if not raw_cues:
            if w_start > 0.0:
                raw_cues.append({"start": 0.0, "end": w_start, "viseme": "X"})
        elif gap >= silence_threshold:
            raw_cues.append({"start": round(cursor, 3), "end": w_start, "viseme": "X"})
        elif gap > 0.0 and raw_cues[-1].get("unknown"):
            # Keep an unknown word's span exact instead of stretching it over the gap.
            raw_cues.append({"start": round(cursor, 3), "end": w_start, "viseme": "X"})
        elif gap > 0.0:
            raw_cues[-1]["end"] = w_start

        allocated = _allocate_word_cues(visemes, w_start, w_end)
        if unknown:
            for cue in allocated:
                cue["unknown"] = True
        raw_cues.extend(allocated)
        entry = {
            "text": text.strip(),
            "start": w_start,
            "end": w_end,
            "visemes": [c["viseme"] for c in allocated],
        }
        if unknown:
            entry["supported"] = False
        word_entries.append(entry)
        cursor = w_end

    if not raw_cues:
        if total_duration > 0.0:
            raw_cues.append({"start": 0.0, "end": total_duration, "viseme": "X"})
    elif total_duration > cursor:
        raw_cues.append({"start": round(cursor, 3), "end": total_duration, "viseme": "X"})

    smoothed = smooth_cues(raw_cues, min_hold)
    for cue in smoothed:
        start_f = int(round(cue["start"] * fps))
        end_f = max(start_f, int(round(cue["end"] * fps)))
        cue["start"] = round(cue["start"], 3)
        cue["end"] = round(cue["end"], 3)
        cue["start_frame"] = start_f
        cue["end_frame"] = end_f

    return smoothed, word_entries


def format_tsv(cues: list[dict]) -> str:
    """Format cues as Rhubarb-compatible tab-separated lines: '<start_sec>\t<viseme>'."""
    if not cues:
        return ""
    return "".join(f"{cue['start']:.3f}\t{cue['viseme']}\n" for cue in cues)


def format_moho_dat(cues: list[dict], fps: float) -> str:
    """Format cues as a 1-based frame-indexed Moho / Papagayo switch-layer (.dat) file."""
    lines = ["MohoSwitch1"]
    frame_shapes: list[tuple[int, str]] = []
    for cue in cues:
        frame = int(round(cue["start"] * fps)) + 1
        viseme = cue["viseme"]
        if frame_shapes and frame_shapes[-1][0] == frame:
            frame_shapes[-1] = (frame, viseme)
        elif not frame_shapes or frame_shapes[-1][1] != viseme:
            frame_shapes.append((frame, viseme))
    for frame, viseme in frame_shapes:
        lines.append(f"{frame} {viseme}")
    return "\n".join(lines) + "\n"


def unsupported_warnings(unsupported: list[str], language: str | None) -> list[str]:
    """User-facing warnings for words outside the supported range and for non-English speech."""
    warnings: list[str] = []
    if unsupported:
        shown = ", ".join(unsupported[:5]) + (f" and {len(unsupported) - 5} more" if len(unsupported) > 5 else "")
        count = len(unsupported)
        noun = "word is" if count == 1 else "words are"
        warnings.append(
            f"{count} {noun} outside the supported range ({SUPPORTED_RANGE}) and kept a closed rest mouth "
            f"marked unknown: {shown}. Set on_unsupported to error to stop instead."
        )
    if language and language not in SUPPORTED_LANGUAGES:
        warnings.append(
            f"The speech was recognised as {language}, but mouth shapes are only made for English; "
            "Latin-script words were matched with English spelling rules."
        )
    return warnings


def build_lip_sync_report(
    words: list[tuple[str, float, float]],
    *,
    duration: float,
    language: str | None,
    language_name: str | None,
    language_confidence: float | None,
    text: str,
    fps: float = 24.0,
    min_hold: float = 0.04,
    silence_threshold: float = 0.12,
    extended_shapes: bool = True,
    export_format: str = "none",
    on_unsupported: str = "warn",
) -> dict:
    """Build the complete JSON report for audio.analyze.lip-sync.

    Raises UnsupportedWordsError when on_unsupported is "error" and a word is outside
    the supported range.
    """
    unsupported: list[str] = []
    cues, word_entries = words_to_cues(
        words,
        duration,
        fps=fps,
        min_hold=min_hold,
        silence_threshold=silence_threshold,
        extended_shapes=extended_shapes,
        unsupported_words=unsupported,
    )
    if unsupported and on_unsupported == "error":
        raise UnsupportedWordsError(unsupported)

    counts: dict[str, int] = {}
    silence_dur = 0.0
    speech_dur = 0.0
    for cue in cues:
        v = cue["viseme"]
        counts[v] = counts.get(v, 0) + 1
        seg_dur = cue["end"] - cue["start"]
        if cue.get("unknown"):
            speech_dur += seg_dur
        elif v == "X":
            silence_dur += seg_dur
        else:
            speech_dur += seg_dur

    active_legend = {
        k: v for k, v in VISEME_LEGEND.items()
        if extended_shapes or k not in EXTENDED_FALLBACK
    }

    report: dict = {
        "duration": round(max(0.0, float(duration)), 3),
        "language": language,
        "language_name": language_name,
        "language_confidence": language_confidence,
        "text": text,
        "fps": fps,
        "min_hold": min_hold,
        "silence_threshold": silence_threshold,
        "extended_shapes": extended_shapes,
        "supported_range": {
            "languages": list(SUPPORTED_LANGUAGES),
            "scripts": list(SUPPORTED_SCRIPTS),
            "description": SUPPORTED_RANGE,
        },
        "on_unsupported": on_unsupported,
        "viseme_legend": active_legend,
        "cues": cues,
        "words": word_entries,
        "summary": {
            "cue_count": len(cues),
            "word_count": len(word_entries),
            "speech_duration": round(speech_dur, 3),
            "silence_duration": round(silence_dur, 3),
            "viseme_counts": counts,
            "unsupported_word_count": len(unsupported),
        },
        "unsupported_words": list(unsupported),
        "warnings": unsupported_warnings(unsupported, language),
    }

    if export_format in ("tsv", "all") or export_format == "dat":
        exports: dict[str, str] = {}
        if export_format in ("tsv", "all"):
            exports["tsv"] = format_tsv(cues)
        if export_format in ("dat", "all"):
            exports["moho_dat"] = format_moho_dat(cues, fps)
        report["exports"] = exports

    return report
