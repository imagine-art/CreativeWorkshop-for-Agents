"""The timing of an animatic: which picture is on screen in which frame, and where its camera is.

Plain arithmetic on a shot list, so it can be tested without FFmpeg.
"""
import json
import math
import unicodedata
from fractions import Fraction

LONGEST = 900          # seconds
MOST_SHOTS = 300
CLOSEST = 4            # how far a camera may move in
RATES = {"23.976": Fraction(24000, 1001), "24": Fraction(24), "25": Fraction(25),
         "29.97": Fraction(30000, 1001), "30": Fraction(30)}
ASPECTS = {"16:9": (16, 9), "9:16": (9, 16), "1:1": (1, 1), "4:3": (4, 3), "4:5": (4, 5),
           "1.85:1": (1.85, 1), "2.39:1": (2.39, 1)}
TRANSITIONS = ("cut", "dissolve", "black")
MARKS = ("shot", "timecode", "dialogue")
KNOWN = {"id", "seconds", "frames", "picture", "move", "amount", "from", "to", "ease", "dialogue", "speaker",
         "dialogue_at", "voice", "transition", "transition_seconds", "note"}
UNSPACED = ("CJK", "HIRAGANA", "KATAKANA", "HANGUL", "THAI", "LAO", "KHMER", "MYANMAR")
# Where the camera begins and ends, as (across, down, closeness). a is how much closer the closer end is.
MOVES = {
    "hold": lambda a: ((.5, .5, 1), (.5, .5, 1)),
    "push-in": lambda a: ((.5, .5, 1), (.5, .5, 1 + a)),
    "pull-out": lambda a: ((.5, .5, 1 + a), (.5, .5, 1)),
    "pan-left": lambda a: ((1 - .5 / (1 + a), .5, 1 + a), (.5 / (1 + a), .5, 1 + a)),
    "pan-right": lambda a: ((.5 / (1 + a), .5, 1 + a), (1 - .5 / (1 + a), .5, 1 + a)),
    "tilt-up": lambda a: ((.5, 1 - .5 / (1 + a), 1 + a), (.5, .5 / (1 + a), 1 + a)),
    "tilt-down": lambda a: ((.5, .5 / (1 + a), 1 + a), (.5, 1 - .5 / (1 + a), 1 + a)),
}


class Stop(Exception):
    """The shot list cannot be made as written; says which shot and what to change."""
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def _bad(name, message, fix):
    return Stop("shots.invalid", f"shot {name}: {message}", fix)


def _number(value):
    """A finite number, or None. JSON true is not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return value


def _text(shot, key, name):
    value = shot.get(key)
    if value is None:
        return ""
    if not isinstance(value, str):
        raise _bad(name, f"{key} has to be text", f'write "{key}": "..."')
    # one line: a line break or control character would break the subtitle file
    return " ".join("".join(" " if unicodedata.category(c) == "Cc" else c for c in value).split())


def read_shots(path):
    """The shots of a shot list: {"shots": [...]} or just the list."""
    try:
        with open(path, "rb") as f:
            data = json.load(f)
    except (OSError, ValueError, RecursionError) as exc:
        raise Stop("shots.unreadable", f"the shot list is not JSON: {exc}", "save it as UTF-8 JSON") from exc
    shots = data.get("shots") if isinstance(data, dict) else data
    if not isinstance(shots, list) or not shots:
        raise Stop("shots.empty", "the shot list has no shots", 'write {"shots": [{"seconds": 3}]}')
    if len(shots) > MOST_SHOTS:
        raise Stop("shots.too_many", f"the shot list has {len(shots)} shots and the limit is {MOST_SHOTS}",
                   "make one animatic per scene")
    return shots


def _point(shot, key, name):
    """from or to: [across, down, closeness], with the first two as shares of the picture."""
    value = shot.get(key)
    if value is None:
        return None
    point = [_number(v) for v in value] if isinstance(value, list) else []
    if len(point) != 3 or None in point:
        raise _bad(name, f"{key} has to be three numbers", f'write "{key}": [0.5, 0.5, 1] for the whole picture')
    across, down, close = point
    if not 1 <= close <= CLOSEST:
        raise _bad(name, f"{key} asks for closeness {close:g}, and 1 to {CLOSEST} is possible",
                   "1 shows the whole picture and 2 half its width")
    half = .5 / close
    for where, value in (("across", across), ("down", down)):
        if not half - 1e-6 <= value <= 1 - half + 1e-6:
            raise _bad(name, f"{key} looks past the edge of the picture ({where} is {value:g})",
                       f"at closeness {close:g} keep it from {half:.3g} to {1 - half:.3g}")
    return tuple(point)


def _camera(shot, name):
    """(begin, end) of the camera."""
    begin, end = _point(shot, "from", name), _point(shot, "to", name)
    move = shot.get("move")
    if begin or end:
        if move is not None:
            raise _bad(name, "it has a move and also from or to", "keep one of them")
        whole = (.5, .5, 1)
        return begin or whole, end or whole
    move = "hold" if move is None else move
    if not isinstance(move, str) or move not in MOVES:
        raise _bad(name, f"there is no move {move!r}", "choose from " + ", ".join(MOVES))
    amount = _number(shot.get("amount", .2))
    if amount is None or not 0 < amount <= CLOSEST - 1:
        raise _bad(name, "amount has to be more than 0 and at most 3", "0.2 moves the camera by a fifth")
    return MOVES[move](amount)


def speech_seconds(text, words_per_minute):
    """About how long it takes to say a line. Scripts without spaces are counted by letter."""
    dense = [unicodedata.category(c) == "Lo" and unicodedata.name(c, "").startswith(UNSPACED) for c in text]
    rest = "".join(" " if letter else c for c, letter in zip(text, dense))
    words = sum(1 for word in rest.split() if any(c.isalnum() for c in word))
    return (words + sum(dense) / 2) * 60 / words_per_minute


def plan(shots, rate, *, words_per_minute=160):
    """Every shot with its frames, camera, transition and line, in order.

    The start of each shot is rounded from its place in the whole film, not from the shot before,
    so a long list never drifts.
    """
    planned, names, clock = [], set(), Fraction(0)
    fixed_frames = 0
    for number, shot in enumerate(shots, start=1):
        if not isinstance(shot, dict):
            raise _bad(number, "it is not an object", 'write {"seconds": 3, "picture": "1.png"}')
        name = shot.get("id", number)
        if isinstance(name, bool) or not isinstance(name, (str, int)) or not str(name).strip():
            raise _bad(number, "its id has to be text or a whole number", 'write "id": "12A"')
        name = _text({"id": str(name)}, "id", number)
        if name in names:
            raise _bad(name, "two shots have this id", "give every shot its own id")
        names.add(name)

        seconds, frames = shot.get("seconds"), shot.get("frames")
        if (seconds is None) == (frames is None):
            raise _bad(name, "it needs its length in seconds or in frames, and only one of them",
                       'write "seconds": 2.5 or "frames": 60')
        if frames is not None:
            if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
                raise _bad(name, "frames has to be a whole number above 0", 'write "frames": 60')
            length = frames / rate
        else:
            if _number(seconds) is None or seconds <= 0:
                raise _bad(name, "seconds has to be a number above 0", 'write "seconds": 2.5')
            length = Fraction(str(seconds))
        if length > LONGEST or clock + length > LONGEST:
            raise Stop("shots.too_long", f"shot {name}: the film passes {LONGEST // 60} minutes here",
                       "make one animatic per scene")
        # Round only the accumulated timed shots. At half frames, rounding
        # to even can otherwise turn a one-frame shot into zero or two.
        start = planned[-1]["end"] if planned else 0
        clock += length
        if frames is not None:
            fixed_frames += frames
        end = fixed_frames + round(clock * rate - fixed_frames)
        if end <= start:
            raise _bad(name, "it is shorter than one frame", f"give it at least {float(1 / rate):.3f} seconds")

        change = shot.get("transition", "cut")
        if change not in TRANSITIONS:
            raise _bad(name, f"there is no transition {change!r}", "choose from " + ", ".join(TRANSITIONS))
        blend = 0
        if change != "cut":
            wanted = _number(shot.get("transition_seconds", .5))
            if wanted is None or wanted <= 0:
                raise _bad(name, "transition_seconds has to be a number above 0", 'write "transition_seconds": 0.5')
            blend = max(1, round(Fraction(str(wanted)) * rate))
            if change == "dissolve" and not planned:
                raise _bad(name, "the first shot has nothing to dissolve from", "use black or cut")
            if blend > end - start:
                raise _bad(name, "its transition is longer than the shot", "make the transition shorter")

        ease = shot.get("ease", "smooth")
        if ease not in ("smooth", "even"):
            raise _bad(name, f"there is no ease {ease!r}", "choose smooth or even")
        begin, finish = _camera(shot, name)
        line, at = _text(shot, "dialogue", name), _number(shot.get("dialogue_at", 0))
        if at is None or at < 0:
            raise _bad(name, "dialogue_at has to be 0 or more", "it counts seconds from the start of the shot")
        spoken = start + round(Fraction(str(at)) * rate)
        voice = _text(shot, "voice", name)
        if (line or voice) and spoken >= end:
            raise _bad(name, "its dialogue begins after the shot has ended", "lower dialogue_at")
        planned.append({"id": name, "start": start, "end": end, "picture": _text(shot, "picture", name),
                        "note": _text(shot, "note", name), "from": begin, "to": finish, "ease": ease,
                        "transition": change, "blend": blend, "dialogue": line, "voice": voice,
                        "speaker": _text(shot, "speaker", name), "spoken": spoken,
                        "needs": speech_seconds(line, words_per_minute), "measured": False,
                        "ignored": sorted(str(key) for key in set(shot) - KNOWN)})
    return planned


def check_dialogue(planned, rate, allow_long=False):
    """When each line ends, in frames, as {id: end}. A line that needs longer than its shot stops the work,
    or runs on until the next line begins."""
    ends, late, total = {}, [], planned[-1]["end"]
    lines = [shot for shot in planned if shot["dialogue"] or shot["voice"]]
    for shot, after in zip(lines, lines[1:] + [None]):
        needed = shot["spoken"] + math.ceil(Fraction(str(shot["needs"])) * rate)
        ends[shot["id"]] = shot["end"]
        if needed > shot["end"]:
            late.append((shot, float((shot["end"] - shot["spoken"]) / rate)))
            ends[shot["id"]] = min(needed, after["spoken"] if after else total, total)
    if late and not allow_long:
        said = "; ".join(f"shot {shot['id']} needs {'' if shot['measured'] else 'about '}{shot['needs']:.1f} s "
                         f"and has {has:.1f} s" for shot, has in late[:5])
        more = f"; and {len(late) - 5} more" if len(late) > 5 else ""
        raise Stop("dialogue.too_long", f"dialogue does not fit: {said}{more}",
                   "give the shot more time, shorten the line, or set long_dialogue to run-on")
    return ends


def camera_at(shot, frame):
    """(across, down, closeness) in one frame of a shot, counted from 0."""
    last = shot["end"] - shot["start"] - 1
    done = min(1, max(0, frame / last)) if last else 0
    if shot["ease"] == "smooth":
        done = done * done * (3 - 2 * done)
    return tuple(a + (b - a) * done for a, b in zip(shot["from"], shot["to"]))


def camera_filter(shot, clock="on"):
    """The same camera as an FFmpeg filter. It works between pixels, so slow moves do not shake.

    clock names the frame counter that starts at 0. None if the camera shows the whole picture all the time.
    """
    whole = (.5, .5, 1)
    if shot["from"] == whole and shot["to"] == whole:
        return None
    last = shot["end"] - shot["start"] - 1
    done = f"clip({clock}/{last},0,1)" if last else "0"

    def between(a, b):
        if a == b:
            return f"{a:.8f}"
        eased = f"{done}*{done}*(3-2*{done})" if shot["ease"] == "smooth" else done
        return f"({a:.8f}+({b - a:.8f})*{eased})"
    across, down, close = (between(a, b) for a, b in zip(shot["from"], shot["to"]))
    left, right = f"W*({across}-0.5/{close})", f"W*({across}+0.5/{close})"
    top, bottom = f"H*({down}-0.5/{close})", f"H*({down}+0.5/{close})"
    each = "init" if shot["from"] == shot["to"] else "frame"
    return (f"perspective=eval={each}:sense=source:interpolation=cubic:"
            f"x0='{left}':y0='{top}':x1='{right}':y1='{top}':x2='{left}':y2='{bottom}':x3='{right}':y3='{bottom}'")


def frame_size(aspect, short_side):
    """Width and height, both even, with short_side as the smaller of the two."""
    across, down = ASPECTS[aspect]
    scale = short_side / min(across, down)
    return tuple(max(2, 2 * round(side * scale / 2)) for side in (across, down))


def timecode(frame, rate):
    """Hours, minutes, seconds and frames. Frames are counted, none is dropped, at 23.976 and 29.97 too."""
    base = round(rate)
    seconds, left = divmod(frame, base)
    return f"{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}:{left:02d}"


def hundredths(frame, rate):
    """The time of a frame for an ASS script, rounded down, so that a mark never comes a frame late."""
    return math.floor(Fraction(frame) / rate * 100) / 100


def subtitles(planned, ends, rate):
    """The dialogue as an SRT file."""
    def stamp(frame):
        ms = round(Fraction(frame) / rate * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"
    cues = []
    for shot in planned:
        if shot["dialogue"]:
            said = shot["dialogue"].replace("-->", "->")
            if shot["speaker"]:
                said = f"{shot['speaker']}: {said}"
            cues.append(f"{len(cues) + 1}\n{stamp(shot['spoken'])} --> {stamp(ends[shot['id']])}\n{said}\n")
    return "\n".join(cues)


def timing(planned, ends, rate, missing):
    """What was made, frame by frame, for an editor or for the next tool."""
    listed = []
    for shot in planned:
        entry = {"id": shot["id"], "first_frame": shot["start"], "last_frame": shot["end"] - 1,
                 "frames": shot["end"] - shot["start"], "start": timecode(shot["start"], rate),
                 "seconds": round(float((shot["end"] - shot["start"]) / rate), 3),
                 "transition": shot["transition"], "transition_frames": shot["blend"],
                 "camera_from": [round(v, 4) for v in shot["from"]], "camera_to": [round(v, 4) for v in shot["to"]]}
        if shot["id"] in ends:
            has = float((shot["end"] - shot["spoken"]) / rate)
            entry["dialogue"] = {"starts": timecode(shot["spoken"], rate), "needs_seconds": round(shot["needs"], 2),
                                 "has_seconds": round(has, 2), "fits": shot["needs"] <= has,
                                 "measured": shot["measured"]}
        if shot["ignored"]:
            entry["not_used"] = shot["ignored"]
        listed.append(entry)
    total = planned[-1]["end"]
    return {"frames": total, "seconds": round(float(total / rate), 3), "fps": round(float(rate), 3),
            "shots": listed, "cards_for_missing_pictures": missing}
