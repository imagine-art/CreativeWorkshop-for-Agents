"""Burn a running timecode into a review copy, with an optional frame number, name and framing guides.

The number of a frame follows from its time and not from counting pictures, so footage with uneven frame times stays right.
"""
import os
import re
import shutil
import tempfile
from fractions import Fraction

from fontTools.ttLib import TTFont

CORNERS = ("top-left", "top-right", "bottom-left", "bottom-right")
GUIDES = ("none", "safe-areas", "center", "both")
RATES = [Fraction(n * 1000, 1001) for n in (24, 30, 48, 60, 120)] + [Fraction(n) for n in (24, 25, 30, 48, 50, 60, 100, 120)]
START = re.compile(r"(\d\d):(\d\d):(\d\d)([:;.])(\d{2,})")
SMALL = 0.6         # the name and the frame number, next to the timecode


def exact_rate(rate):
    """The broadcast rate that a file means. Phones and containers write 29.97 in many ways."""
    near = min(RATES, key=lambda known: abs(known - rate))
    return near if abs(near - rate) / near < Fraction(1, 2000) else Fraction(rate).limit_denominator(1001)


def can_drop(rate):
    """Drop-frame exists for 29.97 and 59.94 only."""
    return rate in (Fraction(30000, 1001), Fraction(60000, 1001))


def to_count(hours, minutes, seconds, frames, base, drop):
    """How many frames after 00:00:00:00 a timecode is. `base` is the frames in a second, rounded up."""
    count = ((hours * 60 + minutes) * 60 + seconds) * base + frames
    whole = hours * 60 + minutes
    return count - base // 15 * (whole - whole // 10) if drop else count


def _frame_width(base):
    return max(2, len(str(base - 1)))


def to_timecode(count, base, drop):
    """The timecode of a frame. Drop-frame leaves out the first numbers of every minute, but not of every tenth."""
    if drop:
        skip = base // 15
        ten, minute = 600 * base - 9 * skip, 60 * base - skip       # frames in ten minutes, and in a minute that drops
        count %= 144 * ten
        tens, rest = divmod(count, ten)
        count += 9 * skip * tens + (skip * ((rest - skip) // minute) if rest >= skip else 0)
    count %= 86400 * base
    seconds, frames = divmod(count, base)
    return f"{seconds // 3600:02}:{seconds // 60 % 60:02}:{seconds % 60:02}{';' if drop else ':'}{frames:0{_frame_width(base)}d}"


def read_start(text, base, drop):
    """The frame number of the first picture, and whether the timecode drops frames. A ; asks for it as well."""
    found = START.fullmatch(text.strip())
    if not found or len(found[5]) > _frame_width(base):
        raise ValueError(f"start {text!r} is not a timecode. Write it as 01:00:00:00")
    drop = drop or found[4] != ":"
    hours, minutes, seconds, frames = (int(found[n]) for n in (1, 2, 3, 5))
    if hours > 23 or minutes > 59 or seconds > 59 or frames >= base:
        raise ValueError(f"start {text!r} does not exist at {base} frames a second")
    if drop and frames < base // 15 and seconds == 0 and minutes % 10:
        raise ValueError(f"start {text!r} is one of the numbers that drop-frame leaves out. Use frame {base // 15:02} or later")
    return to_count(hours, minutes, seconds, frames, base, drop), drop


def number_expressions(first, start, rate, base, drop):
    """FFmpeg expressions for the number of the picture in the file, and for its timecode counted in frames without drops."""
    number = f"round((t-({first:.6f}))*{rate.numerator}/{rate.denominator})"
    if not drop:
        return number, f"mod({number}+{start},{86400 * base})"
    skip = base // 15
    ten, minute = 600 * base - 9 * skip, 60 * base - skip
    count = f"mod({number}+{start},{144 * ten})"
    rest = f"mod({count},{ten})"
    return number, f"({count}+{9 * skip}*floor({count}/{ten})+if(gte({rest},{skip}),{skip}*floor(({rest}-{skip})/{minute}),0))"


def digits(running, base):
    """The digits of a timecode with the marks between them: expressions, and plain text for the marks."""
    fields = [f"floor({running}/{3600 * base})", f"mod(floor({running}/{60 * base}),60)", f"mod(floor({running}/{base}),60)", f"mod({running},{base})"]
    clock = [[f"floor({field}/10)", f"mod({field},10)"] for field in fields[:3]]
    frames = [f"mod(floor({fields[-1]}/{10 ** n}),10)" for n in reversed(range(_frame_width(base)))]
    return [*clock, frames]


class _Page:
    """Collects FFmpeg drawing filters. Every character gets a place of its own, so running digits stand still."""

    def __init__(self, kit, font_path):
        self.kit, self.path, self.parts = kit, font_path, []
        with TTFont(font_path, fontNumber=0) as face:
            em, cmap, metrics = face["head"].unitsPerEm, face.getBestCmap(), face["hmtx"]
            self.digit = max(metrics[cmap[ord(c)]][0] for c in "0123456789") / em
            self.mark = max(metrics[cmap[ord(c)]][0] for c in ":;") / em * 1.15

    def write(self, text, x, y, size, colour, expansion="none"):
        self.parts.append(f"drawtext=fontfile=font.ttf:text='{text}':expansion={expansion}:fontsize={size}:fontcolor={colour}:x={x}:y={y}:y_align=font")

    def box(self, x, y, width, height, colour, thick="fill"):
        self.parts.append(f"drawbox=x={x}:y={y}:w={width}:h={height}:color={colour}:t={thick}")

    def cells(self, items, x, y, size, colour):
        for expression, mark in items:
            wide = (self.mark if mark else self.digit) * size
            text = self.kit._ff_escape(mark) if mark else f"%{{eif\\:{expression}\\:d}}"
            self.write(text, f"'{x + wide / 2:.2f}-text_w/2'", f"{y:.2f}", size, colour, "none" if mark else "normal")
            x += wide


def layout(frame, size, line_widths, position):
    """Where the block of lines goes: letter size, left, top, width, height and padding. It shrinks to stay inside the safe area.

    `line_widths` has the width of each line and its height, both for letters of size 1."""
    width, height = frame
    letters = size * height
    wide, high = max(w for w, _ in line_widths), sum(h for _, h in line_widths)
    padding = 0.35
    letters = max(6, int(min(letters, width * 0.9 / (wide + 2 * padding), height * 0.9 / (high + 2 * padding))))
    block = (wide + 2 * padding) * letters, (high + 2 * padding) * letters
    left = width * 0.05 if position.endswith("left") else width * 0.95 - block[0]
    top = height * 0.05 if position.startswith("top") else height * 0.95 - block[1]
    return letters, round(left), round(top), round(block[0]), round(block[1]), padding * letters


def _guide_boxes(page, guides, frame):
    width, height = frame
    thick = max(1, round(min(frame) / 540))
    if guides in ("safe-areas", "both"):
        for share, colour in ((0.9, "white@0.7"), (0.8, "yellow@0.6")):       # action safe, then title safe
            w, h = round(width * share), round(height * share)
            page.box(round((width - w) / 2), round((height - h) / 2), w, h, colour, thick)
    if guides in ("center", "both"):
        arm = round(min(frame) * 0.06)
        page.box(width // 2 - arm, height // 2 - thick // 2, 2 * arm, thick, "white@0.8")
        page.box(width // 2 - thick // 2, height // 2 - arm, thick, 2 * arm, "white@0.8")


def _font(kit, label):
    own = os.path.join(kit.FILES, "Poppins-Medium.ttf")
    path = own if os.path.isfile(own) else kit._system_font()
    if not path:
        raise kit.Stop("provider.missing-font", "the timecode font is not downloaded yet", "run: bin/cw add ffmpeg")
    try:
        kit._require_font_chars(label, path)
    except ValueError:
        path = kit._system_font() or path       # letters that the bundled font lacks
        kit._require_font_chars(label, path)
    return path


def render(inp, s, out_dir, kit):
    position, guides = str(s.get("position", "bottom-left")), str(s.get("guides", "none"))
    if position not in CORNERS or guides not in GUIDES:
        raise ValueError(f"position must be one of {', '.join(CORNERS)}, and guides one of {', '.join(GUIDES)}")
    size = float(s.get("size", 0.05))
    if not 0.02 <= size <= 0.2:
        raise ValueError("size must be between 0.02 and 0.2")
    colour = kit._colour(str(s.get("color", "white")).strip() or "white", "color")
    box_colour = kit._colour(str(s.get("box_color", "black@0.6")).strip() or "black@0.6", "box_color")
    label = " ".join(str(s.get("label") or "").split())
    show_frames, box = kit._flag(s.get("show_frames"), False), kit._flag(s.get("box"), True)

    info = kit._edit_video_info(inp)
    rate = exact_rate(info["rate"])
    if rate not in RATES:       # an average over uneven frame times: the clock of the file says what they were meant to be
        rate = exact_rate(Fraction(str(kit._playback_rate(info))))
    base = -(-rate.numerator // rate.denominator)
    drop = kit._flag(s.get("drop_frame"), False)
    start, drop = read_start(str(s.get("start", "00:00:00:00")), base, drop)
    if drop and not can_drop(rate):
        raise kit.Stop("video.no-drop-frame", f"Drop-frame timecode is for 29.97 and 59.94 frames a second, and this video has {float(rate):.3f}",
                       "turn drop_frame off, and use : in start")

    # An odd last row or column is cut by the encoder, so lay everything out on what remains.
    frame = kit._even(kit._shown_width(info)), kit._even(info["height"])
    font = _font(kit, label)
    page = _Page(kit, font)
    _guide_boxes(page, guides, frame)
    number, running = number_expressions(info["start"], start, rate, base, drop)
    (h, m, sec, f), marks = digits(running, base), (":", ":", ";" if drop else ":")
    code = [(d, "") for d in h] + [("", marks[0])] + [(d, "") for d in m] + [("", marks[1])] + [(d, "") for d in sec] + [("", marks[2])] + [(d, "") for d in f]
    code_width = (6 + len(f)) * page.digit + 3 * page.mark
    lines = [(code_width, 1.3)]
    if label:
        measured = kit._title_size(label, 100, font)[0] / 100 * SMALL
        lines.insert(0, (min(measured, 1.6 * code_width), 1.3 * SMALL))
        small_label = min(1.0, 1.6 * code_width / measured) * SMALL
    if show_frames:
        lines.append((6 * page.digit * SMALL + 1.1 * SMALL, 1.3 * SMALL))
    letters, left, top, width, height, padding = layout(frame, size, lines, position)
    if box:
        page.box(left, top, width, height, box_colour)
    x, y = left + padding, top + padding
    if label:
        page.write(kit._ff_escape(label), f"{x:.2f}", f"{y:.2f}", max(5, int(small_label * letters)), colour)
        y += 1.3 * SMALL * letters
    page.cells(code, x, y, letters, colour)
    y += 1.3 * letters
    if show_frames:
        little = max(5, round(SMALL * letters))
        page.write("#", f"{x:.2f}", f"{y:.2f}", little, colour)
        page.cells([(f"mod(floor({number}/{10 ** n}),10)", "") for n in reversed(range(6))], x + 1.0 * little, y, little, colour)

    out = os.path.join(out_dir, "timecode.mp4")
    with tempfile.TemporaryDirectory(dir=out_dir) as stage:
        shutil.copyfile(font, os.path.join(stage, "font.ttf"))
        with open(os.path.join(stage, "look.txt"), "w", encoding="utf-8") as script:
            script.write(f"{kit._sdr(info)}{kit._square(info)}crop={frame[0]}:{frame[1]},{','.join(page.parts)}")
        source = os.path.abspath(inp)
        kit._run(["-i", source, "-/vf", "look.txt", *kit._video_encode_args("mp4", crf=20),
                  *kit._keep_tracks(source, copy_aac=True), os.path.abspath(out)], cwd=stage, even_frame=False)
    result = kit._video_out(out, "mp4")
    last = start + max(0, round(info["duration"] * float(rate)) - 1)
    result["props"].update({"frame_rate": round(float(rate), 3), "drop_frame": drop,
                            "first_timecode": to_timecode(start, base, drop), "last_timecode": to_timecode(last, base, drop)})
    return {"video": result}
