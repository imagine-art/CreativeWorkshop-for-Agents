"""The pixel sorting glitch: runs of pixels between two brightness levels are put in order, so they smear into streaks.

FFmpeg decodes, turns columns into rows, and puts what each pixel is sorted by in front of its colour. A pixel is then one
number, and Python's own sort of plain numbers is fast enough for video.
"""
import array
import math
import os
import random
import re
import subprocess
import sys
import tempfile

KEYS = ("brightness", "hue", "saturation")
LARGEST = 4096
FLOW_SECONDS, FLOW_REACH = 4.0, 0.18        # one round of the moving limits, and how far they move
RUN = re.compile(b"\x01{2,}")
# What a pixel is sorted by, from 0 to 255, for FFmpeg's geq filter on red, green and blue
_MAX, _MIN = "max(r(X,Y),max(g(X,Y),b(X,Y)))", "min(r(X,Y),min(g(X,Y),b(X,Y)))"
FORMULAS = {
    "saturation": f"st(0,{_MAX});st(1,{_MIN});if(ld(0),255*(ld(0)-ld(1))/ld(0),0)",
    "hue": (f"st(0,{_MAX});st(1,ld(0)-{_MIN});if(ld(1),42.5*if(eq(ld(0),r(X,Y)),mod((g(X,Y)-b(X,Y))/ld(1)+6,6),"
            "if(eq(ld(0),g(X,Y)),(b(X,Y)-r(X,Y))/ld(1)+2,(r(X,Y)-g(X,Y))/ld(1)+4)),0)"),
}


def limits(low, high, motion, at):
    """The brightness between which pixels are sorted at one moment, as steps from 0 to 255."""
    shift = FLOW_REACH * math.sin(math.tau * at / FLOW_SECONDS) if motion == "flow" else 0.0
    return tuple(min(255, max(0, round(255 * (level + shift)))) for level in (low, high))


def lines_to_sort(count, amount):
    """Which rows take part. They are the same in every frame, so the streaks do not flicker."""
    order = random.Random("pixel-sort").sample(range(count), count)
    return sorted(order[:round(count * amount)])


def sort_rows(pixels, brightness, width, rows, low, high, reverse):
    """Sort the runs of one picture in place. `pixels` holds one number a pixel, `brightness` one byte a pixel."""
    inside = bytes(1 if low <= level <= high else 0 for level in range(256))
    marks = brightness.translate(inside)
    for row in rows:
        start = row * width
        for run in RUN.finditer(marks, start, start + width):
            a, b = run.span()
            pixels[a:b] = array.array("I", sorted(pixels[a:b], reverse=reverse))


def sort_picture(raw, width, height, rows, low, high, reverse):
    """One frame of 4 bytes a pixel: blue, green, red and the sort key. A second picture below it, if there is one,
    has the brightness in place of the key. Otherwise the key is the brightness."""
    size = width * height * 4
    pixels = array.array("I", raw[:size])
    if sys.byteorder == "big":
        pixels.byteswap()
    sort_rows(pixels, raw[len(raw) - size + 3::4], width, rows, low, high, reverse)
    if sys.byteorder == "big":
        pixels.byteswap()
    return pixels.tobytes()


def _decoder(kit, info, size, rate, upright, key):
    """Decode to rows of (blue, green, red, key). Columns become rows when they are to be sorted."""
    matrix = "bt709" if info["bt709"] or info["hdr"] else "bt601"
    look = (f"[0:V:0]{kit._sdr(info)}{kit._square(info)}crop={size[0]}:{size[1]}:0:0,fps={rate:.6f}:start_time=0,"
            f"scale=in_color_matrix={matrix},setsar=1,{'transpose=cclock_flip,' if upright else ''}format=gbrp")
    weights = ":".join([".2126:.7152:.0722:0"] * 3)
    light = f"colorchannelmixer={weights},extractplanes=g"
    if key == "brightness":
        return f"{look},split[a][b];[b]{light}[light];[a][light]alphamerge,format=bgra[out]"
    formula = FORMULAS[key]
    return (f"{look},split=4[a][b][c][d];[b]geq=r='{formula}':g='{formula}':b='{formula}',extractplanes=g[key];[d]{light}[light];"
            f"[a][key]alphamerge,format=bgra[above];[c][light]alphamerge,format=bgra[below];[above][below]vstack[out]")


def _read(stream, size):
    """Exactly this many bytes, or fewer at the end."""
    parts, missing = [], size
    while missing:
        part = stream.read(missing)
        if not part:
            break
        parts.append(part)
        missing -= len(part)
    return b"".join(parts)


def _failure(log, code):
    log.seek(0)
    lines = log.read().decode("utf-8", "replace").strip().splitlines()
    return RuntimeError(f"ffmpeg failed (exit {code}): " + "\n".join(lines[-8:]))


def _through(kit, decode, encode, size, change):
    """Take every picture out of one FFmpeg, change it and hand it to another one. Returns how many there were."""
    with tempfile.TemporaryFile() as read_log, tempfile.TemporaryFile() as write_log:
        start = [kit.FFMPEG, "-hide_banner", "-y"]
        reader = subprocess.Popen([*start, *decode], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=read_log)
        writer = subprocess.Popen([*start, *encode], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=write_log)
        count, whole = 0, False
        try:
            while len(raw := _read(reader.stdout, size)) == size:
                writer.stdin.write(change(raw, count))
                count += 1
            whole = True
        except OSError:
            pass                    # the writer stopped, and its exit code says why
        finally:
            reader.stdout.close()
            if not whole:
                reader.kill()
            try:
                writer.stdin.close()
            except OSError:
                pass
            codes = writer.wait(), reader.wait()
        if codes[0]:
            raise _failure(write_log, codes[0])
        if codes[1] or not whole:
            raise _failure(read_log, codes[1])
    return count


def _number(s, name, default, low, high):
    value = float(s.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def _choice(s, name, default, options):
    value = str(s.get(name, default))
    if value not in options:
        raise ValueError(f"{name} must be one of: {', '.join(options)}")
    return value


def render(inp, s, out_dir, kit):
    upright = _choice(s, "direction", "vertical", ("horizontal", "vertical")) == "vertical"
    key = _choice(s, "sort_by", "brightness", KEYS)
    motion = _choice(s, "motion", "stable", ("stable", "flow"))
    low, high, amount = _number(s, "low", 0.25, 0, 1), _number(s, "high", 0.8, 0, 1), _number(s, "amount", 1, 0, 1)
    if low >= high:
        raise ValueError("low must be smaller than high")
    reverse = kit._flag(s.get("reverse"), False)
    info = kit._probe(inp, exclude_cover_art=True)
    if not info["has_video"]:
        raise kit.Stop("video.no-picture", "Pixel sorting needs a moving picture", "choose a video")
    size = kit._even(kit._shown_width(info)), kit._even(info["height"])
    if max(size) > LARGEST:
        raise kit.Stop("video.picture-too-large", f"The picture is {size[0]} by {size[1]} pixels, and the longest side can be {LARGEST}",
                       "make it smaller with video.transform.scale first")
    rate = float(kit._playback_rate(info))
    width, height = reversed(size) if upright else size
    rows = lines_to_sort(height, amount)

    def change(raw, number):
        return sort_picture(raw, width, height, rows, *limits(low, high, motion, number / rate), reverse)

    out = os.path.join(out_dir, "pixel-sort.mp4")
    decode = [*kit._picture(inp, info), "-filter_complex", _decoder(kit, info, size, rate, upright, key), "-map", "[out]",
              "-f", "rawvideo", "-pix_fmt", "bgra", "pipe:1"]
    # the sort key still stands where opacity would be: bgr0 reads the pixels without it
    encode = ["-i", inp, "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", f"{width}x{height}", "-r", f"{rate:.6f}", "-i", "pipe:0",
              "-filter_complex", f"[1:v]{'transpose=cclock_flip,' if upright else ''}scale=out_color_matrix=bt709,format=yuv420p[v]",
              "-map", "[v]", *kit._video_encode_args("mp4", crf=19), *kit._keep_tracks(inp, picture=False, copy_aac=True),
              "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", out]
    frames = _through(kit, decode, encode, width * height * 4 * (1 if key == "brightness" else 2), change)
    if not frames:
        raise kit.Stop("video.no-picture", "No picture could be read", "convert the video to MP4 and retry")
    result = kit._video_out(out, "mp4")
    result["props"].update({"frames": frames, "sorted_lines": len(rows)})
    return {"video": result}
