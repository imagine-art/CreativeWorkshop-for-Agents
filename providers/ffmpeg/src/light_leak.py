"""Film light leaks: soft coloured light that drifts in from an edge, pulses and fades.

The light is worked out on a very small picture, as real leaks have no detail, and then enlarged and laid over the video.
"""
import array
import colorsys
import math
import os
import random
import subprocess
import sys
import tempfile

GRID = 48               # cells along the longer side of the small picture
SIDES = ("left", "right", "top", "bottom")
STYLES = {      # the light at the edge and further in, in linear shares of red, green and blue
    "amber": ((1.0, 0.62, 0.22), (1.0, 0.34, 0.06)),
    "red-orange": ((1.0, 0.42, 0.12), (0.95, 0.08, 0.04)),
    "blue-violet": ((0.45, 0.42, 1.0), (0.62, 0.12, 0.95)),
    "rainbow": None,
}


def plan(length, frequency, side, seed):
    """When each leak comes, from where and how it moves. The same seed gives the same leaks."""
    rng = random.Random(f"light-leak:{seed}")
    gap = 1 / frequency
    leaks, moment = [], min(gap, length) * rng.uniform(0.05, 0.3)
    while moment < length and len(leaks) < 20_000:
        lasts = min(max(0.35, gap * rng.uniform(0.7, 1.25)), 4.5)
        leaks.append({
            "start": moment, "end": moment + lasts, "side": side if side != "random" else rng.choice(SIDES),
            "place": rng.uniform(0.15, 0.85), "drift": rng.uniform(-0.35, 0.35), "lean": rng.uniform(-0.5, 0.5),
            "wide": rng.uniform(0.28, 0.6), "deep": rng.uniform(0.28, 0.62), "power": rng.uniform(0.75, 1.0),
            "pulse": rng.uniform(1.5, 4.0), "turn": rng.random()})
        moment += gap * rng.uniform(0.75, 1.25)
    return leaks


def glow(leak, at):
    """How bright a leak is at one moment, from 0 to 1: it swells, trembles a little and fades."""
    along = (at - leak["start"]) / (leak["end"] - leak["start"])
    if not 0 < along < 1:
        return 0.0
    return leak["power"] * math.sin(math.pi * along ** 0.8) ** 1.5 * (0.88 + 0.12 * math.sin(leak["pulse"] * math.tau * (at - leak["start"])))


def paint(leaks, at, width, height, style, strength, softness):
    """The light at one moment as 16-bit RGB in rows, or None when no leak shows."""
    lit = [(leak, glow(leak, at)) for leak in leaks if leak["start"] < at < leak["end"]]
    lit = [(leak, light) for leak, light in lit if light > 0.002]
    if not lit or not strength:
        return None
    total = [0.0] * (width * height * 3)
    hard = 2 + 6 * (1 - softness)           # 2 is the soft bell of a normal curve, 8 is nearly a plain band
    for leak, light in lit:
        along = (at - leak["start"]) / (leak["end"] - leak["start"])
        centre, light = leak["place"] + leak["drift"] * (along - 0.5), light * strength * 1.25
        deep = leak["deep"] * (0.6 + 0.4 * math.sin(math.pi * along))
        upright, far = leak["side"] in ("left", "right"), leak["side"] in ("right", "bottom")
        for n in range(width * height):
            x, y = (n % width + 0.5) / width, (n // width + 0.5) / height
            inward, across = (x, y) if upright else (y, x)
            inward = 1 - inward if far else inward
            band = math.exp(-(abs(across - centre - leak["lean"] * inward) / leak["wide"]) ** hard) * light
            if band < 0.0005:
                continue
            core, halo = band * math.exp(-(inward / (deep * 0.45)) ** 2), band * math.exp(-(inward / deep) ** hard) * 0.75
            if style == "rainbow":
                near = colorsys.hsv_to_rgb((leak["turn"] + 0.8 * across + 0.5 * inward) % 1, 0.75, 1)
                wide = colorsys.hsv_to_rgb((leak["turn"] + 0.8 * across + 0.5 * inward + 0.08) % 1, 0.95, 1)
            else:
                near, wide = STYLES[style]
            for k in range(3):
                total[n * 3 + k] += core * near[k] + halo * wide[k]
    # light adds up without an end; film and screens do not, so it bends towards full
    values = array.array("H", [round(65535 * (1 - math.exp(-1.25 * v))) for v in total])
    if sys.byteorder == "big":
        values.byteswap()
    return values.tobytes()


def _feed(kit, args, pictures):
    """Run FFmpeg while handing it pictures one by one, so that a long video needs no more memory than a short one."""
    with tempfile.TemporaryFile() as log:
        run = subprocess.Popen([kit.FFMPEG, "-hide_banner", "-y", *args], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=log)
        try:
            for picture in pictures:
                run.stdin.write(picture)
        except OSError:
            pass            # it stopped reading: the video is over, or its exit code below says why not
        finally:
            try:
                run.stdin.close()
            except OSError:
                pass
            run.wait()
        if run.returncode:
            log.seek(0)
            lines = log.read().decode("utf-8", "replace").strip().splitlines()
            raise RuntimeError(f"ffmpeg failed (exit {run.returncode}): " + "\n".join(lines[-8:]))


def _number(s, name, default, low, high, kind=float):
    value = kind(s.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def render(inp, s, out_dir, kit):
    strength = _number(s, "strength", 0.5, 0, 1)
    frequency = _number(s, "frequency", 0.3, 0.05, 2)
    softness = _number(s, "softness", 0.6, 0, 1)
    seed = _number(s, "seed", 1, 0, 2 ** 31 - 1, int)
    style, side = str(s.get("style", "amber")), str(s.get("side", "random"))
    if style not in STYLES:
        raise ValueError(f"style must be one of: {', '.join(STYLES)}")
    if side not in (*SIDES, "random"):
        raise ValueError(f"side must be one of: {', '.join(SIDES)}, random")
    info = kit._probe(inp, exclude_cover_art=True)
    if not info["has_video"]:
        raise kit.Stop("video.no-picture", "Light leaks need a moving picture", "choose a video")
    length = info["duration"] or kit._measure(inp) or 1 / (info["fps"] or 25)
    shown = kit._shown_width(info), info["height"]
    small = [max(8, round(GRID * side / max(shown))) for side in shown]
    rate = min(30.0, float(kit._playback_rate(info)))
    leaks = plan(length, frequency, side, seed)

    dark = bytes(small[0] * small[1] * 6)
    matrix = "bt709" if info["bt709"] or info["hdr"] else "bt601"
    graph = (f"[0:V:0]{kit._sdr(info)}{kit._square(info)}scale=in_color_matrix={matrix},setsar=1,format=gbrp[film];"
             f"[1:v]format=gbrp16le,scale={shown[0]}:{shown[1]}:flags=bicubic,setsar=1,format=gbrp[light];"
             f"[film][light]blend=all_mode=screen:shortest=1,scale=out_color_matrix=bt709,format=yuv420p[v]")
    out = os.path.join(out_dir, "light-leak.mp4")
    args = kit._even_frame([*kit._picture(inp, info), "-f", "rawvideo", "-pix_fmt", "rgb48le", "-s", f"{small[0]}x{small[1]}",
                            "-r", f"{rate:.6f}", "-i", "pipe:0", "-filter_complex", graph, "-map", "[v]",
                            # Reordering a long first frame can extend the MP4 past the last picture.
                            *kit._video_encode_args("mp4", crf=19), "-bf", "0", *kit._keep_tracks(inp, picture=False, copy_aac=True),
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", out])
    _feed(kit, args, (paint(leaks, n / rate, *small, style, strength, softness) or dark for n in range(math.ceil((length + 1) * rate))))
    result = kit._video_out(out, "mp4")
    result["props"].update({"leaks": len(leaks), "first_leaks": [
        {"start": round(leak["start"], 2), "end": round(min(length, leak["end"]), 2), "side": leak["side"]} for leak in leaks[:10]]})
    return {"video": result}
