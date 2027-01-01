"""Kaleidoscope and mirror looks: every pixel of the result is taken from another place in the same picture.

Where each one comes from is worked out once, as two maps that FFmpeg then follows for all frames. A picture that spins
is first laid on a larger square with mirrored edges, turned there, and looked at through the same maps.
"""
import math
import os
import tempfile

MIRRORS = ("mirror-left", "mirror-right", "mirror-top", "mirror-bottom", "quad", "diagonal")
MODES = ("kaleidoscope", *MIRRORS)
SMOOTH = 1920 * 1088        # up to this many pixels, four samples are taken for each: folded edges come out smooth
LARGEST = 4096


def fold(mode, segments):
    """FFmpeg expressions that move a point next to the centre to the place it shows. ld(0) and ld(1) hold the point."""
    x, y = "ld(0)", "ld(1)"
    if mode == "kaleidoscope":
        # Each segment runs from its middle line out to both sides, so neighbours always meet in the same picture.
        wedge = math.tau / segments
        turn = f"st(2,abs(mod(atan2({y},{x})+{math.tau + wedge / 2:.12f},{wedge:.12f})-{wedge / 2:.12f}))"
        return f"{turn};st(3,hypot({x},{y}));", "ld(3)*cos(ld(2))", "ld(3)*sin(ld(2))"
    if mode == "diagonal":      # the lower left half is a mirror image of the upper right half
        return "", f"max({x},{y})", f"min({x},{y})"
    return "", {"mirror-left": f"-abs({x})", "mirror-right": f"abs({x})", "quad": f"-abs({x})"}.get(mode, x), \
        {"mirror-top": f"-abs({y})", "mirror-bottom": f"abs({y})", "quad": f"-abs({y})"}.get(mode, y)


def bounced(place, size):
    """A whole pixel inside a picture of this size. Places outside come back in as if the edge were a mirror."""
    return f"st(5,mod(mod(floor({place}+0.0001),{2 * size})+{2 * size},{2 * size}));if(lt(ld(5),{size}),ld(5),{2 * size - 1}-ld(5))"


def maps(mode, segments, angle, size, centre, scale, source):
    """The two map expressions for a result of `size`, at `scale` samples per pixel and side.

    `source` is (width, height, centre x, centre y) of the picture that is read. `angle` in radians turns it."""
    before, x, y = fold(mode, segments)
    point = f"st(0,(X+0.5)/{scale}-{centre[0]:.6f});st(1,(Y+0.5)/{scale}-{centre[1]:.6f});{before}st(6,{x});st(7,{y});"
    width, height, middle_x, middle_y = source
    cos, sin = f"{math.cos(angle):.12f}", f"{math.sin(angle):.12f}"
    return (point + bounced(f"{middle_x:.6f}+ld(6)*{cos}+ld(7)*{sin}", width),
            point + bounced(f"{middle_y:.6f}-ld(6)*{sin}+ld(7)*{cos}", height))


def _map_source(expression, width, height, name):
    return f"nullsrc=s={width}x{height}:r=25,format=gray16le,trim=end_frame=1,geq=lum='{expression}'[{name}]"


def graph(mode, segments, angle, spin, size, centre):
    """The whole filter graph from [film] to [seen], for a picture of `size` turned around `centre`, both in pixels."""
    width, height = size
    # a plain mirror moves whole pixels: more samples would only blur it
    exact = mode in MIRRORS and not angle and not spin
    scale = 1 if exact or width * height > SMOOTH else 2
    out = width * scale, height * scale
    shrink = f",scale={width}:{height}:flags=area" if scale > 1 else ""
    if not spin:
        across, down = maps(mode, segments, math.radians(angle), size, centre, scale, (width, height, *centre))
        return ";".join([_map_source(across, *out, "mx"), _map_source(down, *out, "my"), f"[film][mx][my]remap=format=color{shrink}[seen]"])
    # Room for the farthest corner, whichever way the picture is turned
    reach = math.ceil(max(math.hypot(x, y) for x in (centre[0], width - centre[0]) for y in (centre[1], height - centre[1]))) + 2
    square = 2 * reach
    lay_x = bounced(f"X-{reach}+{round(centre[0])}", width)
    lay_y = bounced(f"Y-{reach}+{round(centre[1])}", height)
    across, down = maps(mode, segments, 0.0, size, centre, scale, (square, square, reach, reach))
    turn = f"{math.radians(angle):.9f}+{math.radians(spin):.9f}*t"
    return ";".join([_map_source(lay_x, square, square, "lx"), _map_source(lay_y, square, square, "ly"),
                     _map_source(across, *out, "mx"), _map_source(down, *out, "my"),
                     f"[film][lx][ly]remap=format=color,rotate=a='{turn}':ow=iw:oh=ih:bilinear=1[turned]",
                     f"[turned][mx][my]remap=format=color{shrink}[seen]"])


def _number(s, name, default, low, high, kind=float):
    value = kind(s.get(name, default))
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return value


def render(inp, s, out_dir, kit):
    mode = str(s.get("mode", "kaleidoscope"))
    if mode not in MODES:
        raise ValueError(f"mode must be one of: {', '.join(MODES)}")
    segments = _number(s, "segments", 8, 2, 24, int)
    angle, spin = _number(s, "angle", 0, -180, 180), _number(s, "spin", 0, -360, 360)
    middle = _number(s, "center_x", 0.5, 0, 1), _number(s, "center_y", 0.5, 0, 1)
    info = kit._probe(inp, exclude_cover_art=True)
    if not info["has_video"]:
        raise kit.Stop("video.no-picture", "This look needs a moving picture", "choose a video")
    size = kit._even(kit._shown_width(info)), kit._even(info["height"])
    if max(size) > LARGEST:
        raise kit.Stop("video.picture-too-large", f"The picture is {size[0]} by {size[1]} pixels, and the longest side can be {LARGEST}",
                       "make it smaller with video.transform.scale first")
    centre = tuple(round(share * side) for share, side in zip(middle, size))

    matrix = "bt709" if info["bt709"] or info["hdr"] else "bt601"
    film = (f"[0:V:0]{kit._sdr(info)}{kit._square(info)}crop={size[0]}:{size[1]}:0:0,"
            f"scale=in_color_matrix={matrix},setsar=1,format=gbrp[film]")
    look = graph(mode, segments, angle, spin, size, centre)
    out = os.path.join(out_dir, "kaleidoscope.mp4")
    with tempfile.TemporaryDirectory(dir=out_dir) as stage:
        with open(os.path.join(stage, "graph.txt"), "w", encoding="utf-8") as f:
            f.write(f"{film};{look};[seen]scale=out_color_matrix=bt709,format=yuv420p[v]")
        kit._run([*kit._picture(os.path.abspath(inp), info), "-/filter_complex", "graph.txt", "-map", "[v]",
                  # Reordering a long first frame can extend the MP4 past the last picture.
                  *kit._video_encode_args("mp4", crf=19), "-bf", "0", *kit._keep_tracks(os.path.abspath(inp), picture=False, copy_aac=True),
                  "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", os.path.abspath(out)],
                 cwd=stage, even_frame=False)
    result = kit._video_out(out, "mp4")
    result["props"]["mode"] = mode
    return {"video": result}
