"""Turn HDR video (HDR10 or HLG) into ordinary BT.709 video, fitted to how bright the file really goes."""
import re

CURVES = {"natural": "hable", "bright": "mobius", "soft": "reinhard"}
USUAL_PEAK = 1000       # nits; what HLG is made for, and what most phones and cameras record


def kind(line):
    """The HDR format named in FFmpeg's description of a video stream, or nothing for an ordinary picture."""
    if "smpte2084" in line:
        return "hdr10"
    if "arib-std-b67" in line:
        return "hlg"
    return None


def picture_metadata(text, stream):
    """Read only the chosen stream's side data and the decoded picture, never titles or other tracks."""
    details = []
    selected = side_data = False
    for row in text.splitlines():
        if row.startswith("[Parsed_showinfo_") and "side data - " in row:
            details.append(row)
        elif row.lstrip().startswith("Stream #") or row == "Stream mapping:":
            selected, side_data = row == stream, False
        elif selected and row.strip() == "Side data:":
            side_data = True
        elif side_data and row.strip().lower().startswith(("content light level", "mastering display", "dovi configuration record:")):
            details.append(row)
    return "\n".join(details)


def dolby_vision_only(text):
    """Dolby Vision profile 5 has no ordinary HDR picture underneath, so this conversion would shift its colours."""
    return bool(re.search(r"DOVI configuration record:.*?profile:\s*5\b", text))


def peak_nits(text):
    """The brightest the file says it gets: its content light level first, then the screen it was graded on."""
    for pattern in (r"MaxCLL\s*=\s*(\d+)", r"max_luminance\s*=\s*([\d.]+)"):
        found = re.search(pattern, text)
        if found and 100 <= float(found.group(1)) <= 10000:
            return round(float(found.group(1)))
    return None


def missing_colours(line):
    """Some files only say that they are HDR. The conversion then needs the colours HDR video has as a rule."""
    named = re.search(r"([\w-]+)/([\w-]+)/(?:arib-std-b67|smpte2084)", line)
    if not named:
        return []
    return [f"setparams={option}" for option, value in zip(("colorspace=bt2020nc", "color_primaries=bt2020"),
                                                           named.groups()) if value in ("unknown", "bt2020c")]


def chain(line, curve, peak, saturation):
    """The filters: to linear light, to ordinary colours, squeeze the highlights, and back to video."""
    steps = missing_colours(line) + [
        "crop=trunc(iw/2)*2:trunc(ih/2)*2",     # zscale cannot write halved colour for an odd side
        "zscale=t=linear:npl=100",
        "format=gbrpf32le",
        "zscale=p=bt709",
        f"tonemap={CURVES[curve]}:desat=0:peak={peak / 100:g}",
        "zscale=t=bt709:m=bt709:r=tv",
        "format=yuv420p",
    ]
    if saturation != 1:
        steps.append(f"eq=saturation={saturation:g}")
    # players must not find the old HDR notes on the new picture
    steps += ["sidedata=mode=delete:type=MASTERING_DISPLAY_METADATA",
              "sidedata=mode=delete:type=CONTENT_LIGHT_LEVEL"]
    return ",".join(steps)
