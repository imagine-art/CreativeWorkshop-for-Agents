"""Colours: read a palette, and mix colours the way the eye does (OKLab), so that a blend of blue and yellow does not turn gray."""
import json
import re

import numpy as np

from stop import Stop

TO_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
FROM_LMS, FROM_LAB = np.linalg.inv(TO_LMS), np.linalg.inv(TO_LAB)
MOST = 12


def _one(item, number):
    if isinstance(item, dict):
        item = item["hex"] if item.get("hex") else item.get("rgb")
    if isinstance(item, str):
        found = re.fullmatch(r"#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})", item.strip())
        if found:
            code = found[1] if len(found[1]) > 3 else "".join(c * 2 for c in found[1])
            return [int(code[n:n + 2], 16) / 255 for n in (0, 2, 4)]
    elif isinstance(item, list) and len(item) == 3 and all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 255 for v in item):
        return [v / 255 for v in item]
    raise Stop("palette.colour", f"colour {number} of the palette is not a hex colour or three numbers from 0 to 255: {str(item)[:40]!r}", "write colours such as #1e90ff")


def read(path):
    """The colours as red, green and blue from 0 to 1."""
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
    except (UnicodeDecodeError, ValueError) as exc:
        raise Stop("palette.unreadable", "this palette is not a JSON file with colours", "change it with color.palette.convert-format") from exc
    items = data.get("colors") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise Stop("palette.empty", "the palette has no colours", 'write a file such as {"colors": ["#0b1026", "#5b2a86", "#f26b8a"]}')
    if len(items) > MOST:
        raise Stop("palette.too-many", f"the palette has {len(items)} colours, and at most {MOST} are possible", "keep the colours that matter most")
    return np.array([_one(item, n) for n, item in enumerate(items, 1)])


def to_lab(rgb):
    rgb = np.asarray(rgb, float)
    light = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return np.cbrt(light @ TO_LMS.T) @ TO_LAB.T


def from_lab(lab):
    light = np.clip((lab @ FROM_LAB.T) ** 3 @ FROM_LMS.T, 0, 1)
    return np.where(light <= 0.0031308, light * 12.92, 1.055 * light ** (1 / 2.4) - 0.055)


def ramp(labs, steps=1024):
    """The palette as one long blend from the first colour to the last."""
    at, ends = np.linspace(0, 1, steps), np.linspace(0, 1, len(labs))
    return np.stack([np.interp(at, ends, labs[:, n]) for n in range(3)], 1) if len(labs) > 1 else np.repeat(labs, steps, 0)
