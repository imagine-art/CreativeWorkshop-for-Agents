"""Error-diffusion and ordered Bayer dithering for the pillow provider."""
import re
import struct
import sys

from PIL import Image

PALETTES = {
    "monochrome": ((0, 0, 0), (255, 255, 255)),
    "grayscale-4": ((0, 0, 0), (85, 85, 85), (170, 170, 170), (255, 255, 255)),
    "gameboy": ((15, 56, 15), (48, 98, 48), (139, 172, 15), (155, 188, 15)),
    "eink-3": ((18, 18, 18), (245, 245, 240), (185, 28, 28)),
    "eink-7": (
        (16, 16, 16),
        (244, 244, 240),
        (32, 128, 48),
        (24, 64, 168),
        (196, 32, 32),
        (236, 208, 28),
        (228, 112, 24),
    ),
    "cga": ((0, 0, 0), (85, 255, 255), (255, 85, 255), (255, 255, 255)),
    "riso-red-blue": ((248, 244, 234), (0, 88, 163), (229, 48, 54), (24, 26, 38)),
}

# (dx, dy, weight) where weight is already divided by divisor
KERNELS = {
    "floyd-steinberg": (
        (1, 0, 7.0 / 16.0),
        (-1, 1, 3.0 / 16.0),
        (0, 1, 5.0 / 16.0),
        (1, 1, 1.0 / 16.0),
    ),
    "atkinson": (
        (1, 0, 1.0 / 8.0),
        (2, 0, 1.0 / 8.0),
        (-1, 1, 1.0 / 8.0),
        (0, 1, 1.0 / 8.0),
        (1, 1, 1.0 / 8.0),
        (0, 2, 1.0 / 8.0),
    ),
    "sierra-lite": (
        (1, 0, 2.0 / 4.0),
        (-1, 1, 1.0 / 4.0),
        (0, 1, 1.0 / 4.0),
    ),
}

BAYER_4 = (
    (0, 8, 2, 10),
    (12, 4, 14, 6),
    (3, 11, 1, 9),
    (15, 7, 13, 5),
)

BAYER_8 = (
    (0, 32, 8, 40, 2, 34, 10, 42),
    (48, 16, 56, 24, 50, 18, 58, 26),
    (12, 44, 4, 36, 14, 46, 6, 38),
    (60, 28, 52, 20, 62, 30, 54, 22),
    (3, 35, 11, 43, 1, 33, 9, 41),
    (51, 19, 59, 27, 49, 17, 57, 25),
    (15, 47, 7, 39, 13, 45, 5, 37),
    (63, 31, 55, 23, 61, 29, 53, 21),
)

HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def _parse_hex(token):
    m = HEX_RE.match(token.strip())
    if not m:
        raise ValueError(f"invalid hex colour {token!r}; expected #RRGGBB or #RGB")
    h = m.group(1)
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _resolve_palette(palette_name, colors_str):
    if palette_name == "custom":
        parts = [p.strip() for p in str(colors_str or "").split(",") if p.strip()]
        if len(parts) < 2 or len(parts) > 32:
            raise ValueError("custom colors must contain between 2 and 32 comma-separated hex values")
        return tuple(_parse_hex(p) for p in parts)
    if palette_name not in PALETTES:
        raise ValueError(f"unknown palette {palette_name!r}; expected one of {', '.join([*PALETTES, 'custom'])}")
    return PALETTES[palette_name]


def _nearest(r, g, b, palette):
    best = palette[0]
    dr = r - best[0]
    dg = g - best[1]
    db = b - best[2]
    best_d = dr * dr + dg * dg + db * db
    for c in palette[1:]:
        dr = r - c[0]
        dg = g - c[1]
        db = b - c[2]
        d = dr * dr + dg * dg + db * db
        if d < best_d:
            best_d = d
            best = c
    return best


def _ordered_dither(rgb_img, palette, matrix, strength):
    w, h = rgb_img.size
    size = len(matrix)
    denom = float(size * size)
    # Spread scaled to palette density; 64.0 works well for 2-8 colours.
    spread = (255.0 / max(1.0, (len(palette) ** (1.0 / 3.0)))) * 0.55 * strength
    norm = tuple(tuple(((v + 0.5) / denom - 0.5) * spread for v in row) for row in matrix)
    raw = rgb_img.tobytes()
    out = bytearray(len(raw))

    idx = 0
    for y in range(h):
        mrow = norm[y % size]
        for x in range(w):
            bias = mrow[x % size]
            r = raw[idx] + bias
            g = raw[idx + 1] + bias
            b = raw[idx + 2] + bias
            nr, ng, nb = _nearest(r, g, b, palette)
            out[idx] = nr
            out[idx + 1] = ng
            out[idx + 2] = nb
            idx += 3
    return Image.frombytes("RGB", (w, h), bytes(out))


def _shrink_visible(rgb_img, visible, size):
    """Average only the visible pixels behind each output block, so hidden colours never bleed in."""
    w, h = rgb_img.size
    sw, sh = size
    # Ask Pillow which block each column and row lands in, so this matches the enlarging step exactly.
    cols = Image.frombytes("I", (sw, 1), b"".join(i.to_bytes(4, sys.byteorder) for i in range(sw)))
    rows = Image.frombytes("I", (1, sh), b"".join(i.to_bytes(4, sys.byteorder) for i in range(sh)))
    col_of = [v[0] for v in struct.iter_unpack("=i", cols.resize((w, 1), Image.Resampling.NEAREST).tobytes())]
    row_of = [v[0] for v in struct.iter_unpack("=i", rows.resize((1, h), Image.Resampling.NEAREST).tobytes())]
    raw = rgb_img.tobytes()
    sums = [0] * (sw * sh * 3)
    counts = [0] * (sw * sh)
    i = 0
    for y in range(h):
        base = row_of[y] * sw
        for x in range(w):
            if visible[i]:
                block = base + col_of[x]
                counts[block] += 1
                sums[block * 3] += raw[i * 3]
                sums[block * 3 + 1] += raw[i * 3 + 1]
                sums[block * 3 + 2] += raw[i * 3 + 2]
            i += 1
    out = bytearray(len(sums))
    for block, n in enumerate(counts):
        if n:
            for c in range(block * 3, block * 3 + 3):
                out[c] = (sums[c] + n // 2) // n
    return Image.frombytes("RGB", size, bytes(out)), bytes(1 if n else 0 for n in counts)


def _error_diffusion(rgb_img, palette, kernel, serpentine, strength, visible=None):
    w, h = rgb_img.size
    raw = rgb_img.tobytes()
    # Keep rolling float rows for current and next 2 scanlines (max dy is 2 for Atkinson).
    buf = [[0.0] * (w * 3) for _ in range(3)]
    out = bytearray(len(raw))
    # Passing on more than the whole error makes it grow from row to row until it swamps the image.
    # So the share passed on stops at the whole error, and any strength beyond that only
    # makes the received error count for more when a pixel picks its colour.
    carry = min(strength, 1.0 / sum(wt for _, _, wt in kernel))
    boost = strength / carry if carry else 1.0
    scaled_kernel = tuple((dx, dy, wt * carry) for dx, dy, wt in kernel)
    stride = w * 3

    for y in range(h):
        row_off = y * stride
        cur = buf[0]  # the error handed to this row

        if serpentine and (y & 1):
            xs = range(w - 1, -1, -1)
            x_dir = -1
        else:
            xs = range(w)
            x_dir = 1

        for x in xs:
            if visible is not None and not visible[y * w + x]:
                continue  # hidden pixels neither use error nor pass any on
            p = x * 3
            sr = raw[row_off + p]
            sg = raw[row_off + p + 1]
            sb = raw[row_off + p + 2]
            r = sr + cur[p]
            g = sg + cur[p + 1]
            b = sb + cur[p + 2]
            if boost > 1.0:
                nr, ng, nb = _nearest(
                    sr + cur[p] * boost, sg + cur[p + 1] * boost, sb + cur[p + 2] * boost, palette
                )
            else:
                nr, ng, nb = _nearest(r, g, b, palette)
            out[row_off + p] = nr
            out[row_off + p + 1] = ng
            out[row_off + p + 2] = nb

            if strength > 0.0:
                er = r - nr
                eg = g - ng
                eb = b - nb
                for dx, dy, wt in scaled_kernel:
                    nx = x + dx * x_dir
                    if 0 <= nx < w and y + dy < h:
                        trow = buf[dy]
                        tp = nx * 3
                        trow[tp] += er * wt
                        trow[tp + 1] += eg * wt
                        trow[tp + 2] += eb * wt

        # Rotate rolling buffers.
        recycled = buf.pop(0)
        for i in range(stride):
            recycled[i] = 0.0
        buf.append(recycled)

    return Image.frombytes("RGB", (w, h), bytes(out))


def apply_dither(image, settings):
    method = str(settings.get("method", "atkinson"))
    valid_methods = (*KERNELS, "bayer-4x4", "bayer-8x8")
    if method not in valid_methods:
        raise ValueError(f"unknown method {method!r}; expected one of {', '.join(valid_methods)}")

    palette_name = str(settings.get("palette", "monochrome"))
    palette = _resolve_palette(palette_name, settings.get("colors", "#111111,#f5f1e6"))
    serpentine = bool(settings.get("serpentine", True))
    strength = float(settings.get("strength", 1.0))
    if not (0.0 <= strength <= 1.5):
        raise ValueError("strength must be between 0.0 and 1.5")

    scale = int(settings.get("scale", 1))
    if not (1 <= scale <= 8):
        raise ValueError("scale must be an integer between 1 and 8")

    has_alpha = image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info)
    alpha = image.convert("RGBA").getchannel("A") if has_alpha else None
    rgb = image.convert("RGB")
    orig_size = rgb.size
    # One byte per pixel, zero where the pixel is fully transparent; None when nothing is hidden.
    visible = alpha.tobytes() if alpha is not None and alpha.getextrema()[0] == 0 else None
    shown = visible

    if scale > 1:
        sw = max(1, orig_size[0] // scale)
        sh = max(1, orig_size[1] // scale)
        if visible is None:
            work = rgb.resize((sw, sh), Image.Resampling.LANCZOS)
        else:
            work, shown = _shrink_visible(rgb, visible, (sw, sh))
    else:
        work = rgb

    if method == "bayer-4x4":
        result = _ordered_dither(work, palette, BAYER_4, strength)
    elif method == "bayer-8x8":
        result = _ordered_dither(work, palette, BAYER_8, strength)
    else:
        result = _error_diffusion(work, palette, KERNELS[method], serpentine, strength, shown)

    if scale > 1:
        result = result.resize(orig_size, Image.Resampling.NEAREST)

    if visible is not None:
        # Give hidden pixels one fixed palette colour, so no trace of what was under them is kept.
        result.paste(palette[0], (0, 0), alpha.point(lambda a: 0 if a else 255))
    if alpha is not None:
        result = result.convert("RGBA")
        result.putalpha(alpha)
    return result
