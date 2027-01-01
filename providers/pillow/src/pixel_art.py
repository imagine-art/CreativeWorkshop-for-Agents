"""Retro pixel-art conversion with palette quantization, dithering and sprite outlines."""
import re

from PIL import Image

_HEX_RE = re.compile(r"^#?([0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")

# 4x4 Bayer threshold matrix normalized to [-0.5, 0.5).
_BAYER4 = (
    ((0 / 16.0) - 0.5, (8 / 16.0) - 0.5, (2 / 16.0) - 0.5, (10 / 16.0) - 0.5),
    ((12 / 16.0) - 0.5, (4 / 16.0) - 0.5, (14 / 16.0) - 0.5, (6 / 16.0) - 0.5),
    ((3 / 16.0) - 0.5, (11 / 16.0) - 0.5, (1 / 16.0) - 0.5, (9 / 16.0) - 0.5),
    ((15 / 16.0) - 0.5, (7 / 16.0) - 0.5, (13 / 16.0) - 0.5, (5 / 16.0) - 0.5),
)

PALETTES = {
    "gameboy": (
        (15, 56, 15),
        (48, 98, 48),
        (139, 172, 15),
        (155, 188, 15),
    ),
    "pico8": (
        (0, 0, 0),
        (29, 43, 83),
        (126, 37, 83),
        (0, 135, 81),
        (171, 82, 54),
        (95, 87, 79),
        (194, 195, 199),
        (255, 241, 232),
        (255, 0, 77),
        (255, 163, 0),
        (255, 236, 39),
        (0, 228, 54),
        (41, 173, 255),
        (131, 118, 156),
        (255, 119, 168),
        (255, 204, 170),
    ),
    "nes": (
        (0, 0, 0),
        (252, 252, 252),
        (124, 124, 124),
        (188, 188, 188),
        (168, 16, 0),
        (248, 56, 0),
        (228, 92, 16),
        (240, 208, 176),
        (172, 124, 0),
        (248, 184, 0),
        (0, 120, 0),
        (0, 184, 0),
        (0, 168, 68),
        (0, 136, 136),
        (0, 88, 248),
        (60, 188, 252),
        (104, 68, 252),
        (216, 0, 204),
    ),
    "c64": (
        (0, 0, 0),
        (255, 255, 255),
        (136, 57, 50),
        (103, 182, 189),
        (139, 63, 150),
        (85, 160, 73),
        (64, 49, 141),
        (191, 206, 114),
        (139, 84, 41),
        (87, 66, 0),
        (184, 105, 98),
        (80, 80, 80),
        (120, 120, 120),
        (148, 224, 137),
        (120, 105, 196),
        (159, 159, 159),
    ),
    "cga": (
        (0, 0, 0),
        (85, 255, 255),
        (255, 85, 255),
        (255, 255, 255),
    ),
    "sepia": (
        (24, 15, 10),
        (64, 41, 26),
        (112, 74, 46),
        (164, 118, 78),
        (212, 174, 130),
        (245, 228, 198),
    ),
    "grayscale": (
        (16, 16, 16),
        (96, 96, 96),
        (176, 176, 176),
        (244, 244, 244),
    ),
}


def _parse_custom_palette(text):
    tokens = [part.strip() for part in str(text or "").split(",") if part.strip()]
    if len(tokens) < 2:
        raise ValueError("custom_palette needs at least 2 comma-separated hex colours, such as #0f380f,#9bbc0f")
    if len(tokens) > 256:
        raise ValueError("custom_palette supports at most 256 colours")
    colors = []
    for token in tokens:
        match = _HEX_RE.match(token)
        if not match:
            raise ValueError(f"invalid hex colour in custom_palette: {token!r}")
        raw = match.group(1)
        if len(raw) == 3:
            raw = "".join(ch * 2 for ch in raw)
        colors.append((int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16)))
    return tuple(dict.fromkeys(colors))


def _premultiplied_downsample(image, grid_w, grid_h):
    """Downsample RGB/RGBA cleanly without letting hidden RGB under alpha == 0 bleed into visible pixels."""
    has_alpha = image.mode in ("RGBA", "LA", "PA") or (image.mode == "P" and "transparency" in image.info)
    if not has_alpha:
        small = image.convert("RGB").resize((grid_w, grid_h), Image.Resampling.BOX)
        return small, None

    rgba = image.convert("RGBA")
    src_bytes = rgba.tobytes()
    # Premultiply RGB by alpha so transparent pixels contribute zero colour to the box average.
    prem = bytearray(len(src_bytes))
    for i in range(0, len(src_bytes), 4):
        a = src_bytes[i + 3]
        if a:
            prem[i] = (src_bytes[i] * a + 127) // 255
            prem[i + 1] = (src_bytes[i + 1] * a + 127) // 255
            prem[i + 2] = (src_bytes[i + 2] * a + 127) // 255
            prem[i + 3] = a
    # RGBa tells Pillow these channels are already premultiplied.
    small = Image.frombytes("RGBa", rgba.size, bytes(prem)).resize((grid_w, grid_h), Image.Resampling.BOX)
    sbytes = small.tobytes()
    rgb_out = bytearray(grid_w * grid_h * 3)
    alpha_out = bytearray(grid_w * grid_h)
    for idx in range(grid_w * grid_h):
        si = idx * 4
        a = sbytes[si + 3]
        if a >= 128:
            # Crisp pixel-art alpha cutoff + un-premultiply visible colour.
            di = idx * 3
            rgb_out[di] = min(255, (sbytes[si] * 255 + (a // 2)) // a)
            rgb_out[di + 1] = min(255, (sbytes[si + 1] * 255 + (a // 2)) // a)
            rgb_out[di + 2] = min(255, (sbytes[si + 2] * 255 + (a // 2)) // a)
            alpha_out[idx] = 255
        else:
            alpha_out[idx] = 0
    return (
        Image.frombytes("RGB", (grid_w, grid_h), bytes(rgb_out)),
        Image.frombytes("L", (grid_w, grid_h), bytes(alpha_out)),
    )


def _extract_auto_palette(small_rgb, mask, max_colors):
    """Build a deterministic palette from only the visible pixels of the downsampled grid."""
    pixels = list(small_rgb.get_flattened_data())
    if mask is not None:
        mdata = list(mask.get_flattened_data())
        visible = [px for px, a in zip(pixels, mdata) if a > 0]
    else:
        visible = pixels
    if not visible:
        return ((0, 0, 0),)
    unique = tuple(dict.fromkeys(visible))
    if len(unique) <= max_colors:
        return unique
    strip = Image.new("RGB", (len(visible), 1))
    strip.putdata(visible)
    quant = strip.quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    raw_pal = quant.getpalette()[: max_colors * 3]
    used = sorted(set(quant.get_flattened_data()))
    palette = tuple((raw_pal[idx * 3], raw_pal[idx * 3 + 1], raw_pal[idx * 3 + 2]) for idx in used)
    return palette or ((0, 0, 0),)


def _nearest_color(r, g, b, palette):
    """Perceptual redmean nearest-colour lookup."""
    best = palette[0]
    best_dist = 1e18
    for pr, pg, pb in palette:
        rmean = (r + pr) * 0.5
        dr = r - pr
        dg = g - pg
        db = b - pb
        dist = (2.0 + rmean / 256.0) * dr * dr + 4.0 * dg * dg + (2.0 + (255.0 - rmean) / 256.0) * db * db
        if dist < best_dist:
            best_dist = dist
            best = (pr, pg, pb)
    return best


def _quantize_grid(small_rgb, mask, palette, dither_mode):
    w, h = small_rgb.size
    src = list(small_rgb.get_flattened_data())
    mdata = list(mask.get_flattened_data()) if mask is not None else None
    out = [(0, 0, 0)] * (w * h)
    cache = {}

    def match(r, g, b):
        ri = 0 if r < 0 else (255 if r > 255 else int(r + 0.5))
        gi = 0 if g < 0 else (255 if g > 255 else int(g + 0.5))
        bi = 0 if b < 0 else (255 if b > 255 else int(b + 0.5))
        key = (ri, gi, bi)
        hit = cache.get(key)
        if hit is None:
            hit = _nearest_color(ri, gi, bi, palette)
            cache[key] = hit
        return hit

    if dither_mode == "floyd-steinberg":
        buf = [[float(px[0]), float(px[1]), float(px[2])] for px in src]
        for y in range(h):
            row = y * w
            for x in range(w):
                idx = row + x
                if mdata is not None and mdata[idx] == 0:
                    continue
                old_r, old_g, old_b = buf[idx]
                nr, ng, nb = match(old_r, old_g, old_b)
                out[idx] = (nr, ng, nb)
                er, eg, eb = old_r - nr, old_g - ng, old_b - nb
                for dx, dy, weight in ((1, 0, 7 / 16.0), (-1, 1, 3 / 16.0), (0, 1, 5 / 16.0), (1, 1, 1 / 16.0)):
                    nx, ny = x + dx, y + dy
                    if 0 <= nx < w and 0 <= ny < h:
                        nidx = ny * w + nx
                        if mdata is None or mdata[nidx] > 0:
                            buf[nidx][0] += er * weight
                            buf[nidx][1] += eg * weight
                            buf[nidx][2] += eb * weight
    else:
        spread = 36.0 if dither_mode == "ordered" else 0.0
        for y in range(h):
            bayer_row = _BAYER4[y & 3]
            row = y * w
            for x in range(w):
                idx = row + x
                if mdata is not None and mdata[idx] == 0:
                    continue
                r, g, b = src[idx]
                if spread:
                    delta = bayer_row[x & 3] * spread
                    out[idx] = match(r + delta, g + delta, b + delta)
                else:
                    out[idx] = match(r, g, b)

    img = Image.new("RGB", (w, h))
    img.putdata(out)
    return img


def _apply_outline(grid_rgb, mask, outline_mode):
    """Draw a 1-grid-pixel outline around opaque sprite shapes."""
    if outline_mode == "none" or mask is None:
        return grid_rgb, mask
    w, h = grid_rgb.size
    rgb_data = list(grid_rgb.get_flattened_data())
    a_data = list(mask.get_flattened_data())
    new_rgb = list(rgb_data)
    new_a = list(a_data)

    for y in range(h):
        row = y * w
        for x in range(w):
            idx = row + x
            if a_data[idx] > 0:
                continue
            neighbors = []
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nx, ny = x + dx, y + dy
                if 0 <= nx < w and 0 <= ny < h:
                    nidx = ny * w + nx
                    if a_data[nidx] > 0:
                        neighbors.append(rgb_data[nidx])
            if not neighbors:
                continue
            if outline_mode == "black":
                new_rgb[idx] = (0, 0, 0)
            else:
                ar = sum(c[0] for c in neighbors) // len(neighbors)
                ag = sum(c[1] for c in neighbors) // len(neighbors)
                ab = sum(c[2] for c in neighbors) // len(neighbors)
                new_rgb[idx] = (ar // 3, ag // 3, ab // 3)
            new_a[idx] = 255

    out_rgb = Image.new("RGB", (w, h))
    out_rgb.putdata(new_rgb)
    out_a = Image.new("L", (w, h))
    out_a.putdata(new_a)
    return out_rgb, out_a


def convert_pixel_art(image, settings):
    pixel_size = max(2, min(64, int(settings.get("pixel_size", 6))))
    target_width = max(0, min(512, int(settings.get("width", 0))))
    palette_name = str(settings.get("palette", "auto")).strip().lower()
    colors = max(2, min(256, int(settings.get("colors", 16))))
    custom_palette = settings.get("custom_palette", "")
    dither_mode = str(settings.get("dither", "ordered")).strip().lower()
    outline_mode = str(settings.get("outline", "none")).strip().lower()
    keep_size = bool(settings.get("keep_size", True))

    if dither_mode not in ("none", "ordered", "floyd-steinberg"):
        raise ValueError(f"unknown dither mode: {dither_mode!r}")
    if outline_mode not in ("none", "dark", "black"):
        raise ValueError(f"unknown outline mode: {outline_mode!r}")

    orig_w, orig_h = image.size
    if target_width > 0:
        grid_w = max(1, min(orig_w, target_width))
        grid_h = max(1, round(orig_h * (grid_w / float(orig_w))))
    else:
        grid_w = max(1, round(orig_w / float(pixel_size)))
        grid_h = max(1, round(orig_h / float(pixel_size)))

    small_rgb, mask = _premultiplied_downsample(image, grid_w, grid_h)

    if palette_name == "auto":
        palette = _extract_auto_palette(small_rgb, mask, colors)
    elif palette_name == "custom":
        palette = _parse_custom_palette(custom_palette)
    elif palette_name in PALETTES:
        palette = PALETTES[palette_name]
    else:
        raise ValueError(f"unknown pixel-art palette: {palette_name!r}")

    grid_rgb = _quantize_grid(small_rgb, mask, palette, dither_mode)
    grid_rgb, mask = _apply_outline(grid_rgb, mask, outline_mode)

    if mask is not None:
        result = grid_rgb.convert("RGBA")
        result.putalpha(mask)
    else:
        result = grid_rgb

    if keep_size and result.size != (orig_w, orig_h):
        result = result.resize((orig_w, orig_h), Image.Resampling.NEAREST)
    return result
