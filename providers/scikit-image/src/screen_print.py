"""Separate a picture into the films of a screen print."""
import csv
import io
import math
import os
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageCms, ImageOps
from scipy import ndimage

import films
import inks

MOST_PIXELS = 400_000_000       # of one film
LONGEST = 4000                  # pixels of the picture that the inks are worked out on
FAINT = 0.02                    # opacity below which nothing is printed
FINE = 300                      # pixels per inch it is enlarged to, so that outlines are smooth


def _hex(rgb):
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(v) * 255)) for v in rgb))


def _parse(text, what):
    found = re.fullmatch(r"#?([0-9a-fA-F]{6}|[0-9a-fA-F]{3})", text.strip())
    if not found:
        raise ValueError(f"{what} needs colours as hex, such as #1d3557, not {text.strip()!r}")
    digits = found[1] if len(found[1]) == 6 else "".join(c * 2 for c in found[1])
    return np.array([int(digits[i:i + 2], 16) for i in (0, 2, 4)]) / 255


def _load(path):
    """The first picture of the file, upright, as sRGB values and opacity."""
    with Image.open(path) as im:
        im.seek(0)
        profile, im = im.info.get("icc_profile"), ImageOps.exif_transpose(im)
        if im.mode.startswith("I;16"):
            im = Image.fromarray((np.asarray(im) >> 8).astype(np.uint8), "L")
        elif im.mode in ("I", "F"):
            values = np.asarray(im, dtype=np.float64)
            im = Image.fromarray((values / (257 if values.max() > 255 else 1)).clip(0, 255).astype(np.uint8), "L")
        alpha = im.convert("RGBA").getchannel("A") if im.has_transparency_data else Image.new("L", im.size, 255)
        if profile and im.mode in ("RGB", "RGBA", "CMYK", "L"):
            try:
                base = im.convert("RGB") if im.mode == "RGBA" else im
                im = ImageCms.profileToProfile(base, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                               ImageCms.createProfile("sRGB"), outputMode="RGB")
            except ImageCms.PyCMSError:
                pass        # a profile that does not fit the pixels says nothing about them
        im = im.convert("RGBA").convert("RGB")
    if max(im.size) > LONGEST:
        small = tuple(max(round(v * LONGEST / max(im.size)), 1) for v in im.size)
        im, alpha = im.resize(small, Image.Resampling.BOX), alpha.resize(small, Image.Resampling.BOX)
    return np.asarray(im), np.asarray(alpha).astype(np.float32) / 255


def _skip_background(rgb, alpha):
    """Make one plain colour around the artwork transparent, with a clean rim. None if there is no such colour."""
    rim = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
    seen = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    if seen.min() < 0.99:
        return None
    plain = np.median(rim, axis=0)
    if (np.abs(rim - plain).max(axis=1) <= 10).mean() < 0.95:
        return None
    parts, _ = ndimage.label(np.abs(rgb - plain).max(axis=2) <= 10)
    outside = np.unique(np.concatenate([parts[0], parts[-1], parts[:, 0], parts[:, -1]]))
    empty = np.isin(parts, outside[outside > 0])
    specks, count = ndimage.label(~empty, np.ones((3, 3)))      # JPEG scatters faint dots around the artwork
    if count:
        spots = np.arange(1, count + 1)
        faint = ndimage.maximum(np.abs(rgb - plain).max(axis=2), specks, spots) < 60
        empty |= np.isin(specks, spots[faint & (ndimage.sum_labels(~empty, specks, spots) < 25)])
    if empty.all():
        raise ValueError("the picture is one plain colour. Set background to print if it should be printed")
    # The rim is a blend of the background and the colour a little further in. Take the two apart.
    depth = ndimage.distance_transform_edt(~empty)
    deep = depth > 2.5
    if not deep.any():
        return rgb, np.where(empty, 0, alpha), plain
    away, at = ndimage.distance_transform_edt(~deep, return_indices=True)
    behind = rgb[tuple(at)].astype(np.float32)
    line = behind - plain
    share = ((rgb - plain) * line).sum(axis=2) / np.maximum((line ** 2).sum(axis=2), 1)
    blend = (depth > 0) & ~deep & (away < 4)
    # Only a real blend lies on the line between the two. A thin dark outline does not, and stays as it is.
    blend &= np.linalg.norm(rgb - plain - share[..., None] * line, axis=2) < 25
    blend &= share < 1.05
    # JPEG tints the background next to the artwork. That is still background.
    near = np.linalg.norm(rgb - plain, axis=2)
    empty |= ~deep & (3 * near < np.linalg.norm(rgb - behind, axis=2))
    clean = np.where(blend[..., None], behind, rgb).round().astype(np.uint8)
    return clean, np.where(empty, 0, np.where(blend, np.clip(share, 0, 1), alpha)).astype(np.float32), plain


def _enlarge(rgb, alpha, size):
    if size == rgb.shape[1::-1]:
        return rgb, alpha
    big = Image.fromarray(rgb).resize(size, Image.Resampling.BICUBIC)
    clear = Image.fromarray(alpha, "F").resize(size, Image.Resampling.BICUBIC)
    return np.asarray(big), np.asarray(clear).clip(0, 1)


def _see_through(alpha):
    """The areas that let the fabric show through on purpose. The soft rim of a shape is too narrow to count."""
    return ndimage.binary_opening((alpha > FAINT) & (alpha < 0.98), np.ones((5, 5)))


def _pick(rgb, seen, faded, garment, s, notes):
    """The inks, in no order, and whether they print solid."""
    shading, most = s.get("shading", "auto"), int(s.get("colors", 6))
    given = [_parse(t, "inks") for t in s.get("inks", "").split(",") if t.strip()]
    flat = inks.flat_colors(rgb, seen) if shading == "solid" or shading == "auto" and not faded else None

    def differs(c, others, by=inks.SAME):
        return all(np.linalg.norm(inks.lab(c) - inks.lab(o)) > by for o in others)
    if given:
        found = []
        for c in given:
            if differs(c, [garment, *found], 1):
                found.append(c)
            else:
                notes.append(f"{_hex(c)} is the colour of the garment or given twice, so it gets no film")
        solid = flat is not None and all(not differs(c, [garment, *found], 12) for c in flat)
    elif flat is not None and (len([c for c in flat if differs(c, [garment])]) <= most):
        found, solid = [c for c in flat if differs(c, [garment])], True
    elif shading == "solid":
        found, solid = inks.posterize(rgb, seen, garment, most), True
    else:
        found, solid = inks.choose(rgb, seen, garment, most), False
    if given and not found:
        raise ValueError("every ink in inks has the colour of the garment. Add another one")
    if not found:
        raise ValueError("nothing to print: the picture has only the colour of the garment. Set another garment colour")
    return found, solid if shading == "auto" else shading == "solid"


def _trap(amounts, radius):
    """Let every solid ink run under its darker neighbours. The amounts are in printing order, light inks first."""
    solid = amounts > 0.99
    for i in range(len(amounts) - 1):
        under = solid[i + 1:].any(axis=0)
        if solid[i].any() and under.any():
            spread = films.grow(solid[i].astype(np.float32), radius)
            amounts[i] = np.where(under, np.maximum(amounts[i], spread), amounts[i])


def _preview(layers, colors, needs_base, garment, size, path):
    """The expected print: every dot in its colour, on the colour of the garment."""
    ground = inks.linear(garment)
    dark = needs_base is not None
    # Rows: the top ink, 0 for none. Columns: without and with the white base below.
    table = np.empty((len(colors) + 1, 2, 3), np.float32)
    table[0] = [ground, inks.linear(np.ones(3))]
    for i, c in enumerate(colors, 1):
        c = inks.linear(c)
        weak = dark and needs_base[i - 1]
        table[i] = [inks.WEAK * c + (1 - inks.WEAK) * ground if weak else c, c]
    rows = []
    for strips in zip(*layers):
        top = np.zeros(strips[0].shape, np.int8)
        below = np.zeros(strips[0].shape, np.int8)
        for i, strip in enumerate(strips):
            if dark and i == 0:
                below[strip] = 1
            else:
                top[strip] = i + (not dark)
        light = table[top, below]
        high, wide = light.shape[0] // 2, light.shape[1] // 2
        if high:
            rows.append(light[:high * 2, :wide * 2].reshape(high, 2, wide, 2, 3).mean(axis=(1, 3)))
    light = np.concatenate(rows)
    edge = max(light.shape[:2]) // 20
    light = np.pad(light, ((edge, edge), (edge, edge), (0, 0)), constant_values=np.nan)
    light = np.where(np.isnan(light), ground.astype(np.float32), light)
    Image.fromarray(np.rint(inks.encoded(light) * 255).astype(np.uint8), "RGB").save(path, dpi=(size, size))


def separate(inp, s, out_dir):
    notes, garment = [], _parse(s.get("garment", "#ffffff"), "garment")
    rgb, alpha = _load(inp)
    if s.get("background", "skip") == "skip":
        cut = _skip_background(rgb, alpha)
        if cut is not None:
            rgb, alpha, plain = cut
            if np.linalg.norm(inks.lab(plain / 255) - inks.lab(garment)) > inks.SAME:
                notes.append(f"the plain background {_hex(plain / 255)} is left out. Set background to print to keep it")
    seen = alpha > FAINT        # a see-through colour is still a colour, however light it prints
    if not seen.any():
        raise ValueError("nothing to print: the picture is fully transparent")
    y, x = np.nonzero(seen)
    part = slice(y.min(), y.max() + 1), slice(x.min(), x.max() + 1)
    rgb, alpha, seen = rgb[part], alpha[part], seen[part]
    if not seen.all():      # hidden pixels take the colour next to them, so that nothing else bleeds in at the rim
        rgb = rgb[tuple(ndimage.distance_transform_edt(~seen, return_distances=False, return_indices=True))]

    width = float(s.get("width", 280))
    height = width * rgb.shape[0] / rgb.shape[1]
    dpi = int(s.get("film_dpi", 720))
    size = tuple(max(round(v / 25.4 * dpi), 1) for v in (width, height))
    if size[0] * size[1] > MOST_PIXELS:
        raise ValueError(f"a print of {width:.0f} x {height:.0f} mm is too large for {dpi} dots per inch. "
                         "Lower film_dpi or width")
    page = films.page_size(s.get("paper", "fit"), width, height)
    if page is None:
        room = max(min((w - 2 * films.BORDER), (h - 2 * films.BORDER) * width / height)
                   for w, h in (films.PAPER[s["paper"]], films.PAPER[s["paper"]][::-1]))
        raise ValueError(f"a print of {width:.0f} x {height:.0f} mm and its marks do not fit on {s['paper']}. "
                         f"Set width to {math.floor(room)} or less, or paper to fit")
    sharp = rgb.shape[1] / (width / 25.4)
    if sharp < 100:
        notes.append(f"the picture has only {sharp:.0f} pixels per inch at this size, so fine detail looks soft")

    veil = _see_through(alpha)
    found, solid = _pick(rgb, seen, bool(veil.any()), garment, s, notes)
    if solid and veil.any():
        alpha = np.where(veil, 1, alpha).astype(np.float32)
        notes.append("see-through parts are printed at full strength. Set shading to dots to keep them light")
    found.sort(key=lambda c: -inks.lab(c)[0])       # light inks first: the darker ones cover the overlap
    palette = np.array([garment, *found])
    scale = max(min(FINE / sharp, LONGEST / max(rgb.shape[:2])), 1)
    work = tuple(max(round(v * scale), 1) for v in rgb.shape[1::-1])
    big, clear = _enlarge(rgb, alpha, work)
    grain = not solid and s.get("shading") == "grain"
    lightness, ground = inks.lab(palette)[:, 0], inks.lab(garment)[0]
    needs = lightness > ground + 10
    want = s.get("base", "auto")
    only_white = all(light > 92 and np.hypot(*inks.lab(c)[1:]) < 8 for light, c in zip(lightness[needs], palette[needs]))
    base = bool(needs.any()) and (want == "on" or want == "auto" and ground < 60 and not only_white)
    if want == "on" and not base:
        notes.append("no ink is lighter than the garment, so there is no white base")

    if solid:
        # Without bare parts in the artwork, a pixel that happens to look like the garment is only noise.
        bare = (np.linalg.norm(inks.lab(rgb[seen][::7] / 255) - inks.lab(garment), axis=1) < inks.SAME).mean() > 0.002
        first = 0 if bare else 1
        chosen = inks.refine(big, inks.nearest(rgb, palette[first:]), palette[first:]) + first
        chosen[clear < 0.5] = 0
        planes = np.stack([(chosen == i).astype(np.float32) for i in range(len(palette))])
    else:
        planes = inks.shares(big, palette, needs if base and not grain else None) * clear
    # The last plane is the white base. Dots have worked it out with the inks, the others put it below every light ink.
    below = planes[-1] if len(planes) > len(palette) else planes[:len(palette)][needs].sum(axis=0)
    planes[0] = 1 - planes[1:len(palette)].sum(axis=0)
    used = [i for i in range(1, len(palette)) if planes[i].mean() > 2e-5]
    if not used:
        raise ValueError("nothing to print: every colour is closer to the garment than to an ink. Set other inks")
    for i in sorted(set(range(1, len(palette))) - set(used)):
        notes.append(f"{_hex(palette[i])} is not needed for this picture, so it gets no film")
    planes, colors, needs = planes[[0, *used]], palette[used], needs[used]
    base = base and bool(needs.any())
    fine = work[0] / width                          # pixels per millimetre
    if base:
        below = films.grow(below, -float(s.get("choke", 0.15)) * fine).clip(0, 1)

    lines, gain = float(s.get("lines", 45)), float(s.get("dot_gain", 15)) / 100
    if grain:
        wide, high = (max(round(v / 25.4 * lines * 4), 1) for v in (width, height))
        order = np.argsort(-inks.lab(np.array([garment, *colors]))[:, 0], kind="stable")
        chosen = order[films.cells(planes[order], wide, high)]
        choice = [chosen == i + 1 for i in range(len(colors))]
        if base:
            wanted = np.asarray(Image.fromarray(below, "F").resize((wide, high), Image.Resampling.BOX))
            choice.insert(0, np.isin(chosen, np.flatnonzero(needs) + 1) & (wanted > 0.002))

        def draw(index, size, _press):
            return films.squares(choice[index], size)
        turns = [None] * (len(colors) + base)
    else:
        # A later ink covers the earlier ones. Each gets the share of what the later ones leave free.
        amounts, free = np.empty_like(planes[1:]), np.ones_like(planes[0])
        for i in range(len(colors) - 1, -1, -1):
            share = planes[i + 1] / np.maximum(free, 1e-4)
            if base and i == 0:
                # The lightest ink on top of the base: a trace of it is not worth a full layer that the others hide.
                trace = np.clip(planes[1] / 0.08, 0, 1)
                share *= trace + (1 - trace) * free
            amounts[i] = np.where(free > 1e-4, share, 0).clip(0, 1)
            free = free - planes[i + 1]
        if float(s.get("trap", 0.15)) > 0:
            _trap(amounts, float(s.get("trap", 0.15)) * fine)
        layers = ([below] if base else []) + list(amounts)
        turns = [None] * len(layers) if solid else films.angles(len(layers))

        def draw(index, size, press):
            plane = layers[index] if solid or press else films.ungained(layers[index], gain).astype(np.float32)
            period = 0 if solid else size[0] / (width / 25.4) / lines
            return films.dots(plane, size, period, turns[index] or 0)

    printed = ([np.ones(3)] if base else []) + list(colors)
    # ThreadPool: NumPy and zlib leave the lock while they work, so several films are made at once.
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        packed = list(pool.map(lambda i: films.pack(draw(i, size, False)), range(len(printed))))
    rows, pages = [], []
    for i, (ink, (bits, black)) in enumerate(zip(printed, packed)):
        word = "white base" if base and i == 0 else inks.name(ink)
        rows.append({"order": i + 1, "ink": word, "color": _hex(ink), "coverage_percent": round(black * 100, 2),
                     "area_cm2": round(black * width * height / 100, 1),
                     "angle": "" if turns[i] is None else round(turns[i], 1)})
        kind = "solid" if solid else "grain" if grain else f"{lines:g} lines per inch at {turns[i]:.1f} degrees"
        pages.append(([f"{i + 1} of {len(printed)}: {word} {_hex(ink)}", f"{width:.0f} x {height:.0f} mm, {kind}"], bits))

    path, pdf, picture = (os.path.join(out_dir, n) for n in ("screen-print.zip", "films.pdf", "preview.png"))
    films.write(pages, size, (width, height), page, bool(s.get("mirror", False)), pdf)
    half = tuple(max(round(v / 25.4 * min(dpi, 300)), 2) for v in (width, height))
    _preview([draw(i, half, True) for i in range(len(printed))], colors, needs if base else None, garment,
             min(dpi, 300) / 2, picture)
    text = io.StringIO()
    writer = csv.DictWriter(text, rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("films.pdf", "preview.png", "inks.csv"):
            entry = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))        # the same picture gives the same file
            entry.compress_type = zipfile.ZIP_DEFLATED
            entry.external_attr = 0o644 << 16
            if name == "inks.csv":
                archive.writestr(entry, text.getvalue())
            else:
                made = os.path.join(out_dir, name)
                with open(made, "rb") as f:
                    archive.writestr(entry, f.read())
                os.remove(made)
    props = {"width_mm": round(width, 1), "height_mm": round(height, 1), "films": len(rows),
             "shading": "solid" if solid else "grain" if grain else "dots", "garment": _hex(garment), "inks": rows,
             "format": "zip", "bytes": os.path.getsize(path)}
    if notes:
        props["warnings"] = notes
    return {"archive": {"path": path, "format": "zip", "props": props}}
