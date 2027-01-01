"""Turn a picture into a page to paint: flat areas of few colours, each with an outline and a number, and a colour key.

The areas are found on pixels. Their borders are then followed once each, smoothed and shared by the areas on both
sides, so that lines never double and painted areas never leave a gap.
"""
import math
import os

import numpy as np
from PIL import Image
from scipy import ndimage, spatial
from skimage import color, measure, restoration

LINE, INK = "#9b9b9b", "#6f6f6f"        # pale enough to vanish under paint
MOST, FEWEST = 1600, 8                  # pixels along the longer side, and across the narrowest area
ALIKE = 5.0                             # colours nearer than this in CIELAB look like one pot of paint
# Digits and hex letters as pen strokes on a grid 4 wide and 6 high: they need no font to print the same everywhere.
STROKES = {
    "0": "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0", "1": "1,1 2.2,0 2.2,6", "2": "0,1 1,0 3,0 4,1 4,2.3 0,6 4,6",
    "3": "0,0 4,0 2,2.4 3,2.4 4,3.4 4,5 3,6 1,6 0,5", "4": "3,6 3,0 0,4 4,4",
    "5": "4,0 0.4,0 0,2.8 1,2.3 3,2.3 4,3.3 4,5 3,6 1,6 0,5",
    "6": "3.6,0 1.6,0 0,2.4 0,5 1,6 3,6 4,5 4,3.7 3,2.7 1,2.7 0,3.7", "7": "0,0 4,0 1.4,6",
    "8": "1,2.8 0,1.9 0,0.9 1,0 3,0 4,0.9 4,1.9 3,2.8 1,2.8 0,3.8 0,5 1,6 3,6 4,5 4,3.8 3,2.8",
    "9": "0.4,6 2.4,6 4,3.6 4,1 3,0 1,0 0,1 0,2.3 1,3.3 3,3.3 4,2.3",
    "A": "0,6 2,0 4,6|0.7,4 3.3,4", "B": "0,0 0,6 3,6 4,5 4,3.8 3,2.8 0,2.8|3,2.8 3.7,2 3.7,0.8 3,0 0,0",
    "C": "4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5", "D": "0,0 0,6 2.5,6 4,4.5 4,1.5 2.5,0 0,0",
    "E": "4,0 0,0 0,6 4,6|0,2.9 3,2.9", "F": "4,0 0,0 0,6|0,2.9 3,2.9",
    "#": "1.4,0.6 0.8,5.4|3.2,0.6 2.6,5.4|0.2,2 4,2|0,4 3.8,4",
}
STEP = 5.4                              # from one sign to the next on the same grid


def _palette(lab, count):
    """At most `count` colours. Small bright things count for more than their size, or a flower would turn green."""
    bins = np.floor(lab.reshape(-1, 3) / 4).astype(np.int64) + 64
    _, which, sizes = np.unique(bins @ np.array([1, 256, 65536]), return_inverse=True, return_counts=True)
    colours = np.stack([np.bincount(which.ravel(), lab[:, :, n].ravel()) for n in range(3)], 1) / sizes[:, None]
    weights = np.sqrt(sizes)
    chosen = [colours[np.argmax(weights)]]
    far = ((colours - chosen[0]) ** 2).sum(1)
    while len(chosen) < count and far.max() > ALIKE ** 2:
        chosen.append(colours[np.argmax(weights * far)])
        far = np.minimum(far, ((colours - chosen[-1]) ** 2).sum(1))
    chosen = np.array(chosen)
    for _ in range(40):
        nearest = ((colours[:, None] - chosen[None]) ** 2).sum(2).argmin(1)
        total = np.bincount(nearest, weights, len(chosen))
        moved = np.stack([np.bincount(nearest, weights * colours[:, n], len(chosen)) for n in range(3)], 1)
        moved = np.where(total[:, None] > 0, moved / np.maximum(total, 1e-9)[:, None], chosen)
        done, chosen = np.abs(moved - chosen).max() < 0.01, moved
        if done:
            break
    return chosen[np.unique(_alike(chosen, total))]


def _alike(colours, weights):
    """For each colour, the heaviest one that looks the same, which can be itself."""
    kept, same = [], np.zeros(len(colours), np.int32)
    for n in np.argsort(-weights, kind="stable"):
        near = [k for k in kept if ((colours[n] - colours[k]) ** 2).sum() <= ALIKE ** 2]
        same[n] = near[0] if near else n
        if not near:
            kept.append(n)
    return same


def _colour_map(lab, palette, soften):
    """The nearest colour of every pixel, by a vote of the pixels around it, which takes out grain and rough edges."""
    nearest = spatial.cKDTree(palette).query(lab.reshape(-1, 3))[1].reshape(lab.shape[:2]).astype(np.int32)
    voted, most = nearest.copy(), np.full(lab.shape[:2], -1, np.float32)
    for n in range(len(palette)):
        votes = ndimage.gaussian_filter((nearest == n).astype(np.float32), soften, mode="nearest")
        voted[votes > most] = n
        most = np.maximum(most, votes)
    return voted


def _areas(colours):
    """Connected areas of one colour, numbered from 0."""
    areas, count = np.zeros(colours.shape, np.int32), 0
    for n in np.unique(colours):
        marks, found = ndimage.label(colours == n)
        inside = marks > 0
        areas[inside] = marks[inside] + count - 1
        count += found
    return areas, count


def _room(areas):
    """For every pixel, how far its middle is from the border of its area."""
    padded = np.pad(areas, 1, constant_values=-1)
    middle, edge = padded[1:-1, 1:-1], np.zeros(areas.shape, bool)
    for other in (padded[:-2, 1:-1], padded[2:, 1:-1], padded[1:-1, :-2], padded[1:-1, 2:]):
        edge |= middle != other
    return ndimage.distance_transform_edt(~edge) + 0.5 if edge.any() else np.full(areas.shape, 0.5)


def _join_small(colours, palette, narrowest):
    """Give every area that is too narrow for its number to the neighbour it resembles and touches most."""
    while True:
        areas, count = _areas(colours)
        widest = np.zeros(count)
        np.maximum.at(widest, areas.ravel(), _room(areas).ravel())
        small = widest * 2 < narrowest
        if count == 1 or not small.any():
            return colours, areas, count
        size = np.bincount(areas.ravel(), minlength=count)
        first = np.zeros(count, np.int64)
        first[areas.ravel()[::-1]] = np.arange(areas.size)[::-1]
        colour = colours.ravel()[first]
        pairs = np.concatenate([np.stack([a.ravel(), b.ravel()], 1)[(a != b).ravel()] for a, b in
                                ((areas[:, 1:], areas[:, :-1]), (areas[1:], areas[:-1]))])
        pairs = np.concatenate([pairs, pairs[:, ::-1]])
        pairs, touching = np.unique(pairs[small[pairs[:, 0]]], axis=0, return_counts=True)
        unlike = np.sqrt(((palette[colour[pairs[:, 0]]] - palette[colour[pairs[:, 1]]]) ** 2).sum(1))
        liking = touching / (10 + unlike)
        joins = {}
        for n in np.lexsort((pairs[:, 1], -liking)):
            a, b = int(pairs[n, 0]), int(pairs[n, 1])
            if a not in joins and (not small[b] or (size[b], b) > (size[a], a)):    # always to a bigger one: no circles
                joins[a] = b
        new = colour.copy()
        for a in joins:
            b = a
            while b in joins:
                b = joins[b]
            new[a] = colour[b]
        colours = new[areas]


def _roomiest(groups, room):
    """The pixel with the most room in each group, as {group: place}."""
    order = np.lexsort((np.arange(room.size), -room.ravel(), groups.ravel()))
    names, first = np.unique(groups.ravel()[order], return_index=True)
    return dict(zip(names.tolist(), order[first].tolist()))


def _places(areas, room, narrowest):
    """Where the numbers go: one for each area, and one more for every part that hangs on it by a narrow neck, as
    such a part looks like an area of its own."""
    parts, _ = ndimage.label(room > max(1, narrowest / 4))
    wide = [at for part, at in _roomiest(parts, room).items() if part and room.flat[at] > 0.35 * narrowest]
    numbered = set(areas.flat[wide].tolist())
    return wide + [at for area, at in _roomiest(areas, room).items() if area not in numbered]


def _borders(areas):
    """Every border once, as (points, area on one side, area on the other). Points are corners between pixels.
    A border runs from one meeting point of three areas to the next, or all the way round."""
    padded = np.pad(areas, 1, constant_values=-1)
    links = {}
    for down in (True, False):
        one, other = (padded[1:-1, :-1], padded[1:-1, 1:]) if down else (padded[:-1, 1:-1], padded[1:, 1:-1])
        for y, x in np.argwhere(one != other).tolist():
            a, b, sides = (x, y), (x, y + 1) if down else (x + 1, y), (int(one[y, x]), int(other[y, x]))
            links.setdefault(a, []).append((b, sides))
            links.setdefault(b, []).append((a, sides))
    height, width = areas.shape
    corners = {(0, 0), (width, 0), (0, height), (width, height)}
    stops = {point for point, to in links.items() if len(to) != 2 or point in corners}
    used, borders = set(), []

    def follow(start, step, sides):
        points, here = [start, step], step
        used.add(frozenset((start, step)))
        while here not in stops and here != start:
            here = next(b for b, _ in links[here] if b != points[-2])
            used.add(frozenset((points[-1], here)))
            points.append(here)
        borders.append((points, tuple(sorted(sides))))

    for group in (sorted(stops), sorted(links)):
        for start in group:
            for step, sides in links[start]:
                if frozenset((start, step)) not in used:
                    follow(start, step, sides)
    return borders, stops


def _smooth(points, soften, closed):
    """The steps between pixels become a flowing line. The ends stay where other borders meet them."""
    line = np.array(points, np.float64)
    reach = max(1, min(int(math.ceil(soften * 3)), len(line) - 1))
    weights = np.exp(-0.5 * (np.arange(-reach, reach + 1) / soften) ** 2)
    weights /= weights.sum()
    if closed:
        ring = line[:-1]
        around = np.take(ring, np.arange(-reach, len(ring) + reach), axis=0, mode="wrap")
    else:
        around = np.concatenate([2 * line[0] - line[reach:0:-1], line, 2 * line[-1] - line[-2:-reach - 2:-1]])
    line = np.stack([np.convolve(around[:, n], weights, "valid") for n in range(2)], 1)
    if closed:
        return measure.approximate_polygon(np.concatenate([line, line[:1]]), 0.12)[:-1]
    line[0], line[-1] = points[0], points[-1]       # exactly, so that borders can be joined by their ends
    return measure.approximate_polygon(line, 0.12)


def _number(value):
    text = f"{value:.2f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _pair(point):
    return f"{_number(point[0])} {_number(point[1])}"


def _curve(line, closed, begin=True):
    """Path data through the middles of a line's pieces, with its points as handles: it never leaves the line's hull."""
    middles = (line + np.roll(line, -1, 0)) / 2
    if closed:
        return (f"M{_pair(middles[-1])}" + "".join(f"Q{_pair(p)} {_pair(m)}" for p, m in zip(line, middles)) + "Z")
    path = f"M{_pair(line[0])}" if begin else ""
    if len(line) > 2:
        path += f"L{_pair(middles[0])}" + "".join(f"Q{_pair(p)} {_pair(m)}" for p, m in zip(line[1:-1], middles[1:-1]))
    return path + f"L{_pair(line[-1])}"


def _outline(borders):
    """One closed path around an area, from its borders [(line, closed)]."""
    path = "".join(_curve(line, True) for line, closed in borders if closed)
    pieces, ends = [line for line, closed in borders if not closed], {}
    for n, line in enumerate(pieces):
        for end in (tuple(line[0]), tuple(line[-1])):
            ends.setdefault(end, []).append(n)
    left = set(range(len(pieces)))
    for n in range(len(pieces)):
        if n not in left:
            continue
        left.discard(n)
        path += _curve(pieces[n], False)
        start, here = tuple(pieces[n][0]), tuple(pieces[n][-1])
        while here != start:
            following = next(m for m in ends[here] if m in left)
            left.discard(following)
            line = pieces[following] if tuple(pieces[following][0]) == here else pieces[following][::-1]
            path += _curve(line, False, begin=False)
            here = tuple(line[-1])
        path += "Z"
    return path


def _write(text, x, y, height):
    """Path data of a text drawn with pen strokes. x, y is its top left corner."""
    unit, path = height / 6, ""
    for n, sign in enumerate(text):
        for stroke in STROKES[sign].split("|"):
            points = [tuple(map(float, point.split(","))) for point in stroke.split()]
            path += "M" + "L".join(_pair((x + (px + n * STEP) * unit, y + py * unit)) for px, py in points)
    return path


def _text_width(text, height):
    return ((len(text) - 1) * STEP + 4) * height / 6


def plan(picture, colours, narrowest, longest):
    """What to paint: the colour number of every pixel, its area, the colours, millimetres per pixel
    and the smallest width that was kept."""
    width, height = picture.size
    # An area of the smallest width should be about 16 pixels wide, for a smooth border. On a large page with small
    # areas that would take too long, so there it can go down to FEWEST, and smaller areas are not kept.
    pixels = min(MOST, max(400, longest / narrowest * 16))
    scale = pixels / max(height, width)
    size = max(1, round(width * scale)), max(1, round(height * scale))
    picture = np.asarray(picture.resize(size, Image.Resampling.LANCZOS))
    across = longest / max(size)
    narrowest = max(narrowest, FEWEST * across)
    # Flatten the texture inside things and keep their edges.
    picture = np.float32(picture) / 255
    flat = restoration.denoise_tv_chambolle(picture, weight=0.06, max_num_iter=30, channel_axis=-1)
    lab = color.rgb2lab(np.clip(flat, 0, 1))
    palette = _palette(lab, colours)
    found = _colour_map(lab, palette, max(1.0, 0.12 * narrowest / across))
    found, areas, count = _join_small(found, palette, narrowest / across)
    # Each paint is the median of what it covers, so that pixels on a border do not sway it. Joined areas can bring two of them so close that one will do.
    while True:
        used, found = np.unique(found, return_inverse=True)
        found = found.reshape(areas.shape)
        sizes = np.bincount(found.ravel())
        middles = np.stack([ndimage.median(picture[:, :, n], found, np.arange(len(used))) for n in range(3)], 1)
        shades = color.rgb2lab(middles)
        same = _alike(shades, sizes)
        if len(np.unique(same)) == len(used):
            break
        found = same[found]
        areas, count = _areas(found)
    order = np.argsort(-shades[:, 0], kind="stable")        # light colours first, as they are painted first
    rank = np.empty(len(used), np.int32)
    rank[order] = np.arange(len(used))
    return rank[found], areas, count, np.rint(middles[order] * 255).astype(int), across, narrowest


def _hex(colour):
    return "#{:02X}{:02X}{:02X}".format(*colour)


def _key(paints, top, width, scale):
    """The colour key: a filled box, the number and the colour's code for each paint. Returns SVG and the new height."""
    box, cell, row = 8 * scale, 30 * scale, 11 * scale
    # A narrow portrait still needs room for a multi-column key below the picture.
    width = max(width, min(4, len(paints)) * cell)
    columns = max(1, int((width + 1e-6) // cell))
    items = ""
    for n, colour in enumerate(paints):
        x, y = (n % columns) * cell, top + (n // columns) * row
        items += (f'<rect x="{_number(x)}" y="{_number(y)}" width="{_number(box)}" height="{_number(box)}" '
                  f'fill="{_hex(colour)}" stroke="{LINE}"/>'
                  f'<path d="{_write(str(n + 1), x + box + 1.5 * scale, y + 0.4 * scale, 3.6 * scale)}'
                  f'{_write(_hex(colour), x + box + 1.5 * scale, y + 5.6 * scale, 2 * scale)}" stroke="{INK}"/>')
    rows = math.ceil(len(paints) / columns)
    return items, top + rows * row - (row - box), max(width, cell)


def draw(picture, settings, out_dir):
    """Write the page for an sRGB picture."""
    colours = int(settings.get("colors", 20))
    longest = float(settings.get("size", 200))
    finished = settings.get("show", "page") == "finished"
    numbers, areas, count, paints, across, narrowest = plan(
        picture, colours, float(settings.get("smallest_area", 5)), longest)
    height, width = (side * across for side in areas.shape)
    pen = min(longest / 1000, narrowest / 20)

    borders, stops = _borders(areas)
    soften, lines, around = max(1.5, 0.15 * narrowest / across), [], {}
    for points, sides in borders:
        closed = points[0] == points[-1] and points[0] not in stops
        line = _smooth(points, soften, closed) * across
        lines.append((line, closed))
        for side in sides:
            if side >= 0:
                around.setdefault(side, []).append((line, closed))

    room = _room(areas)
    if finished:
        # A thin line in the same colour hides the hairline that viewers leave between two shapes.
        drawing = f'<g id="areas" fill-rule="evenodd" stroke-width="{_number(pen)}" stroke-linejoin="round">'
        first = np.unique(areas, return_index=True)[1]
        for n in range(count):
            colour = _hex(paints[numbers.ravel()[first[n]]])
            drawing += f'<path d="{_outline(around[n])}" fill="{colour}" stroke="{colour}"/>'
        drawing += "</g>"
    else:
        drawing = (f'<g id="lines" fill="none" stroke="{LINE}" stroke-width="{_number(pen)}" stroke-linecap="round" '
                   f'stroke-linejoin="round"><path d="{"".join(_curve(*line) for line in lines)}"/></g>'
                   f'<g id="numbers" fill="none" stroke="{INK}" stroke-width="{_number(pen * 0.8)}" '
                   'stroke-linecap="round" stroke-linejoin="round">')
        tallest = min(8.0, max(2.5, longest / 60))
        room, places = room.ravel(), _places(areas, room, narrowest / across)
        for at in places:
            text = str(numbers.ravel()[at] + 1)
            tall = min(tallest, 0.85 * room[at] * across * 2 / math.hypot(1, _text_width(text, 1)))
            x, y = (at % areas.shape[1] + 0.5) * across, (at // areas.shape[1] + 0.5) * across
            drawing += f'<path d="{_write(text, x - _text_width(text, tall) / 2, y - tall / 2, tall)}"/>'
        drawing += "</g>"

    full_width, full_height = width, height
    if settings.get("key", True):
        scale = min(3.0, max(0.4, longest / 240))
        items, full_height, full_width = _key(paints, height + 5 * scale, width, scale)
        drawing += (f'<g id="key" fill="none" stroke-width="{_number(0.25 * scale)}" stroke-linecap="round" '
                    f'stroke-linejoin="round">{items}</g>')
    edge = pen          # room for the outer line
    left, wide, high = _number(-edge), _number(full_width + 2 * edge), _number(full_height + 2 * edge)
    out = os.path.join(out_dir, "paint-by-numbers.svg")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{wide}mm" height="{high}mm" '
                f'viewBox="{left} {left} {wide} {high}"><rect x="{left}" y="{left}" width="{wide}" height="{high}" '
                f'fill="#ffffff"/>{drawing}</svg>\n')
    return {"path": out, "format": "svg", "props": {"colors": len(paints), "areas": count}}
