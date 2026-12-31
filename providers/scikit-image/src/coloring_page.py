"""Coloring pages: a photo becomes clean black outlines on white paper, ready to print and colour in.

The outlines are found on a simplified copy of the picture, in colour as well as in brightness, so a red
apple on a green leaf of the same lightness still gets its line. Specks and short scratches are dropped,
small gaps are closed so areas can be coloured without the crayon running out, and every line is drawn
again with one even width, as in a printed colouring book.
"""
import numpy as np
from scipy import ndimage, spatial
from skimage import color, feature, morphology, restoration, transform
from skimage.draw import line as segment

WORK = 1200            # the longer side, in pixels, on which the lines are found
# detail: (smoothing, Canny sigma at WORK, edge strength in Lab units, shortest stroke and smallest hole at WORK)
DETAIL = {
    "low": (0.18, 3.5, 14.0, 110, 30),
    "medium": (0.12, 2.5, 10.0, 60, 20),
    "high": (0.07, 1.8, 7.0, 30, 12),
}
LINES = {"thin": 0.0016, "medium": 0.0028, "bold": 0.0048}     # line width as a share of the picture's longer side
THINNEST = 2.0          # pixels; anything thinner breaks up when printed
PAGES = {"a4": (210.0, 297.0), "letter": (215.9, 279.4)}       # millimetres, upright
PAGE_DPI = 300
MARGIN = 12.0           # millimetres of white around the picture on a page
CROWD = 0.012          # strokes are counted over this share of the longer side
BUSY = 0.07            # where more than this share of pixels around is stroke, the area is busy
STRONG = 2.2           # how much stronger an edge must be to be drawn in a busy area
STRONGEST = 22.0       # and at least this strong, whatever the detail
GAP = 0.015            # a line that stops this share of the longer side short of another is joined to it
CHROMA = 1.4            # a colour change must be this much stronger than a lightness change to be drawn


def _choice(settings, name, options, default):
    value = str(settings.get(name, default)).strip().lower()
    if value not in options:
        raise ValueError(f"{name} must be one of {', '.join(options)}, not {settings.get(name)!r}")
    return value


def _paper(rgb, alpha):
    """Transparent parts become white paper, so a cutout gets its outline and nothing behind it."""
    if alpha is None:
        return rgb
    return rgb * alpha[..., None] + (1.0 - alpha[..., None])


def find_lines(rgb, alpha, detail):
    """The ink on a picture at most WORK pixels long: one-pixel strokes plus small filled spots."""
    smoothing, sigma, strength, shortest, smallest = DETAIL[detail]
    height, width = rgb.shape[:2]
    shrink = min(1.0, WORK / max(height, width))
    if shrink < 1.0:
        shape = (max(1, round(height * shrink)), max(1, round(width * shrink)))
        rgb = transform.resize(rgb, shape + (3,), order=1, anti_aliasing=True)
        if alpha is not None:
            alpha = transform.resize(alpha, shape, order=1, anti_aliasing=True)
    length = max(rgb.shape[:2]) / WORK          # sizes below are given for a picture WORK pixels long
    lab = color.rgb2lab(np.clip(_paper(rgb, alpha), 0.0, 1.0))
    low, high = np.percentile(lab[..., 0], (1, 99))
    if high - low > 8.0:        # a dim or hazy photo gets the same lines as a crisp one; a flat one is left flat
        lab[..., 0] = np.clip((lab[..., 0] - low) * (100.0 / (high - low)), 0.0, 100.0)
    layers = [lab[..., 0], lab[..., 1] / CHROMA, lab[..., 2] / CHROMA]
    if alpha is not None:
        layers.append(alpha * 100.0)            # the outline of a cutout, even where it meets white
    stack = np.stack(layers, axis=-1) / 100.0
    smooth = restoration.denoise_tv_chambolle(stack, weight=smoothing, channel_axis=-1, max_num_iter=60) * 100.0
    blur = max(0.7, sigma * length)
    gain = blur / sigma        # a smaller picture has steeper edges per pixel; count them as on a WORK picture
    strokes = np.zeros(smooth.shape[:2], bool)
    strong = np.zeros(smooth.shape[:2], bool)
    for layer in np.moveaxis(smooth, -1, 0):
        if np.ptp(layer) * gain < strength * 0.4:
            continue            # nothing in this layer could reach the threshold
        for found, high in ((strokes, strength), (strong, max(strength * STRONG, STRONGEST))):
            found |= feature.canny(layer * gain, sigma=blur, low_threshold=high * 0.45,
                                   high_threshold=high, mode="nearest")
    if not strokes.any():
        return strokes
    # Grass, fur and gravel leave a crowd of strokes. Where strokes crowd, only the strong edges stay.
    crowd = ndimage.gaussian_filter(strokes.astype(np.float32), max(2.0, CROWD * max(strokes.shape)))
    strokes &= (crowd < BUSY) | ndimage.binary_dilation(strong, iterations=1)
    # Lines a pixel or two apart become one, and short breaks close, before they are thinned again.
    strokes = morphology.skeletonize(ndimage.binary_dilation(strokes, iterations=1))
    labels, _ = ndimage.label(strokes, structure=np.ones((3, 3)))
    sizes = np.bincount(labels.ravel())
    keep = sizes >= max(3, shortest * length)
    keep[0] = False
    strokes = _join(keep[labels], GAP * max(strokes.shape))
    # Areas too small to colour in are filled, as pupils and nostrils are in a drawn colouring book.
    holes, _ = ndimage.label(~strokes)
    areas = np.bincount(holes.ravel())
    tiny = areas < max(2, smallest * length * length)
    tiny[0] = False
    return strokes | tiny[holes]


def _join(strokes, reach):
    """Joins each loose end to the nearest other line within reach, so the areas between lines close."""
    labels, count = ndimage.label(strokes, structure=np.ones((3, 3)))
    if count < 2 or reach < 2:
        return strokes
    neighbours = ndimage.convolve(strokes.astype(np.uint8), np.ones((3, 3), np.uint8), mode="constant") - 1
    ends = np.argwhere(strokes & (neighbours == 1))
    points = np.argwhere(strokes)
    owner = labels[strokes]
    tree = spatial.cKDTree(points)
    joined = strokes.copy()
    for end in ends:
        own = labels[tuple(end)]
        near = [i for i in tree.query_ball_point(end, reach) if owner[i] != own]
        if not near:
            continue
        target = points[min(near, key=lambda i: np.sum((points[i] - end) ** 2))]
        rows, cols = segment(int(end[0]), int(end[1]), int(target[0]), int(target[1]))
        joined[rows, cols] = True
    return joined


def ink_to_gray(ink, shape, line_width):
    """Draws every stroke again with one even width, at the size of the page, with soft edges."""
    if not ink.any():
        return np.full(shape, 255, np.uint8)
    distance = ndimage.distance_transform_edt(~ink).astype(np.float32)
    factor = max(shape) / max(ink.shape)
    if distance.shape != tuple(shape):
        distance = transform.resize(distance, shape, order=1, anti_aliasing=False,
                                    preserve_range=True).astype(np.float32)
    distance *= factor
    # Inside a filled spot the distance is 0, along a stroke it grows from its middle line.
    level = np.clip(line_width / 2.0 + 0.5 - distance, 0.0, 1.0)
    return np.round(255.0 * (1.0 - level)).astype(np.uint8)


def draw(rgb, alpha, settings):
    """The page as 8-bit gray pixels, the dots per inch to store with it (None to keep the photo's), and notes."""
    detail = _choice(settings, "detail", tuple(DETAIL), "medium")
    lines = _choice(settings, "lines", tuple(LINES), "medium")
    page = _choice(settings, "page", ("none",) + tuple(PAGES), "none")
    height, width = rgb.shape[:2]
    if alpha is not None and not (alpha > 0.02).any():
        raise ValueError("nothing to draw: the picture is fully transparent")
    ink = find_lines(rgb, alpha, detail)
    if not ink.any():
        raise ValueError("no outlines found: the picture has no clear edges, as in one flat colour or a "
                         "very faint photo. Try detail high, or a photo with clear shapes")
    if page == "none":
        size = (height, width)
    else:
        short, long = (v / 25.4 * PAGE_DPI for v in PAGES[page])
        across, down = (long, short) if width > height else (short, long)
        margin = MARGIN / 25.4 * PAGE_DPI
        fit = min((across - 2 * margin) / width, (down - 2 * margin) / height)
        size = (max(1, round(height * fit)), max(1, round(width * fit)))
    line_width = max(THINNEST, LINES[lines] * max(size))
    picture = ink_to_gray(ink, size, line_width)
    notes = []
    share = float((picture < 128).mean())
    if share > 0.3:
        notes.append(f"{share:.0%} of the picture is ink, which leaves little to colour. Try detail low or lines thin")
    elif share < 0.004:
        notes.append("very few lines were found. Try detail high for more")
    if max(height, width) < 300:
        notes.append(f"the photo is only {width} x {height} pixels, so the outlines are rough. A larger photo gives smoother lines")
    if page == "none":
        return picture, None, notes, {"line_width": round(line_width, 2), "ink": round(share, 4)}
    sheet = np.full((round(down), round(across)), 255, np.uint8)
    top, left = (sheet.shape[0] - size[0]) // 2, (sheet.shape[1] - size[1]) // 2
    sheet[top:top + size[0], left:left + size[1]] = picture
    return sheet, (PAGE_DPI, PAGE_DPI), notes, {"line_width": round(line_width, 2), "ink": round(share, 4)}
