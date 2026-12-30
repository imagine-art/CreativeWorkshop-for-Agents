"""Unfold a 3D model into flat pieces with glue tabs, and place the pieces on pages.

Flat positions are complex numbers in millimetres, so turning and moving a piece is one multiplication and one sum.
"""
import math

import numpy as np

FLAT = math.cos(math.radians(1))        # faces that bend less than this need no fold
SLACK = 1e-3                            # millimetres that two shapes may share and still count as apart
GAP = 3.0                               # free space between two pieces
CELL = 1.5                              # raster used to find a free place on a page
MAX_FACES, MAX_PAGES = 4000, 200


def _inside(z, polygon):
    """Distance of each point to each edge line of a counterclockwise polygon, positive on the inner side."""
    along = np.roll(polygon, -1) - polygon
    along = along / np.maximum(np.abs(along), 1e-12)
    return ((z[..., None] - polygon) * np.conj(along)).imag


def _apart(first, second):
    """For triangles (n, 3) and (m, 3), an (n, m) table: True where an edge of the first separates the two."""
    along = np.roll(first, -1, axis=1) - first
    along = along / np.maximum(np.abs(along), 1e-12)
    offset = second[None, :, None, :] - first[:, None, :, None]
    return ((offset * np.conj(along)[:, None, :, None]).imag.max(axis=3) <= SLACK).any(axis=2)


def overlap(first, second):
    """True when any triangle of one group covers part of a triangle of the other."""
    first, second = np.atleast_2d(first), np.atleast_2d(second)
    # Most triangles are far away from the other group, so drop those before the exact test.
    for _ in range(2):
        low = complex(first.real.min(), first.imag.min())
        high = complex(first.real.max(), first.imag.max())
        near = ((second.real.max(1) > low.real + SLACK) & (second.real.min(1) < high.real - SLACK)
                & (second.imag.max(1) > low.imag + SLACK) & (second.imag.min(1) < high.imag - SLACK))
        if not near.any():
            return False
        first, second = second[near], first
    return not (_apart(first, second) | _apart(second, first).T).all()


def _turns(step):
    return np.exp(1j * np.radians(np.arange(0, 180, step)))


def _fits(points, width, height, turns=_turns(5)):
    turned = points.ravel()[None, :] * turns[:, None]
    wide, high = np.ptp(turned.real, axis=1), np.ptp(turned.imag, axis=1)
    return bool(((wide <= width) & (high <= height)).any())


def _flat(corners):
    """Lay each 3D triangle (n, 3, 3) flat, with its first edge on the x axis. The outer side faces up."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    base = np.linalg.norm(b - a, axis=1)
    x = np.einsum("ij,ij->i", b - a, c - a) / base
    y = np.linalg.norm(np.cross(b - a, c - a), axis=1) / base
    return np.stack([np.zeros(len(a), complex), base + 0j, x + 1j * y], axis=1)


class Model:
    """Triangles with shared corners. `skin` holds one texture position per triangle corner, or None."""

    def __init__(self, points, faces, colors, skin=None):
        self.points, self.faces, self.colors, self.skin = points, faces, colors, skin

    def corners(self):
        return self.points[self.faces]

    def split_large(self, fits):
        """Halve the longest edge of every triangle that is too large for a page, on both sides of that edge."""
        while True:
            flat = _flat(self.corners())
            large = [face for face in range(len(flat)) if not fits(flat[face])]
            if not large:
                return
            if len(self.faces) > MAX_FACES:
                raise ValueError("the model is too large for this paper. Make it smaller or use larger paper")
            sizes = np.abs(np.roll(flat, -1, axis=1) - flat)
            cuts = set()
            for face in large:
                i = int(sizes[face].argmax())
                cuts.add(tuple(sorted((int(self.faces[face, i]), int(self.faces[face, (i + 1) % 3])))))
            self._halve(cuts)

    def _halve(self, cuts):
        middle, points = {}, list(self.points)
        for a, b in sorted(cuts):
            middle[a, b] = len(points)
            points.append((self.points[a] + self.points[b]) / 2)
        faces, colors, skin = [], [], []
        for index, face in enumerate(self.faces.tolist()):
            uv = None if self.skin is None else self.skin[index]
            # Walk around the triangle and take in the new middle points.
            loop, spots = [], []
            for i in range(3):
                a, b = face[i], face[(i + 1) % 3]
                loop.append(a)
                spots.append(None if uv is None else uv[i])
                key = (min(a, b), max(a, b))
                if key in middle:
                    loop.append(middle[key])
                    spots.append(None if uv is None else (uv[i] + uv[(i + 1) % 3]) / 2)
            for tri in _fan(loop, face):
                faces.append([loop[i] for i in tri])
                colors.append(self.colors[index])
                if uv is not None:
                    skin.append([spots[i] for i in tri])
        self.points, self.faces, self.colors = np.array(points), np.array(faces), np.array(colors)
        self.skin = np.array(skin) if self.skin is not None else None


def _fan(loop, corners):
    """Triangulate a triangle that has extra points on its edges, never with three points on one line."""
    count = len(loop)
    if count == 3:
        return [(0, 1, 2)]
    extra = [i for i, point in enumerate(loop) if point not in corners]
    if count == 4:
        m = extra[0]
        return [(m, (m + 1) % 4, (m + 2) % 4), (m, (m + 2) % 4, (m + 3) % 4)]
    tips = [i for i in range(count) if (i - 1) % count in extra and (i + 1) % count in extra]
    if count == 6:
        return [((i - 1) % 6, i, (i + 1) % 6) for i in tips] + [tuple(extra)]
    tip = tips[0]
    before, after = (tip - 1) % 5, (tip + 1) % 5
    return [(before, tip, after), (before, after, (tip + 2) % 5), (before, (tip + 2) % 5, (tip + 3) % 5)]


def _pairs(model):
    """Edges shared by two triangles, and edges with nothing on the other side."""
    where = {}
    for face, corners in enumerate(model.faces.tolist()):
        for i in range(3):
            where.setdefault((corners[i], corners[(i + 1) % 3]), []).append((face, i))
    shared, loose = [], []
    for (a, b), sides in where.items():
        others = where.get((b, a), [])
        if a < b:       # more than two triangles can meet at one edge: pair them off in order
            shared += [(*one, *two) for one, two in zip(sides, others)]
        loose += sides[len(others):]
    return shared, loose


class Pattern:
    """The model as flat pieces: positions, folds, cuts, tabs and numbers."""

    def __init__(self, model, tab, width, height, numbers=True):
        self.model, self.tab = model, tab
        self.width, self.height = width, height
        self.reserve = 2 * max(tab, 3.5 if numbers else 0) + 1
        if min(width, height) - self.reserve < 20:
            raise ValueError("the paper has too little room left. Use larger paper, or a smaller margin or tab")
        model.split_large(self._fits)
        self.flat = _flat(model.corners())
        self.shared, self.loose = _pairs(model)
        corners = model.corners()
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        self.normals = normals / np.linalg.norm(normals, axis=1)[:, None]
        self._unfold()
        self._folds_and_cuts()
        self._add_tabs(numbers)

    def _fits(self, points):
        return _fits(points, self.width - self.reserve, self.height - self.reserve)

    def edge(self, face, i):
        return self.flat[face, i], self.flat[face, (i + 1) % 3]

    def _unfold(self):
        """Join pieces along shared edges, flat edges first and then the longest, while nothing overlaps."""
        bend = [float(self.normals[f] @ self.normals[g]) for f, _, g, _ in self.shared]
        length = [float(abs(np.subtract(*self.edge(f, i)))) for f, i, _, _ in self.shared]
        order = sorted(range(len(self.shared)), key=lambda e: (bend[e] < FLAT, -round(length[e], 6), e))
        self.bend = bend
        self.piece = np.arange(len(self.flat))
        members = {face: [face] for face in range(len(self.flat))}
        for e in order:
            f, i, g, j = self.shared[e]
            a, b = int(self.piece[f]), int(self.piece[g])
            if a == b:
                continue
            if len(members[a]) < len(members[b]):       # move the smaller piece
                f, i, g, j, a, b = g, j, f, i, b, a
            start, end = self.edge(f, i)
            other_start, other_end = self.edge(g, j)
            turn = (start - end) / (other_end - other_start)
            turn /= abs(turn)
            moved = (self.flat[members[b]] - other_start) * turn + end
            fixed = self.flat[members[a]]
            if overlap(fixed, moved) or not self._fits(np.concatenate([fixed, moved])):
                continue
            self.flat[members[b]] = moved
            self.piece[members[b]] = a
            members[a] += members.pop(b)
        # Largest piece first, so that the numbers start where the work starts.
        self.members = sorted(members.values(), key=lambda faces: (-self._area(faces), faces[0]))
        for index, faces in enumerate(self.members):
            self.piece[faces] = index

    def _area(self, faces):
        a, b, c = self.flat[faces].T
        return round(float(((c - a) * np.conj(b - a)).imag.sum() / 2), 6)

    def _folds_and_cuts(self):
        self.folds, self.cuts = [], []
        corners = self.model.corners()
        for e, (f, i, g, j) in enumerate(self.shared):
            start, end = self.edge(f, i)
            other_start, other_end = self.edge(g, j)
            if self.piece[f] == self.piece[g] and max(abs(start - other_end), abs(end - other_start)) < 0.01:
                if self.bend[e] < FLAT:
                    away = corners[g, (j + 2) % 3] - corners[f, i]
                    self.folds.append((f, i, "valley" if self.normals[f] @ away > 0 else "mountain"))
            else:
                self.cuts.append((f, i, g, j))
        self.cuts.sort(key=lambda cut: (min(self.piece[cut[0]], self.piece[cut[2]]),
                                        max(self.piece[cut[0]], self.piece[cut[2]]), cut))

    def _angle(self, face, i):
        corner, after, before = (self.flat[face, (i + k) % 3] for k in range(3))
        return abs(np.angle((before - corner) / (after - corner)))

    def _tab(self, face, i, other, j, depth):
        """A tab outside edge i of a face. Glued on, it stays inside the other face."""
        start, end = self.edge(face, i)
        length = abs(end - start)
        along = (end - start) / length
        steep = math.radians(60)
        left, right = (1 / math.tan(min(steep, a)) if a > 1e-3 else 1e3
                       for a in (self._angle(other, (j + 1) % 3), self._angle(other, j)))
        depth = min(depth, 0.8 * length / (left + right))
        if depth < 1:
            return None
        out = -1j * along * depth
        return np.array([start, start + along * left * depth + out, end - along * right * depth + out, end])

    def _add_tabs(self, numbers):
        self.tabs, self.labels, self.untabbed = [], [], 0
        taken = [list(self.flat[faces]) for faces in self.members]      # triangles in use around each piece

        def free(piece, quad):
            shape = quad[[[0, 1, 2], [0, 2, 3]]]
            if overlap(np.array(taken[piece]), shape):
                return False
            points = np.concatenate([np.ravel(taken[piece]), quad])
            return _fits(points, self.width, self.height)

        def place(piece, quad):
            taken[piece] += list(quad[[[0, 1, 2], [0, 2, 3]]])

        for number, (f, i, g, j) in enumerate(self.cuts, 1):
            side = None
            for depth in (self.tab, self.tab * 0.6, self.tab * 0.35) if self.tab else ():
                for one in ((f, i, g, j), (g, j, f, i)):
                    quad = self._tab(*one, depth)
                    if quad is not None and free(self.piece[one[0]], quad):
                        side = one
                        break
                if side:
                    break
            if side:
                place(self.piece[side[0]], quad)
                self.tabs.append((side[0], side[1], quad))
            elif self.tab:
                self.untabbed += 1
            if not numbers:
                continue
            for face, k in ((f, i), (g, j)):
                start, end = self.edge(face, k)
                along, digits = (end - start) / abs(end - start), len(str(number))
                size = min(3.0, 0.8 * abs(end - start) / (0.6 * digits))
                middle, out = (start + end) / 2, -1j * along
                on_tab = side is not None and (face, k) == side[:2]
                if on_tab:
                    deep = abs(((quad[1] - start) * np.conj(along)).imag)
                    size = min(size, deep * 0.75, 0.8 * abs(quad[2] - quad[1]) / (0.6 * digits))
                    size = max(size, 1.2)
                    self.labels.append((face, middle + out * deep / 2, along, size, str(number), False))
                    continue
                size = max(size, 1.2)
                half, base = along * 0.3 * digits * size, middle + out * 0.4
                box = np.array([base - half, base - half + out * size, base + half + out * size, base + half])
                outside = free(self.piece[face], box)
                if outside:
                    place(self.piece[face], box)
                spot = middle + out * (0.4 + size / 2) * (1 if outside else -1)
                self.labels.append((face, spot, along, size, str(number), not outside))
        self.outlines = [np.array(shapes) for shapes in taken]

    def arrange(self):
        """Give every piece a page, a turn and a move. Returns the number of pages."""
        reach = GAP / 2 + CELL * math.sqrt(0.5)
        pad = math.ceil(reach / CELL)
        rows, columns = (int(size / CELL) + 1 + 2 * pad for size in (self.height, self.width))
        # Only places where the whole mask lies on the page are read, so nothing wraps around.
        size = (_quick_size(rows + 2), _quick_size(columns + 2))
        pages, spectra, self.places = [], [], []
        for shapes in self.outlines:
            tries = []
            for angle in range(0, 360, 5):
                turned = shapes * np.exp(1j * math.radians(angle))
                wide, high = float(np.ptp(turned.real)), float(np.ptp(turned.imag))
                if wide <= self.width and high <= self.height:
                    tries.append((round(wide * high, 3), angle, wide, high, turned))
            tries.sort(key=lambda item: item[:2])
            # A few well spread turns are enough, starting with the tightest box.
            chosen = []
            for item in tries:
                if all(abs((item[1] - seen[1] + 180) % 360 - 180) >= 30 for seen in chosen):
                    chosen.append(item)
            masks = []
            for _, angle, wide, high, turned in chosen[:8]:
                corner = complex(turned.real.min(), turned.imag.min())
                mask = _raster(turned - corner, wide, high, reach, pad)
                masks.append((angle, wide, high, corner, mask, np.conj(np.fft.rfft2(mask, size))))
            spot = None
            for page in range(len(pages) + 1):
                if page == len(pages):
                    if page >= MAX_PAGES:
                        raise ValueError(f"the pattern needs more than {MAX_PAGES} pages. "
                                         "Make the model smaller or use larger paper")
                    pages.append(np.zeros((rows, columns)))
                    spectra.append(np.fft.rfft2(pages[page], size))
                room = rows * columns - pages[page].sum()
                for angle, wide, high, corner, mask, spectrum in masks:
                    if mask.sum() > room:
                        continue
                    down = int((self.height - high) / CELL) + 1
                    across = int((self.width - wide) / CELL) + 1
                    hits = np.fft.irfft2(spectra[page] * spectrum, size)[:down, :across]
                    free = np.argwhere(hits < 0.5)
                    if len(free):
                        y, x = (int(v) for v in free[0])
                        score = (y * CELL + high, x)
                        if spot is None or score < spot[0]:
                            spot = (score, angle, corner, x, y, mask)
                if spot:
                    break
            _, angle, corner, x, y, mask = spot
            part = pages[page][y:y + mask.shape[0], x:x + mask.shape[1]]
            part += mask[:part.shape[0], :part.shape[1]]
            spectra[page] = np.fft.rfft2(pages[page], size)
            self.places.append((page, np.exp(1j * math.radians(angle)), complex(x * CELL, y * CELL) - corner))
        return len(pages)


def _quick_size(least):
    """The next even number without large prime factors, which a Fourier transform handles fast."""
    while True:
        rest = least
        for factor in (2, 3, 5):
            while rest % factor == 0:
                rest //= factor
        if rest == 1 and least % 2 == 0:
            return least
        least += 1


def _raster(shapes, wide, high, reach, pad):
    """Mark every cell whose centre is within reach of a triangle."""
    rows, columns = math.ceil(high / CELL) + 1 + 2 * pad, math.ceil(wide / CELL) + 1 + 2 * pad
    mask = np.zeros((rows, columns))
    for polygon in shapes:
        low = np.array([polygon.imag.min(), polygon.real.min()]) - reach
        top = np.array([polygon.imag.max(), polygon.real.max()]) + reach
        r0, c0 = np.maximum(np.floor(low / CELL).astype(int) + pad, 0)
        r1, c1 = np.ceil(top / CELL).astype(int) + pad + 1
        y, x = np.mgrid[r0:min(r1, rows), c0:min(c1, columns)]
        z = ((x - pad) + 1j * (y - pad)) * CELL
        mask[r0:r1, c0:c1] = np.maximum(mask[r0:r1, c0:c1], _inside(z, polygon).min(axis=-1) >= -reach)
    return mask
