"""Turn amounts of ink into black dots, and put them on the pages of a PDF, one per screen."""
import zlib
from functools import lru_cache

import numpy as np
from PIL import Image
from scipy import ndimage

POINT = 72 / 25.4
PAPER = {"a4": (210, 297), "a3": (297, 420), "letter": (215.9, 279.4), "tabloid": (279.4, 431.8)}
BORDER = 16         # millimetres around the print, for the registration marks and the label
STRIP = 256         # rows of the film worked on at a time


def gained(amount, gain):
    """How large dots become on press. The growth is largest at half tone and none at 0 and 100 percent."""
    return amount + 4 * gain * amount * (1 - amount)


def ungained(amount, gain):
    """The dot that grows into the wanted one."""
    if gain <= 0:
        return amount
    b = 1 + 4 * gain
    return (b - np.sqrt(np.maximum(b * b - 16 * gain * amount, 0))) / (8 * gain)


def angles(count):
    """Evenly spread screen angles, which keep the dots of two inks from forming stripes. None runs along the mesh."""
    return [22.5] if count == 1 else [45 / count + 90 / count * i for i in range(count)]


@lru_cache
def _ranks():
    """For each height of the dot shape, the share of the area that lies above it."""
    side = np.cos(2 * np.pi * (np.arange(1024) + 0.5) / 1024)
    heights = np.sort(((side[:, None] + side[None]) / 2).ravel())
    return (1 - np.searchsorted(heights, np.linspace(-1, 1, 4097)) / heights.size).astype(np.float32)


@lru_cache
def noise(size=64):
    """Thresholds without any pattern: each next point goes to the largest gap (void and cluster method)."""
    distance = np.minimum(np.arange(size), size - np.arange(size))
    bump = np.exp(-(distance[:, None] ** 2 + distance[None] ** 2) / (2 * 1.9 ** 2))
    crowd = np.random.default_rng(1).random((size, size)) * 1e-3
    out = np.empty((size, size), np.float32)
    for rank in range(size * size):
        y, x = divmod(int(crowd.argmin()), size)
        out[y, x] = (rank + 0.5) / size ** 2
        crowd += np.roll(bump, (y, x), (0, 1))
        crowd[y, x] = np.inf
    return out


def _strip(plane, width, height, top, bottom):
    """Some rows of the plane, enlarged to the size of the film."""
    scale = plane.shape[0] / height
    return np.asarray(Image.fromarray(plane, "F").resize(
        (width, bottom - top), Image.Resampling.BILINEAR, box=(0, top * scale, plane.shape[1], bottom * scale)))


def dots(plane, size, period, angle):
    """Yield the film in strips. True is ink. Full and empty areas stay whole."""
    width, height = size
    turn = np.radians(angle)
    x = np.arange(width, dtype=np.float32)
    for top in range(0, height, STRIP):
        bottom = min(top + STRIP, height)
        amount = _strip(plane, width, height, top, bottom)
        partial = (amount > 0.02) & (amount < 0.98)
        if period and partial.any():
            y = np.arange(top, bottom, dtype=np.float32)[:, None]
            step = 2 * np.pi / period
            shape = (np.cos(step * (x * np.cos(turn) + y * np.sin(turn)))
                     + np.cos(step * (y * np.cos(turn) - x * np.sin(turn)))) / 2
            limit = _ranks()[np.rint((shape + 1) * 2048).astype(np.int16)]
            yield np.where(partial, amount > limit, amount >= 0.98)
        else:
            yield amount > 0.5


def cells(planes, wide, high):
    """Give every small square to one ink, or to none, in the wanted shares and without a visible pattern."""
    small = np.stack([np.asarray(Image.fromarray(p, "F").resize((wide, high), Image.Resampling.BOX)) for p in planes])
    total = np.cumsum(small, axis=0)
    total /= total[-1]
    tile = noise()
    limit = np.tile(tile, (high // len(tile) + 1, wide // len(tile) + 1))[:high, :wide]
    return (limit[None] > total[:-1]).sum(axis=0)


def squares(chosen, size):
    """Yield a film of small squares in strips."""
    width, height = size
    columns = np.arange(width) * chosen.shape[1] // width
    for top in range(0, height, STRIP):
        rows = np.arange(top, min(top + STRIP, height)) * chosen.shape[0] // height
        yield chosen[rows][:, columns]


def grow(plane, radius):
    """Move the edges of an amount outwards, or inwards with a negative radius, by a part of a pixel if need be.
    There is no ink outside the picture, so ink that touches its border has an edge there too."""
    if abs(radius) < 0.05:
        return plane
    act = ndimage.grey_dilation if radius > 0 else ndimage.grey_erosion
    left = abs(radius)
    while left > 5:         # several small steps reach as far as a large one, and are much quicker
        plane, left = _step(act, plane, 4), left - 4
    low, part = divmod(left, 1)
    near = _step(act, plane, int(low))
    return near if part < 0.05 else (1 - part) * near + part * _step(act, plane, int(low) + 1)


def _step(act, plane, r):
    if r == 0:
        return plane
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return act(plane, footprint=x * x + y * y <= (r + 0.3) ** 2, mode="constant", cval=0)


def pack(strips):
    """The film as compressed bits, and the share of it that is black."""
    squeeze, data, black, total = zlib.compressobj(6), [], 0, 0
    for strip in strips:
        black, total = black + int(np.count_nonzero(strip)), total + strip.size
        data.append(squeeze.compress(np.packbits(strip, axis=1).tobytes()))
    return b"".join([*data, squeeze.flush()]), black / total


def page_size(paper, width, height):
    """The page in millimetres, turned if the print only fits that way. None if it does not fit."""
    if paper == "fit":
        return width + 2 * BORDER, height + 2 * BORDER
    for page in (PAPER[paper], PAPER[paper][::-1]):
        if width + 2 * BORDER <= page[0] + 0.01 and height + 2 * BORDER <= page[1] + 0.01:
            return page
    return None


def _text(x, y, size, text):
    text = text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")
    return f"BT /F {size} Tf {x:.3f} {y:.3f} Td ({text}) Tj ET"


def _mark(x, y):
    """A cross in a ring. The same marks on every film lie on top of each other when the screens are lined up."""
    r, k = 3, 3 * 0.5523
    ring = (f"{x + r:.3f} {y:.3f} m {x + r:.3f} {y + k:.3f} {x + k:.3f} {y + r:.3f} {x:.3f} {y + r:.3f} c "
            f"{x - k:.3f} {y + r:.3f} {x - r:.3f} {y + k:.3f} {x - r:.3f} {y:.3f} c "
            f"{x - r:.3f} {y - k:.3f} {x - k:.3f} {y - r:.3f} {x:.3f} {y - r:.3f} c "
            f"{x + k:.3f} {y - r:.3f} {x + r:.3f} {y - k:.3f} {x + r:.3f} {y:.3f} c S")
    return f"{ring} {x - 5:.3f} {y:.3f} m {x + 5:.3f} {y:.3f} l {x:.3f} {y - 5:.3f} m {x:.3f} {y + 5:.3f} l S"


def write(films, size, print_mm, page, mirror, path):
    """Save the PDF. Each film is its label and its compressed bits."""
    (width, height), (wide, high) = print_mm, page
    left, low = (wide - width) / 2, (high - height) / 2
    middle_x, middle_y = wide / 2, high / 2
    marks = " ".join(_mark(x, y) for x, y in ((middle_x, low - 8), (middle_x, low + height + 8),
                                              (left - 8, middle_y), (left + width + 8, middle_y)))
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"", b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>"]
    kids = []
    for label, bits in films:
        objects.append(f"<< /Type /XObject /Subtype /Image /Width {size[0]} /Height {size[1]} /ImageMask true "
                       f"/BitsPerComponent 1 /Decode [1 0] /Filter /FlateDecode /Length {len(bits)} >>\nstream\n".encode()
                       + bits + b"\nendstream")
        flip = f"-1 0 0 1 {wide:.3f} 0 cm" if mirror else ""
        # The label shares the narrow border with the middle mark, so its letters shrink on a small print.
        letters = min(3.2, (width / 2 + left - 9) / (0.6 * max(map(len, label))))
        content = (f"{POINT:.6f} 0 0 {POINT:.6f} 0 0 cm {flip} 0 g 0 G 0.1 w\n"
                   f"q {width:.4f} 0 0 {height:.4f} {left:.4f} {low:.4f} cm /I Do Q\n{marks}\n"
                   + "\n".join(_text(3, low - 5 - 1.4 * letters * i, round(letters, 2), line)
                               for i, line in enumerate(label))).encode("ascii")
        objects.append(f"<< /Length {len(content)} >>\nstream\n".encode() + content + b"\nendstream")
        objects.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {wide * POINT:.3f} {high * POINT:.3f}] "
                       f"/Contents {len(objects)} 0 R /Resources << /Font << /F 3 0 R >> "
                       f"/XObject << /I {len(objects) - 1} 0 R >> >> >>".encode())
        kids.append(f"{len(objects)} 0 R")
    objects[1] = f"<< /Type /Pages /Count {len(kids)} /Kids [{' '.join(kids)}] >>".encode()
    data, starts = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"), []
    for number, body in enumerate(objects, 1):
        starts.append(len(data))
        data += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    table = "".join(f"{start:010d} 00000 n \n" for start in starts)
    end = (f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n{table}trailer\n"
           f"<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{len(data)}\n%%EOF\n")
    with open(path, "wb") as f:
        f.write(data + end.encode())
