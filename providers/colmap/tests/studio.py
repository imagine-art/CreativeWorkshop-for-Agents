"""Takes photos of a made-up thing with a known shape: a box with a ball on top, on a table. No camera needed.

conformance/fixtures/archive/walk-around.zip is pack("walk-around.zip", walk(20, size=(480, 360), zoom=465)).
"""
import io
import zipfile

import numpy as np
from PIL import Image

BOX = np.array([[-0.3, 0, -0.2], [0.3, 0.4, 0.2]])      # its lowest and highest corner, in metres
BALL, ROUND = np.array([0.1, 0.55, 0]), 0.2             # the middle of the ball and its radius
TALL = 0.75
FRONT, RIGHT, BACK, LEFT, TOP, SPHERE, TABLE = range(7)
COLOURS = np.array([[220, 60, 50], [60, 170, 70], [60, 90, 210], [225, 190, 50], [200, 200, 200], [190, 80, 190], [150, 110, 75]], float)


def _noise(places, chance):
    """Blotches in space, so that every spot looks different and keeps its look from every side."""
    total = np.zeros(len(places))
    for size, strength in ((0.11, 0.35), (0.045, 0.35), (0.018, 0.3)):
        table = chance.random_sample((64, 64, 64))
        cell = places / size + 1000
        low = np.floor(cell).astype(int)
        part = cell - low
        for corner in np.ndindex(2, 2, 2):
            share = np.prod(np.where(corner, part, 1 - part), axis=1)
            total += strength * share * table[tuple(((low + corner) % 64).T)]
    return total


def photo(place, aim=(0, 0.35, 0), size=(640, 480), zoom=620.0):
    """What a camera at this place sees, as a picture."""
    place, aim = np.array(place, float), np.array(aim, float)
    ahead = (aim - place) / np.linalg.norm(aim - place)
    right = np.cross(ahead, [0, 1, 0])
    right /= np.linalg.norm(right)
    down = np.cross(ahead, right)
    wide, high = size
    across, along = np.meshgrid(np.arange(wide) + 0.5 - wide / 2, np.arange(high) + 0.5 - high / 2)
    rays = (ahead + across.ravel()[:, None] / zoom * right + along.ravel()[:, None] / zoom * down)
    nearest, what = np.full(len(rays), 50.0), np.full(len(rays), -1)

    def hit(far, good, name):
        better = good & (far > 0) & (far < nearest)
        nearest[better] = far[better]
        what[better] = name

    with np.errstate(divide="ignore", invalid="ignore"):
        far = -place[1] / rays[:, 1]
        hit(far, (np.abs((place + rays * far[:, None])[:, [0, 2]]) < 1.5).all(1), TABLE)
        for name, axis, side in ((FRONT, 2, 1), (BACK, 2, 0), (RIGHT, 0, 1), (LEFT, 0, 0), (TOP, 1, 1)):
            far = (BOX[side, axis] - place[axis]) / rays[:, axis]
            spot = place + rays * far[:, None]
            others = [other for other in range(3) if other != axis]
            hit(far, ((spot >= BOX[0]) & (spot <= BOX[1]))[:, others].all(1), name)
        square, half = (rays ** 2).sum(1), (rays * (place - BALL)).sum(1)
        far = (-half - np.sqrt(half ** 2 - square * (((place - BALL) ** 2).sum() - ROUND ** 2))) / square
        hit(far, np.isfinite(far), SPHERE)
    picture = np.full((len(rays), 3), 215.0)
    seen = what >= 0
    spots = place + rays[seen] * nearest[seen, None]
    picture[seen] = COLOURS[what[seen]] * (0.35 + 0.95 * _noise(spots, np.random.RandomState(4))[:, None])
    return Image.fromarray(picture.clip(0, 255).astype(np.uint8).reshape(high, wide, 3))


def walk(count, start=0.0, end=360.0, **options):
    """Photos from all around, by turns from lower and from higher up. The first one shows the front."""
    pictures = []
    for number in range(count):
        turn, up = np.radians(start + (end - start) * number / count), np.radians((22, 42)[number % 2])
        pictures.append(photo([1.6 * np.sin(turn) * np.cos(up), 0.35 + 1.6 * np.sin(up), 1.6 * np.cos(turn) * np.cos(up)], **options))
    return pictures


def pack(path, pictures, **options):
    """Puts pictures into a ZIP file as 1.jpg, 2.jpg and so on."""
    with zipfile.ZipFile(path, "w") as archive:
        for number, picture in enumerate(pictures, 1):
            data = io.BytesIO()
            picture.save(data, "JPEG", quality=88, **options)
            archive.writestr(zipfile.ZipInfo(f"{number}.jpg"), data.getvalue())
    return path


def distance(points):
    """How far each point is from the nearest spot of the box or the ball."""
    points = np.asarray(points, float)
    outside = np.maximum(np.maximum(BOX[0] - points, points - BOX[1]), 0)
    inside = np.minimum(points - BOX[0], BOX[1] - points).min(1).clip(0)
    box = np.where(inside > 0, inside, np.linalg.norm(outside, axis=1))
    return np.minimum(box, np.abs(np.linalg.norm(points - BALL, axis=1) - ROUND))
