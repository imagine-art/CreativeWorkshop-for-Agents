"""Split a picture into every separate object and area with SAM 2.1, without asking what to look for."""
import colorsys
import io
import json
import math
import os
import zipfile

import numpy as np
from PIL import Image, ImageFilter

MODEL_FILES = "sam2.1-small"
LOOK = 1024                 # the model looks at 1024 pixels; a larger picture would only cost memory
AT_ONCE = 16                # places to try together; more is not quicker and takes far more memory
STAMP = (2020, 1, 1, 0, 0, 0)
WHOLE_PICTURE = 0.95        # a find that covers more than this is the picture itself
EMPTY = 0.05                # a find with less than this to see in it is the empty space, with the soft edge of something
INSIDE = 0.8                # a find is a part of another one when this much of it lies inside
SAME = 0.8                  # two finds that share this much are one thing
# How many places to try along each side, and how sure to be of a find. Many also looks at four overlapping quarters.
DETAIL = {
    "few": {"points_per_crop": 16, "pred_iou_thresh": 0.8, "stability_score_thresh": 0.92},
    "normal": {"points_per_crop": 24, "pred_iou_thresh": 0.8, "stability_score_thresh": 0.92},
    "many": {"points_per_crop": 20, "pred_iou_thresh": 0.7, "stability_score_thresh": 0.88, "crops_n_layers": 1},
}
SAME_BOX = 0.95             # the finder drops finds in practically the same box, and arrange() does the rest
_FINDER = None


class Stop(Exception):
    """A problem the person can solve, with how to solve it."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = f"transformers.{code}", fix


def _load(files):
    global _FINDER
    if _FINDER is None:
        folder = os.path.join(files, MODEL_FILES)
        if not os.path.isfile(os.path.join(folder, "model.safetensors")):
            raise Stop("missing-model", f"the model files were not found in {folder}",
                       "run `bin/cw add transformers` while connected to the internet")
        from transformers import Sam2ImageProcessor, Sam2Model, logging, pipeline
        logging.set_verbosity_error()       # the model's files also serve video, which it warns about
        _FINDER = pipeline(
            "mask-generation", device="cpu",
            model=Sam2Model.from_pretrained(folder, local_files_only=True, use_safetensors=True).eval(),
            image_processor=Sam2ImageProcessor.from_pretrained(folder, local_files_only=True))
    return _FINDER


def find(picture, detail, files):
    """Everything the model finds, as one yes/no grid each. They can overlap: a shirt and the person in it."""
    closer = "crops_n_layers" in DETAIL[detail]         # a quarter needs the pixels the whole does not
    share = min(1, LOOK * (2 if closer else 1) / max(picture.size))
    if share < 1:
        picture = picture.resize([max(1, round(side * share)) for side in picture.size],
                                 Image.Resampling.LANCZOS, reducing_gap=3)
    found = _load(files)(picture, points_per_batch=AT_ONCE, crops_nms_thresh=SAME_BOX,
                         **DETAIL[detail])["masks"]
    return [np.asarray(mask, bool) for mask in found]


def _without_crumbs(grid):
    """Give stray pixels along the edges to whatever surrounds them."""
    if max(grid.shape) < LOOK // 4:         # in a small picture a few pixels can be a thing
        return grid
    used, small = np.unique(grid, return_inverse=True)
    if len(used) > 256:
        return grid
    smooth = Image.fromarray(small.reshape(grid.shape).astype(np.uint8)).filter(ImageFilter.ModeFilter(5))
    return used[np.asarray(smooth)]


def _visible(alpha, found):
    """Where there is something to see, on the grid of the finds. A place counts when any pixel in it shows."""
    if alpha is None or not found:
        return True
    height, width = found[0].shape
    return np.asarray(alpha.point(lambda value: 255 if value else 0).resize((width, height), Image.Resampling.BOX)) > 0


def arrange(found, detail, minimum_share, most, visible=True):
    """Give every pixel to at most one object. Returns a grid of object numbers, 1 is the largest and 0 is the rest.

    The model also finds empty space in a picture with transparency, so only what is visible counts for a size."""
    kept = []
    finds = [(mask, mask & visible) for mask in found if mask.sum() <= WHOLE_PICTURE * mask.size]
    for mask, seen in sorted(finds, key=lambda find: -int(find[1].sum())):
        area = int(seen.sum())
        if area <= EMPTY * mask.sum():
            continue
        shared = [(int((seen & other).sum()), other_area) for _, other, other_area in kept]
        if any(both > SAME * (area + other - both) for both, other in shared):
            continue
        if detail == "few" and any(both > INSIDE * area for both, _ in shared):
            continue
        kept.append((mask, seen, area))
    if not kept:
        return None
    smallest = max(1, minimum_share / 100 * kept[0][0].size)
    # A part is never larger than its whole, so the limits leave out parts first. They are not drawn at all, and so
    # their pixels stay with the smallest whole around them that is kept.
    kept = [mask for mask, _, area in kept if area >= smallest][:most]
    if not kept:
        return None
    grid = np.zeros(kept[0].shape, np.int32)
    for number, mask in enumerate(kept, 1):         # largest first, so that a part lies on top of its whole
        grid[mask] = number
    grid = _without_crumbs(grid)
    # Parts can cover nearly all of what they lie on. Too little of it is left to return, so that goes to what is below.
    kept = dict(enumerate(kept, 1))
    for number in sorted(kept, reverse=True):
        left = np.flatnonzero(grid == number)
        if np.count_nonzero((grid == number) & visible) >= smallest:
            continue
        del kept[number]
        grid.flat[left] = 0
        for below in range(number - 1, 0, -1):      # the larger ones, which are all still there
            covered = kept[below].flat[left]
            grid.flat[left[covered]] = below
            left = left[~covered]
    areas = np.bincount((grid * visible).ravel())
    # What is left of a whole can be less than one of its parts, so the order is decided again.
    order = [number for number in np.argsort(-areas, kind="stable") if number and areas[number]]
    numbers = np.zeros(grid.max() + 1, np.uint8)
    for new, old in enumerate(order, 1):
        numbers[old] = new
    return numbers[grid] if order else None


def _soft(grid, number, size):
    """How much of each pixel belongs to one object, at the size of the original picture, and the corner it starts at.

    Only the part of the picture with the object in it, so that a large photo with many objects stays quick."""
    found = grid == number
    rows, columns = np.flatnonzero(found.any(1)), np.flatnonzero(found.any(0))
    if not len(rows):
        return np.zeros((1, 1), np.uint8), (0, 0)
    height, width = grid.shape
    across, down = size[0] / width, size[1] / height
    # Three pixels around it, because the edge fades out over two.
    left, right = (int(max(0, columns[0] - 3) * across), math.ceil(min(width, columns[-1] + 4) * across))
    top, bottom = (int(max(0, rows[0] - 3) * down), math.ceil(min(height, rows[-1] + 4) * down))
    right, bottom = min(right, size[0]), min(bottom, size[1])
    mask = Image.fromarray(np.where(found, 255, 0).astype(np.uint8))
    if mask.size == size:
        mask = mask.crop((left, top, right, bottom))
    else:
        mask = mask.resize((right - left, bottom - top), Image.Resampling.BICUBIC,
                           box=(left / across, top / down, min(width, right / across), min(height, bottom / down)))
    return np.asarray(mask), (left, top)


def _tint(number):
    """Colours far apart for neighbours in the list."""
    red, green, blue = colorsys.hsv_to_rgb(number * 0.618034 % 1, 0.55 + 0.35 * (number % 2), 1)
    return round(red * 255), round(green * 255), round(blue * 255)


def _png(picture, **keep):
    data = io.BytesIO()
    picture.save(data, format="PNG", **keep)
    return data.getvalue()


def _cut(colours, strength, corner, alpha, whole_canvas, keep):
    """The object on a transparent background, and where it is. Nothing when it is fully see-through."""
    area = (*corner, corner[0] + strength.shape[1], corner[1] + strength.shape[0])
    if alpha is not None:       # what was already transparent stays transparent
        strength = np.rint(strength.astype(np.float32) * np.asarray(alpha.crop(area)) / 255).astype(np.uint8)
    mask = Image.fromarray(strength)
    inner = mask.getbbox()
    if not inner:
        return None, None
    piece = colours.crop(area)
    piece.putalpha(mask)
    box = tuple(side + corner[at % 2] for at, side in enumerate(inner))
    if whole_canvas:
        canvas = Image.new("RGBA", colours.size)
        canvas.paste(piece, area)
        return _png(canvas, **keep), box
    return _png(piece.crop(inner), **keep), box


def split(picture, profile, settings, output_dir, files):
    alpha = None
    flat = colours = picture.convert("RGB")
    if picture.has_transparency_data:
        picture = picture.convert("RGBA")
        alpha = picture.getchannel("A")
        if not alpha.getbbox():
            raise Stop("nothing-found", "everything in this picture is see-through", "use a picture with visible parts")
        flat = Image.new("RGB", picture.size, "white")
        flat.paste(picture, mask=alpha)
    found = find(flat, settings["detail"], files)
    grid = arrange(found, settings["detail"], settings["minimum_size"], settings["most"], _visible(alpha, found))
    if grid is None:
        raise Stop("nothing-found", "no separate objects were found in this picture",
                   "choose the detail many or a smaller minimum_size")
    size, keep = picture.size, {"icc_profile": profile} if profile else {}
    whole_canvas = settings["size"] == "canvas"
    numbers = np.zeros((size[1], size[0]), np.uint8)
    left_over = _soft(grid, 0, size)
    strongest = np.zeros_like(numbers)
    (left, top), (height, width) = left_over[1], left_over[0].shape
    strongest[top:top + height, left:left + width] = left_over[0]
    overview = np.array(flat)
    listed = []
    path = os.path.join(output_dir, "objects.zip")
    with zipfile.ZipFile(path, "w") as archive:         # PNG is already packed, so it is stored as it is
        def add(name, data):
            archive.writestr(zipfile.ZipInfo(name, date_time=STAMP), data)

        for old in range(1, int(grid.max()) + 1):
            strength, corner = _soft(grid, old, size)
            if alpha is not None:       # empty space belongs to no object, also in the map and the list
                left, top = corner
                seen = np.asarray(alpha.crop((left, top, left + strength.shape[1], top + strength.shape[0]))) > 0
                strength = np.where(seen, strength, 0).astype(np.uint8)
            data, box = _cut(colours, strength, corner, alpha, whole_canvas, keep)
            if data is None:
                continue
            number = len(listed) + 1
            here = (slice(corner[1], corner[1] + strength.shape[0]), slice(corner[0], corner[0] + strength.shape[1]))
            mine = strength > strongest[here]
            numbers[here][mine], strongest[here][mine] = number, strength[mine]
            tint = strength[..., None].astype(np.float32) / 255 * 0.55
            overview[here] = np.rint(overview[here] + (np.array(_tint(number), np.float32) - overview[here]) * tint)
            name = f"objects/{number:03d}.png"
            add(name, data)
            listed.append({"number": number, "file": name, "x": box[0], "y": box[1],
                           "width": box[2] - box[0], "height": box[3] - box[1],
                           "share": round(float(strength.sum(dtype=np.float64)) / 255 / (size[0] * size[1]) * 100, 2)})
        if not listed:
            raise Stop("nothing-found", "everything in this picture is see-through", "use a picture with visible parts")
        rest, _ = _cut(colours, *left_over, alpha, True, keep)
        if rest:
            add("rest.png", rest)
        add("map.png", _png(Image.fromarray(numbers)))
        add("overview.png", _png(Image.fromarray(overview), **keep))
        add("objects.json", json.dumps({"width": size[0], "height": size[1], "rest": "rest.png" if rest else None,
                                        "objects": listed}, indent=2) + "\n")
    return {"outputs": {"archive": {"path": path, "format": "zip", "props": {
        "objects": len(listed), "width": size[0], "height": size[1]}}}}
