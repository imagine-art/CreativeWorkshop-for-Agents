"""Build a picture out of many small photos.

Every place in the picture gets the photo that looks most like it, compared in 4 x 4 parts and not only by its average
colour, so that edges in the picture meet edges in the photos. Then the photos are tinted a little towards the picture.
"""
import io
import os
import zipfile

import numpy as np
from PIL import Image, ImageCms

import duplicates as album

PARTS = 4                   # each photo is compared in this many parts across and down
LOOK = 8                    # pixels looked at in each part, across and down
ALIKE = 4                   # average difference out of 255 below which two photos count as the same one
AGAIN = 3.0                 # how much worse a photo gets each time it is used, so that all of them have a chance
SHAPES = {"square": 1.0, "landscape": 1.5, "portrait": 2 / 3}
MOST_PIXELS = 300_000_000   # of the finished picture
SRGB = ImageCms.createProfile("sRGB")
LINEAR = np.where(np.arange(256) <= 10, np.arange(256) / 255 / 12.92,
                  ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def _from_linear(light):
    """Amounts of light as sRGB values from 0 to 255."""
    return 255 * np.where(light <= 0.0031308, light * 12.92, 1.055 * np.maximum(light, 1e-9) ** (1 / 2.4) - 0.055)


def _lab(light):
    """CIELAB from linear sRGB: distances there are about as large as they look."""
    xyz = light @ np.array([[0.4124, 0.2126, 0.0193], [0.3576, 0.7152, 0.1192], [0.1805, 0.0722, 0.9505]])
    xyz = xyz / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def _by_part(values):
    down, across = values.shape[0] // LOOK, values.shape[1] // LOOK
    return values.reshape(down, LOOK, across, LOOK, -1).mean((1, 3))


def _parts(pixels):
    """The average light in each part. Averaged as light, as the eye does from far away. Shape (down, across, 3)."""
    return _by_part(LINEAR[pixels])


def _screen_colours(image):
    """The picture as RGB in sRGB."""
    icc = image.info.get("icc_profile")
    if image.mode in ("P", "PA", "RGBA", "RGBX"):
        image = image.convert("RGB")
    if icc and image.mode in ("RGB", "CMYK", "L"):
        try:
            return ImageCms.profileToProfile(image, io.BytesIO(icc), SRGB, outputMode="RGB")
        except ImageCms.PyCMSError:
            pass                # a damaged profile, or one for another kind of picture
    return image.convert("RGB")


def _fill(image, size, aspect=None):
    """The middle of a picture in this size. It is cut to the aspect (width / height), or to that of the size."""
    width, height = image.size
    aspect = aspect or size[0] / size[1]
    # Rounding can bring these a hair below 0, which Pillow refuses.
    left, top = max(0, (width - height * aspect) / 2), max(0, (height - width / aspect) / 2)
    return image.resize(size, Image.Resampling.LANCZOS, (left, top, width - left, height - top), reducing_gap=3)


def _photo(archive, item, size, prepare):
    """One photo of the ZIP, upright and cut to the size."""
    with archive.open(item) as stream, Image.open(stream, formats=album.PHOTO_FORMATS) as image:
        if not album.is_photo(image):
            raise ValueError("expected a still image up to 50 megapixels")
        icc = image.info.get("icc_profile")
        longest = max(size) * 2
        image.draft("RGB", (longest, longest))       # a JPEG can be read in a smaller size, which is much faster
        image = prepare(image)
        if icc:
            image.info["icc_profile"] = icc
        return _fill(_screen_colours(image), size)


def _collect(archive, shape, prepare):
    """The photos that can be used: (items, their parts as light, how many were left out)."""
    side = PARTS * LOOK
    items, parts, skipped = [], [], 0
    for item, name in album._photos(archive):
        try:
            if item.file_size > 100 * 1024 ** 2:
                raise ValueError("above 100 MiB")
            # Cut to the shape first and then pressed into a square of parts.
            photo = _photo(archive, item, (round(side * max(1, shape)) * 2, round(side * max(1, 1 / shape)) * 2), prepare)
        except album.UNREADABLE:
            skipped += 1
            continue
        items.append(item)
        parts.append(_parts(np.asarray(photo.resize((side, side), Image.Resampling.BOX))))
    if not items:
        raise ValueError("the ZIP holds no photos that can be read")
    return items, np.array(parts), skipped


def _families(parts):
    """A number for each photo. Copies of one photo share it, so that they are kept apart like the photo itself."""
    looks = _from_linear(parts).reshape(len(parts), -1)
    family = np.full(len(parts), -1)
    for n in range(len(parts)):
        if family[n] < 0:
            near = np.abs(looks - looks[n]).mean(1) < ALIKE
            family[near & (family < 0)] = n
    return family


def _choose(wanted, offered, family, places, apart):
    """The photo for each place, as a grid of numbers, -1 where the picture is empty, and how many are too close.

    With a different photo for every place of a square of apart + 1 a side, the distance is always kept.
    """
    spots = np.flatnonzero(places)
    # In a mixed order, as going row by row leaves the worst photos to the bottom.
    grid, close = _fill_places(wanted, offered, family, places, apart, np.random.default_rng(0).permutation(spots))
    down, across = places.shape
    square = min(apart + 1, down) * min(apart + 1, across)      # a narrow mosaic has no room for a whole one
    different = np.unique(family)
    if close and len(different) >= square:
        # A mixed order can surround a place with all the photos. Row by row, only half as many are around it.
        grid, close = _fill_places(wanted, offered, family, places, apart, spots)
    if close and len(different) >= square:
        # Share out the photos, from dark to bright, to the places of a square that repeats: none can meet itself.
        light = np.array([offered[family == n].mean() for n in different])
        share = np.empty(len(offered), int)
        for turn, n in enumerate(different[np.argsort(light, kind="stable")]):
            share[family == n] = turn % square
        grid, close = _fill_places(wanted, offered, family, places, apart, spots, share)
    return grid, close


def _fill_places(wanted, offered, family, places, apart, order, share=None):
    """Give the places their photos in this order. With `share`, every place only gets photos of its own share."""
    down, across = places.shape
    grid, families = np.full(places.shape, -1), np.full(places.shape, -1)
    uses = np.zeros(len(offered))
    offered = _lab(offered).reshape(len(offered), -1)
    lengths = (offered ** 2).sum(1)
    # How far each place around a place is away from it, in steps in any direction.
    steps = np.abs(np.arange(-apart, apart + 1))
    steps = np.maximum(steps[:, None], steps)
    for start in range(0, len(order), 1000):
        spots = order[start:start + 1000]
        goal = _lab(wanted[spots // across, spots % across]).reshape(len(spots), -1)
        unlike = ((goal ** 2).sum(1)[:, None] + lengths - 2 * goal @ offered.T) / offered.shape[1]
        for spot, likeness in zip(spots, unlike):
            y, x = divmod(int(spot), across)
            top, left = max(0, y - apart), max(0, x - apart)
            around = families[top:y + apart + 1, left:x + apart + 1]
            away = steps[top - y + apart:, left - x + apart:][:around.shape[0], :around.shape[1]]
            near = np.full(len(offered), apart + 1)         # steps to the nearest place with the same photo
            taken = around >= 0
            np.minimum.at(near, around[taken], away[taken])
            near = near[family]
            if share is not None:
                near[share != y % (apart + 1) * min(apart + 1, across) + x % (apart + 1)] = -1
            # With too few photos they have to come closer to each other: then the farthest ones are free.
            photo = int(np.where(near == near.max(), likeness + AGAIN * uses, np.inf).argmin())
            grid[y, x], families[y, x] = photo, family[photo]
            uses[photo] += 1
    return grid, _too_close(families, apart)


def _too_close(families, apart):
    """How many places have the same photo again within this distance."""
    down, across = families.shape
    close = np.zeros(families.shape, bool)
    for y in range(min(apart, down - 1) + 1):
        for x in range(-min(apart, across - 1), min(apart, across - 1) + 1):
            if y or x > 0:
                here = np.s_[:down - y, max(0, -x):across - max(0, x)]
                there = np.s_[y:, max(0, x):across + min(0, x)]
                same = (families[here] == families[there]) & (families[here] >= 0)
                close[here] |= same
                close[there] |= same
    return int(close.sum())


def _slopes(length):
    """Weights that spread the values of the parts smoothly over a photo's pixels."""
    at = np.clip((np.arange(length) + 0.5) / length * PARTS - 0.5, 0, PARTS - 1)
    low = np.minimum(at.astype(int), PARTS - 2)
    weights = np.zeros((length, PARTS), np.float32)
    weights[np.arange(length), low] = 1 - (at - low)
    weights[np.arange(length), low + 1] = at - low
    return weights


def _layout(size, across_most, shape, longest):
    """(photos across, photos down, width and height of one) for a picture of this size."""
    width, height = size
    if longest < across_most * PARTS:
        raise ValueError(f"{across_most} photos need a size of at least {across_most * PARTS} pixels")
    if width >= height:
        across = across_most
        wide = max(PARTS, round(longest / across))
        tall = max(PARTS, round(wide / shape))
        down = max(1, round(across * wide * height / width / tall))
    else:
        down = across_most
        tall = max(PARTS, round(longest / down))
        wide = max(PARTS, round(tall * shape))
        across = max(1, round(down * tall * width / height / wide))
    return across, down, wide, tall


def build(source, photos, settings, out_dir, prepare):
    shape = SHAPES[str(settings.get("photo_shape", "square"))]
    tint = float(settings.get("tint", 0.3))
    with Image.open(source) as image:       # opened on its own, as looking through an MPO can change what is read later
        if album._several_frames(image):
            kind = {"TIFF": "pages", "MPO": "pictures"}.get(image.format, "frames")
            raise ValueError(f"this file has {image.n_frames} {kind}, and a mosaic is made from one still picture. "
                             "Use a single frame, page or view, saved as a picture of its own")
    with Image.open(source) as image:
        picture = prepare(image, flatten=False)
        if "icc_profile" in image.info:
            picture.info["icc_profile"] = image.info["icc_profile"]
        cover = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
        picture = _screen_colours(picture)
    across, down, wide, tall = _layout(picture.size, int(settings.get("photos_across", 60)), shape,
                                       int(settings.get("size", 6000)))
    pixels = across * wide * down * tall
    if pixels > MOST_PIXELS:
        most = int(max(across * wide, down * tall) * (MOST_PIXELS / pixels) ** 0.5) // 100 * 100
        raise ValueError(f"the finished picture would have more than 300 megapixels. Choose a size up to {most}")

    side = PARTS * LOOK
    goal, aspect = (across * side, down * side), across * wide / (down * tall)
    if cover is not None:
        picture.putalpha(cover)         # shrunk together, so that colours hidden in transparent parts do not mix in
    picture = np.asarray(_fill(picture, goal, aspect))
    wanted, places = np.empty((down, across, PARTS, PARTS, 3)), np.ones((down, across), bool)
    for y in range(down):
        row = np.s_[y * side:(y + 1) * side]
        light = LINEAR[picture[row][..., :3]]
        if cover is None:
            parts = _by_part(light)
        else:
            seen = picture[row][..., 3:] / np.float32(255)
            parts, share = _by_part(light * seen), _by_part(seen)
            whole = share.reshape(PARTS, across, PARTS).mean((0, 2))
            places[y] = whole >= 0.5
            middle = parts.reshape(PARTS, across, PARTS, 3).mean((0, 2)) / np.maximum(whole, 1e-6)[:, None]
            parts = np.where(share > 0.05, parts / np.maximum(share, 1e-6), np.repeat(middle, PARTS, 0))
        wanted[y] = parts.reshape(PARTS, across, PARTS, 3).swapaxes(0, 1)
    if not places.any():
        raise ValueError("the picture is transparent everywhere, or almost")

    clear = cover is not None and settings.get("format", "jpg") == "png"
    canvas = Image.new("RGBA" if clear else "RGB", (across * wide, down * tall), (255, 255, 255, 0) if clear else "white")
    rise, run = _slopes(tall), _slopes(wide)
    with zipfile.ZipFile(photos) as archive:
        items, parts, skipped = _collect(archive, wide / tall, prepare)
        grid, close = _choose(wanted, parts, _families(parts), places, int(settings.get("apart", 4)))
        used = np.unique(grid[grid >= 0])
        for n in used:
            photo = np.asarray(_photo(archive, items[n], (wide, tall), prepare), np.float32)
            own = _from_linear(parts[n])
            for y, x in np.argwhere(grid == n):
                change = tint * (_from_linear(wanted[y, x]) - own)
                pixels = photo + np.einsum("yp,pqc,xq->yxc", rise, change, run, optimize=True)
                canvas.paste(Image.fromarray(np.rint(pixels.clip(0, 255)).astype(np.uint8)), (int(x) * wide, int(y) * tall))
    kind = "png" if settings.get("format", "jpg") == "png" else "jpg"
    out = os.path.join(out_dir, f"mosaic.{kind}")
    canvas.save(out, **({} if kind == "png" else {"quality": 92, "subsampling": 0}))
    return {"path": out, "format": kind, "props": {
        "width": canvas.width, "height": canvas.height, "format": kind, "places": int(places.sum()),
        "photos": len(items), "photos_used": len(used), "photos_skipped": skipped,
        "photos_too_close": close}}
