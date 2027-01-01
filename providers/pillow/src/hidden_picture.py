"""Hidden picture: a repeating pattern whose repeats are closer together where the hidden picture is nearer.

Each eye looks at another repeat, and the brain takes the distance between two equal points for depth. Every pair of
points that has to be equal is linked first and then coloured (after Thimbleby, Inglis and Witten, 1994).
"""
import os
import random

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat

PALETTES = {"bright": ("#e63946", "#f4a261", "#ffd166", "#2a9d8f", "#4361ee", "#9d4edd", "#ffffff", "#1d3557"),
            "forest": ("#1b4332", "#2d6a4f", "#52b788", "#b7e4c7", "#6b4226", "#a68a64", "#ffe8a1", "#081c15"),
            "ocean": ("#03045e", "#0077b6", "#00b4d8", "#90e0ef", "#caf0f8", "#2ec4b6", "#ffffff", "#ff9f1c"),
            "gray": ("#111111", "#333333", "#555555", "#777777", "#999999", "#bbbbbb", "#dddddd", "#ffffff")}


def heights(image, read_as, size):
    """An 8-bit picture of how near each point is: 255 is nearest."""
    if read_as == "depth":
        if "A" in image.getbands() or "transparency" in image.info:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "black"), image)      # nothing there is far away
        near = ImageOps.autocontrast(image.convert("L").resize(size, Image.Resampling.LANCZOS))
    else:
        rgba = image.convert("RGBA").resize(size, Image.Resampling.LANCZOS)
        alpha = rgba.getchannel("A")
        shape = alpha if alpha.getextrema()[0] < 128 else ImageOps.invert(rgba.convert("L"))
        shape = shape.point(lambda value: 255 if value >= 128 else 0)
        # Rounded towards the middle, but with a clear step at the outline.
        soft = shape.filter(ImageFilter.GaussianBlur(size[0] / 60)).point(lambda value: 90 + value * 165 // 255)
        near = ImageChops.multiply(soft, shape)
    if near.getextrema()[0] == near.getextrema()[1]:
        raise ValueError("there is nothing to hide: every point of this picture is equally near. "
                         "Use a dark shape on a light background, or a depth map with read_as depth")
    return near


def confetti(wide, high, colors, seed):
    """A tile of overlapping dots that joins on both axes."""
    rng = random.Random(seed)
    tile = Image.new("RGB", (wide, high), colors[-1])
    draw = ImageDraw.Draw(tile)
    for part, largest in ((0.6, 0.11), (1.2, 0.05), (1.6, 0.022)):
        radius = max(1.0, wide * largest)
        for _ in range(int(part * wide * high / (radius * radius * 2))):
            x, y, r, color = rng.uniform(0, wide), rng.uniform(0, high), radius * rng.uniform(0.5, 1), rng.choice(colors)
            for dx in (-wide, 0, wide):
                for dy in (-high, 0, high):
                    if -r <= x + dx <= wide + r and -r <= y + dy <= high + r:
                        draw.ellipse((x + dx - r, y + dy - r, x + dx + r, y + dy + r), fill=color)
    return tile


def repeats(gap, strength, crossed):
    """The distance between two equal points for each of the 256 heights."""
    return [round(gap * (1 - strength * ((255 - value) if crossed else value) / 255)) for value in range(256)]


def weave(near, tile, distance):
    """Colour every row so that points one distance apart are equal."""
    wide, high = near.size
    gap, tall = tile.size
    out = Image.new("RGB", near.size)
    levels, source = near.tobytes(), tile.tobytes()
    rows = []
    for y in range(high):
        row = levels[y * wide:(y + 1) * wide]
        same = list(range(wide))                         # each point is linked to an equal one further right, or to itself
        for x in range(wide):
            apart = distance[row[x]]
            left = x - apart // 2
            right = left + apart
            if left < 0 or right >= wide:
                continue
            link = same[left]
            while link != left and link != right:         # already linked: join the two chains in order
                if link < right:
                    left, link = link, same[link]
                else:
                    same[left] = right
                    left, right = right, link
                    link = same[left]
            same[left] = right
        start = y % tall * gap * 3
        line = source[start:start + gap * 3]
        colors = [None] * wide
        for x in range(wide - 1, -1, -1):
            if same[x] == x:
                at = x % gap * 3
                colors[x] = line[at:at + 3]
            else:
                colors[x] = colors[same[x]]
        rows.append(b"".join(colors))
    out.frombytes(b"".join(rows))
    return out


def make(image, settings, out_dir, pattern=None):
    # Losing a colour to a rounded transparency key would silently change the silhouette or tile.
    for source in (image, pattern):
        if (source is not None and source.mode == "RGB" and source.info.get("depth_loss")
                and "transparency" in source.info):
            raise ValueError("a 16-bit RGB transparency key can hide other colours. Export the original as RGBA first")
    wide = int(settings.get("width", 1600))
    high = max(1, round(wide * image.height / image.width))
    if high > 4 * wide:
        raise ValueError("this picture is too tall and narrow. Add space at its sides first")
    strips, seed = int(settings.get("strips", 9)), int(settings.get("seed", 1))
    gap = round(wide / strips)
    near = heights(image, str(settings.get("read_as", "shape")), (wide, high))
    if pattern is None:
        tile = confetti(gap, min(high, gap * 5), PALETTES[str(settings.get("colors", "bright"))], seed)
    else:
        rgba = pattern.convert("RGBA")
        flat = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("RGB")
        tile = flat.resize((gap, max(1, round(gap * flat.height / flat.width))), Image.Resampling.LANCZOS)
        if max(ImageStat.Stat(tile).stddev) < 8:
            raise ValueError("the pattern is almost one colour, so nothing can be seen in it. Use a busier picture")
    distance = repeats(gap, int(settings.get("depth", 30)) / 100, settings.get("look") == "cross-eyed")
    result = weave(near, tile, distance)
    if settings.get("dots", True):
        r, y = max(4, gap // 14), max(8, gap // 7)
        draw = ImageDraw.Draw(result)
        for x in (wide / 2 - distance[0] / 2, wide / 2 + distance[0] / 2):
            draw.ellipse((x - r * 1.5, y - r * 1.5, x + r * 1.5, y + r * 1.5), fill="white")
            draw.ellipse((x - r, y - r, x + r, y + r), fill="black")
    outputs = {}
    for name, picture in (("image", result), ("answer", near)):
        path = os.path.join(out_dir, "hidden-picture.png" if name == "image" else "answer.png")
        picture.save(path)
        outputs[name] = {"path": path, "format": "png", "props": {"width": wide, "height": high, "format": "png"}}
    return outputs
