"""Draw a picture with printing dots, as in comics, newspapers and screen prints."""
import math

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageMath

# The classic angles. Screens that lie at the same angle would make a coarse pattern of their own.
INKS = (((0, 174, 239), 15), ((236, 0, 140), 75), ((255, 242, 0), 0), ((0, 0, 0), 45))

SMALLEST = 2        # pixels between two dots; closer ones cannot be told apart, and would need an enormous picture
EDGE = 0.5          # shapes are drawn with their outline, which adds half a pixel on every side


def _covered(radius):
    """The share of a square cell that a round dot covers. From half a cell on, its sides leave the cell."""
    if radius <= 0.5:
        return math.pi * radius * radius
    if radius >= math.sqrt(0.5):
        return 1.0
    half = math.acos(0.5 / radius)
    return math.pi * radius * radius - 4 * (radius * radius * half - 0.5 * math.sqrt(radius * radius - 0.25))


def _radii():
    """For every tone from 0 to 255, the dot that covers that share of its cell."""
    found, radius = [], 0.0
    for tone in range(256):
        while _covered(radius) < tone / 255:
            radius += 0.0005
        found.append(radius)
    return found


RADII = _radii()


def _screen(tone, alpha, cell, angle, shape, fine):
    """A mask of one ink: 255 where it prints. The tone picture is 255 where the ink should be full."""
    width, height = tone.size
    turn = math.radians(angle)
    cos, sin = math.cos(turn), math.sin(turn)
    # The average tone of each cell: read from a picture as small as the cells are large.
    # With transparency every pixel counts by its opacity, so a colour hidden in an empty part never prints.
    picture = tone if alpha is None else Image.merge("LA", (tone, alpha))
    small = picture.resize((max(1, round(width / cell * 2)), max(1, round(height / cell * 2))), Image.Resampling.BOX)
    if alpha is not None:
        # A dot centred just outside a cutout can still reach its edge. Borrow only visible ink
        # from the surrounding cell, weighted by opacity. The final alpha clips the print.
        empty = small.getchannel("A").point([255] + [0] * 255)
        if empty.getbbox():
            nearby = small.convert("La").filter(ImageFilter.BoxBlur(2)).convert("LA")
            small.paste(nearby, mask=empty)
    small = small.getchannel(0)
    pixels, across, down = small.load(), small.width, small.height
    mask = Image.new("L", (width * fine, height * fine), 0)
    draw = ImageDraw.Draw(mask)
    reach = int(math.hypot(width, height) / cell / 2) + 2
    size = cell * fine

    def at(x, y):
        """The place of a grid point in the picture, and the tone there. Outside, the nearest edge counts."""
        px, py = width / 2 + (x * cos - y * sin) * cell, height / 2 + (x * sin + y * cos) * cell
        column = min(max(int(px / width * across), 0), across - 1)
        row = min(max(int(py / height * down), 0), down - 1)
        return px * fine, py * fine, pixels[column, row]

    for y in range(-reach, reach + 1):
        if shape == "line":
            row = [at(x / 2, y) for x in range(-2 * reach, 2 * reach + 1)]
            wide = [max(size * t / 510 - (EDGE if t < 255 else 0), 0) for _, _, t in row]
            one = [(px - sin * w, py + cos * w) for (px, py, _), w in zip(row, wide)]
            two = [(px + sin * w, py - cos * w) for (px, py, _), w in zip(row, wide)]
            for i in range(len(row) - 1):
                if row[i][2] or row[i + 1][2]:
                    draw.polygon([one[i], one[i + 1], two[i + 1], two[i]], fill=255)
            continue
        for x in range(-reach, reach + 1):
            px, py, t = at(x, y)
            if not t or not (-size < px < width * fine + size and -size < py < height * fine + size):
                continue
            if shape == "square":
                half = size * math.sqrt(t / 255) / 2 - (EDGE if t < 255 else 0)
                a, b = half * (cos - sin), half * (sin + cos)
                draw.polygon([(px + a, py + b), (px - b, py + a), (px - a, py - b), (px + b, py - a)], fill=255)
            else:
                r = max(RADII[t] * size - (EDGE if t < 255 else 0), 0)
                draw.ellipse((px - r, py - r, px + r, py + r), fill=255)
    return mask.resize((width, height), Image.Resampling.BOX) if fine > 1 else mask


def halftone(image, s, parse_color):
    style, shape, angle = str(s.get("style", "ink")), str(s.get("shape", "dot")), float(s.get("angle", 45))
    alpha = image.convert("RGBA").getchannel("A") if image.has_transparency_data else None
    # The dots follow the colour of the picture alone. Its opacity is put back once, at the end.
    rgb = image.convert("RGBA").convert("RGB")
    cell = float(s.get("size", 0)) or max(3.0, max(rgb.size) / 120)
    if cell < SMALLEST:
        raise ValueError(f"size {cell:g} is too small for dots. Use {SMALLEST} pixels or more, or 0 to choose one that fits")
    if cell > max(rgb.size):
        raise ValueError(f"size {cell:g} is larger than the picture, which is {rgb.width} x {rgb.height} pixels")
    fine = 4 if rgb.width * rgb.height <= 4_000_000 else 3 if rgb.width * rgb.height <= 16_000_000 else 1
    paper = parse_color(s.get("paper", "#ffffff"))
    if style == "color":
        cyan, magenta, yellow = (ImageChops.invert(band) for band in rgb.split())
        black = ImageChops.darker(ImageChops.darker(cyan, magenta), yellow)
        black = ImageChops.multiply(black, black)       # little in light parts, so that the colours stay fresh
        tones = [ImageChops.subtract(band, black) for band in (cyan, magenta, yellow)] + [black]
        # What black leaves over is all that the other inks can fill.
        room = ImageChops.invert(black)
        tones[:3] = [_share(band, room) for band in tones[:3]]
        inks = [(ink, own + angle - 45) for ink, own in INKS]
    else:
        tones, inks = [ImageChops.invert(rgb.convert("L"))], [(parse_color(s.get("ink", "#000000"))[:3], angle)]
    if s.get("invert", False):
        tones = [ImageChops.invert(tone) for tone in tones]
    masks = [_screen(tone, alpha, cell, turn, shape, fine) for tone, (_, turn) in zip(tones, inks)]
    bare = paper[3] < 255               # no paper: only the ink stays, for shirts and stickers
    # Inks let the paper shine through, so without one they are printed on white, which is taken out again below.
    result = Image.new("RGB", rgb.size, "white" if bare else paper[:3])
    for mask, (ink, _) in zip(masks, inks):
        printed = ImageChops.multiply(result, Image.new("RGB", rgb.size, ink)) if style == "color" else ink
        result.paste(printed, (0, 0, *rgb.size), mask)
    if bare:
        cover = masks[0]
        for mask in masks[1:]:
            cover = ImageChops.screen(cover, mask)
        plain = Image.new("RGB", rgb.size, inks[0][0]) if style != "color" else _without_white(result, cover)
        result = plain.convert("RGBA")
        # Where the photo itself is transparent there is nothing to print, also when bright and dark are swapped.
        result.putalpha(cover if alpha is None else ImageChops.multiply(cover, alpha))
    elif alpha is not None:
        result = result.convert("RGBA")
        result.putalpha(alpha)
    return result


def _without_white(printed, cover):
    """The colour of the ink alone: laid over white with this coverage, it looks as printed."""
    return Image.merge("RGB", [ImageMath.lambda_eval(
        lambda a: a["convert"](a["max"](a["min"](
            255 - (255 - a["band"]) * 255 / a["max"](a["cover"], 1), 255), 0), "L"), band=band, cover=cover)
        for band in printed.split()])


def _share(band, room):
    """band / room for every pixel, from 0 to 255."""
    return ImageMath.lambda_eval(
        lambda a: a["convert"](a["min"](a["band"] * 255 / a["max"](a["room"], 1), 255), "L"), band=band, room=room)
