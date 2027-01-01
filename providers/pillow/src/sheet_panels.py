"""Find separated panel rows and columns without resampling the source."""

from PIL import Image, ImageChops, ImageStat


def _border_strips(image):
    width, height = image.size
    return (
        image.crop((0, 0, width, 1)),
        image.crop((0, height - 1, width, height)),
        image.crop((0, 1, 1, height - 1)).transpose(Image.Transpose.ROTATE_90),
        image.crop((width - 1, 1, width, height - 1)).transpose(Image.Transpose.ROTATE_90),
    )


def _border_sample(image):
    strips = _border_strips(image)
    sample = Image.new(image.mode, (sum(strip.width for strip in strips), 1))
    offset = 0
    for strip in strips:
        sample.paste(strip, (offset, 0))
        offset += strip.width
    return sample


def _foreground_mask(image, tolerance):
    pixels = image.convert("RGBA")
    border = _border_sample(pixels)
    color = tuple(int(value) for value in ImageStat.Stat(border).median)
    if color[3] <= tolerance:
        # Ignore hidden RGB values in transparent gutters.
        contrast = pixels.getchannel("A")
    else:
        difference = ImageChops.difference(pixels, Image.new("RGBA", pixels.size, color))
        red, green, blue, alpha = difference.split()
        contrast = ImageChops.lighter(ImageChops.lighter(red, green), ImageChops.lighter(blue, alpha))
    mask = contrast.point([0 if value <= tolerance else 255 for value in range(256)])
    border_pixels = _border_sample(mask)
    if border_pixels.histogram()[0] * 5 < border_pixels.width * 4:
        raise ValueError("The sheet needs a solid-colour or transparent outer border")
    return mask


def _panels_on_axis(projection, minimum_gutter):
    spans = []
    start = previous = None
    for position, occupied in enumerate(projection):
        if not occupied:
            continue
        if previous is None:
            start = position
        elif position - previous - 1 >= minimum_gutter:
            spans.append((start, previous + 1))
            start = position
        previous = position
    if previous is not None:
        spans.append((start, previous + 1))
    return spans


def panel_rectangles(image, settings):
    if image.width < 3 or image.height < 3:
        raise ValueError("The sheet must be at least three pixels wide and high")
    mask = _foreground_mask(image, settings["tolerance"])
    x_projection, y_projection = mask.getprojection()
    xs = _panels_on_axis(x_projection, settings["minimum_gutter"])
    ys = _panels_on_axis(y_projection, settings["minimum_gutter"])
    rows, columns = len(ys), len(xs)
    if not 2 <= rows * columns or max(rows, columns) > 32:
        raise ValueError("Expected multiple aligned panels with visible gutters, up to 32 rows and columns")
    if (settings["rows"] not in (0, rows) or settings["columns"] not in (0, columns)):
        raise ValueError(f"Detected {rows} rows and {columns} columns; check the grid and minimum gutter")
    if settings["order"] == "right-to-left":
        xs.reverse()
    panels = []
    for row, (top, bottom) in enumerate(ys, start=1):
        for column, (left, right) in enumerate(xs, start=1):
            if mask.crop((left, top, right, bottom)).getbbox() is None:
                raise ValueError(f"Missing panel at row {row}, column {column}")
            panels.append({
                "file": f"panel-{row:02d}-{column:02d}.png",
                "row": row, "column": column,
                "x": left, "y": top, "width": right - left, "height": bottom - top,
            })
    return panels
