"""Pixels of any depth as 0 (black) to 1 (white)."""
import numpy as np
from PIL import Image
from skimage import util


def unit(values):
    """img_as_float scales a 32-bit whole number by its full type, which makes a picture black."""
    if values.dtype.kind == "f":
        # The same limits as the other picture tools: a little overshoot and one stop of highlights are clipped.
        if not (np.isfinite(values).all() and values.min() >= -0.125 and values.max() <= 2.0):
            raise ValueError("this picture's float values are not all between -0.125 and 2: 0 is black and 1 is "
                             "white. Save it with values from 0 to 1, or as a 16-bit TIFF")
        return np.clip(values.astype(np.float64), 0, 1)
    if values.dtype.kind in "iu" and values.dtype.itemsize > 2:
        if values.min() < 0 or values.max() > 65535:
            raise ValueError("this picture has whole-number values outside 0 to 65535, so it cannot be read as a "
                             "16-bit gray. Save it as an unsigned 16-bit TIFF")
        return values / 65535
    return util.img_as_float(values)


def gray16(image):
    """Read either byte order, keeping transparent pixels clear."""
    levels = np.asarray(image)
    gray = Image.fromarray((levels >> 8).astype(np.uint8))
    # A PNG transparency key names an exact 16-bit sample. Nearby shades can share its high byte.
    if "transparency" in image.info:
        opaque = levels != image.info["transparency"]
        gray.putalpha(Image.fromarray(opaque.astype(np.uint8) * 255))
    return gray
