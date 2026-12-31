"""Gray pictures with more than 8 bits a pixel."""
import math
from array import array


def eight_bit(image):
    """A gray picture of 16 or 32 bits with 8, as it looks. Pillow's own convert() clips the samples instead."""
    if image.mode == "F":
        # The same limits as the other picture tools: 0 is black, 1 is white, and decimals may go a little past both.
        low, high = image.getextrema()
        # The extrema skip samples that are not a number. One of those is enough to spoil the sum.
        if not math.isfinite(sum(array("f", image.tobytes()))) or low < -0.125 or high > 2:
            raise ValueError("its gray values are not between 0 for black and 1 for white. Save it as a 16-bit PNG")
        return image.point(lambda value: value * 255 + 0.5).convert("L")
    image = image.convert("I")
    low, high = image.getextrema()
    if low < 0 or high > 65535:
        raise ValueError("its gray values are not between 0 for black and 65535 for white. Save it as a 16-bit PNG")
    return image.point(lambda value: (value + 128) / 257).convert("L")
