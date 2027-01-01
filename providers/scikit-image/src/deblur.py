"""Undo the blur of a lens that was out of focus or a camera that moved, by working back from its shape."""
import math

import numpy as np
from scipy import fft

FINE = 9            # points per pixel along each side when a blur is drawn


def _spot(kind, size, angle):
    """What the blur makes of a single point, with a sum of 1."""
    if kind == "motion":
        half = size / 2
        steps = np.linspace(-half, half, max(int(size * FINE), 2))
        xs, ys = steps * math.cos(math.radians(angle)), -steps * math.sin(math.radians(angle))
    else:
        grid = (np.arange(-math.ceil(size) * FINE, math.ceil(size) * FINE + 1)) / FINE
        xs, ys = (axis.ravel() for axis in np.meshgrid(grid, grid))
        inside = xs * xs + ys * ys <= size * size
        xs, ys = xs[inside], ys[inside]
    reach = math.ceil(max(np.abs(xs).max(), np.abs(ys).max())) + 1
    spot = np.zeros((2 * reach + 1, 2 * reach + 1))
    # Share each point between the four pixels around it.
    left, top = np.floor(xs).astype(int), np.floor(ys).astype(int)
    fx, fy = xs - left, ys - top
    for dx, dy, share in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        np.add.at(spot, (top + dy + reach, left + dx + reach), share)
    return spot / spot.sum()


def _calm(plane, strength):
    """Where the picture is even, pull it towards its surroundings: this keeps grain from being mistaken for detail."""
    down, across = np.diff(plane, axis=0, append=plane[-1:]), np.diff(plane, axis=1, append=plane[:, -1:])
    size = np.sqrt(down * down + across * across + 1e-6)
    down, across = down / size, across / size
    spread = np.diff(down, axis=0, prepend=np.zeros((1, down.shape[1]))) + np.diff(across, axis=1, prepend=np.zeros((across.shape[0], 1)))
    return np.maximum(1 - strength * spread, 0.2)


def sharpen(rgb, s):
    kind, size = str(s.get("kind", "focus")), float(s.get("size", 3))
    if size * 4 > min(rgb.shape[:2]):
        raise ValueError(f"size {size:g} is too large for a picture of {rgb.shape[1]} x {rgb.shape[0]} pixels")
    spot = _spot(kind, size, float(s.get("angle", 0)))
    rounds, grain = int(s.get("rounds", 30)), float(s.get("grain", 0.5)) * 0.01
    # Blur works on light, not on the stored values, which are bent to suit the eye.
    light = np.where(rgb <= 0.04045, rgb / 12.92, ((np.maximum(rgb, 0) + 0.055) / 1.055) ** 2.4)
    edge = spot.shape[0] * 2            # mirrored outside, so that no waves run in from the edge
    height, width = light.shape[:2]
    wide = np.pad(light, ((edge, edge), (edge, edge), (0, 0)), mode="reflect" if edge < min(height, width) else "symmetric")
    shape = tuple(fft.next_fast_len(n + spot.shape[0], real=True) for n in wide.shape[:2])
    there = fft.rfft2(spot, shape)
    half = spot.shape[0] // 2

    def blurred(plane, back):
        spread = fft.irfft2(fft.rfft2(plane, shape) * (np.conj(there) if back else there), shape)
        # The spot is stored from its corner, so everything has moved by half of it.
        spread = np.roll(spread, (half, half) if back else (-half, -half), axis=(0, 1))
        return spread[:plane.shape[0], :plane.shape[1]]

    result = np.empty_like(light)
    for channel in range(3):
        seen = np.maximum(wide[..., channel], 1e-4)
        guess = seen.copy()
        for _ in range(rounds):
            guess = guess * blurred(seen / np.maximum(blurred(guess, False), 1e-4), True)
            if grain:
                guess = guess / _calm(guess, grain)
            guess = np.clip(guess, 0, 2)
        result[..., channel] = guess[edge:edge + height, edge:edge + width]
    result = np.clip(result, 0, 1)
    return np.where(result <= 0.0031308, result * 12.92, 1.055 * result ** (1 / 2.4) - 0.055)
