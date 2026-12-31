"""How the two ears hear a sound from each direction, from the measurements of the KEMAR dummy head (Gardner and Martin, 1995).

Every direction has a delay between the ears, and one filter for each ear without any delay. Both can be blended between directions without
the hollow sound of two copies that arrive at different times.
"""
import os
import sys

import h5py
import numpy as np
from scipy.signal import resample_poly
from scipy.spatial import ConvexHull

from stop import Stop

SIZE = 2048                     # of the Fourier transforms
LOWEST = -40                    # degrees: there are no measurements further down


def vectors(angle, height):
    """Clockwise from the front, and up from the ears, both in degrees."""
    angle, height = np.radians(angle), np.radians(height)
    return np.stack([np.cos(height) * np.cos(angle), np.cos(height) * np.sin(angle), np.sin(height)], -1)


def _without_delay(level):
    """The logarithm of the spectrum of the shortest filter with this level (natural logarithm)."""
    echo = np.fft.irfft(level, axis=-1)
    half = echo.shape[-1] // 2
    echo[..., 1:half] *= 2
    echo[..., half + 1:] = 0
    return np.fft.rfft(echo, axis=-1)


class Ears:
    def __init__(self, rate):
        path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "ears", "mit_kemar_normal_pinna.sofa")
        if not os.path.isfile(path):
            raise Stop("provider.missing-measurements", "the measurements of the ears are not downloaded yet", "run: bin/cw add pyroomacoustics")
        with h5py.File(path, "r") as f:
            heard, places, measured = f["Data.IR"][:], f["SourcePosition"][:], float(f["Data.SamplingRate"][0])
        height = places[:, 1]
        self.points = vectors(-places[:, 0], height)            # the file counts to the left
        size = 1024
        spectrum = np.fft.rfft(heard, size, axis=-1)
        level = np.log(np.maximum(np.abs(spectrum), 1e-6))
        steps = np.fft.rfftfreq(size, 1 / measured)
        # The loudspeaker and the ear canal colour every direction alike. Taking the mean of all directions away removes this.
        ring = {value: (height == value).sum() for value in np.unique(height)}
        share = np.array([np.cos(np.radians(min(value, 87))) / ring[value] for value in height])
        mean = np.log(np.average(np.exp(2 * level).mean(1), axis=0, weights=share)) / 2
        level -= mean
        # The loudspeaker had no bass, and a head is no obstacle for it.
        level *= np.clip((steps - 120) / 180, 0, 1)
        top = np.searchsorted(steps, 16000)
        level[..., top:] = level[..., top:top + 1]
        wanted = np.fft.rfftfreq(SIZE, 1 / rate)
        place = np.clip(wanted / steps[1], 0, len(steps) - 1.001)
        low = place.astype(int)
        smooth = level[..., low] + (level[..., low + 1] - level[..., low]) * (place - low)
        self.filters = _without_delay(smooth).astype(np.complex64)
        # The delay is what is left when the filter without delay is compared with the measurement.
        fine = 10
        plain = np.fft.irfft(np.exp(_without_delay(np.log(np.maximum(np.abs(spectrum), 1e-6)))), size)
        both = np.fft.irfft(np.fft.rfft(heard, 2 * size) * np.conj(np.fft.rfft(plain, 2 * size)))[..., :256]
        arrival = resample_poly(both, fine, 1, axis=-1).argmax(-1) / fine / measured
        self.between = arrival[:, 0] - arrival[:, 1]            # seconds that the left ear hears it later
        corners = ConvexHull(self.points).simplices
        self.corners, self.inverse = corners, np.linalg.inv(self.points[corners].transpose(0, 2, 1))

    def around(self, angle, height):
        """The three measured directions around each direction, and how much each one counts."""
        wanted = vectors(angle, np.clip(height, LOWEST, 90))
        found, shares = np.empty((len(wanted), 3), int), np.empty((len(wanted), 3))
        for first in range(0, len(wanted), 512):
            part = np.einsum("fij,nj->nfi", self.inverse, wanted[first:first + 512])
            best = part.min(-1).argmax(-1)
            found[first:first + 512] = self.corners[best]
            shares[first:first + 512] = np.maximum(part[np.arange(len(best)), best], 0)
        return found, shares / shares.sum(1, keepdims=True)
