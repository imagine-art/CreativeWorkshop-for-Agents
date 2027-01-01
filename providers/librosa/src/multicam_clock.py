"""Map camera picture times onto one sound clock."""

from dataclasses import dataclass

import numpy as np

import mic_sync


SYNC_TARGET = 0.010                     # beyond this the report carries a warning
MOST_ERROR = 0.020                      # well under one frame at 30 frames per second
MOST_SPREAD = 0.025                     # people sit at different distances from each camera: 3 ms per metre
MOST_ANCHORS = 120
WINDOW_SECONDS = 2
MIN_ANCHORS = 5


@dataclass(frozen=True)
class ClipEvidence:
    name: str
    duration: float
    local: np.ndarray
    reference: np.ndarray


@dataclass(frozen=True)
class ClipClock:
    offset: float
    speed: float
    uncertainty: float
    sound_spread: float
    nudge: float

    def picture_time(self, seconds):
        return self.offset + self.speed * seconds + self.nudge


def measure_clip(name, clip, reference):
    """Collect local waveform matches around the existing coarse alignment."""
    rate = mic_sync.RATE
    duration = len(clip) / rate
    try:
        if len(clip) <= len(reference):
            offset, speed, _, _ = mic_sync.locate(clip, reference)
        else:
            inverse, rate_ratio, _, _ = mic_sync.locate(reference, clip)
            offset, speed = -inverse / rate_ratio, 1 / rate_ratio
    except mic_sync.Stop as exc:
        raise mic_sync.Stop(exc.code, f"{name}: {exc}", exc.fix) from exc

    # The coarse matcher can find a shorter overlap than the whole clip.
    begin = max(0.0, -offset / speed)
    end = min(duration, (len(reference) / rate - offset) / speed)
    span = end - begin
    count = min(MOST_ANCHORS, max(0, int(span // WINDOW_SECONDS)))
    width = WINDOW_SECONDS * rate
    local, master = [], []
    for time in np.linspace(begin, end - WINDOW_SECONDS, count):
        first = round(time * rate)
        piece = clip[first:first + width]
        if len(piece) != width or np.max(np.abs(piece)) < 1e-4:
            continue
        start = first / rate
        expected = offset + speed * start
        # The coarse speed can be off when people at different distances take
        # turns, which blurs the match. Most clocks are within 0.2 ms here.
        (sharpness, lag, pace) = max(
            (*mic_sync._peak(mic_sync._match(piece, reference, expected, rate_guess))[::-1], rate_guess)
            for rate_guess in (speed, 1.0))
        if sharpness >= mic_sync.SHARP and abs(lag) < mic_sync.NEAR - 0.002:
            center = start + WINDOW_SECONDS / 2
            local.append(center)
            master.append(expected + pace * WINDOW_SECONDS / 2 + lag)
    if len(local) < MIN_ANCHORS:
        raise mic_sync.Stop(
            "multicam.clock-evidence",
            f"{name}: only {len(local)} distinct sound matches on the shared range {begin:.3f}–{end:.3f} s",
            "Use a longer shared recording with clear, distinct sound.",
        )
    return ClipEvidence(name, duration, np.asarray(local), np.asarray(master))


def fit_camera(evidence, nudge=0.0):
    """Fit one within-clip slope and an independent offset for every clip."""
    training = []
    for clip in evidence:
        training.append((clip.local, clip.reference))

    # Centering each clip separately eliminates its unknown start offset.
    local = np.concatenate([x - x.mean() for x, _ in training])
    reference = np.concatenate([y - y.mean() for _, y in training])
    information = float(local @ local)
    speed = float(local @ reference / information)
    residuals = reference - speed * local
    degrees = len(residuals) - len(evidence) - 1
    # Scatter has a one-sample floor so exact synthetic peaks do not imply
    # perfect clocks. Matches from one person's turn share one distance to the
    # microphones, so neighbours repeat each other and count for less.
    scatter = max(float(np.sqrt(residuals @ residuals / degrees)), 1 / mic_sync.RATE)
    repeat = float(residuals[1:] @ residuals[:-1] / max(residuals @ residuals, 1e-18))
    repeat = min(max(repeat, 0.0), 0.9)
    scatter *= np.sqrt((1 + repeat) / (1 - repeat))
    slope_error = 3 * scatter / np.sqrt(information)
    clocks = {}
    for clip, (x, y) in zip(evidence, training):
        offset = float(np.mean(y - speed * x))
        errors = np.abs(y - (offset + speed * x))
        spread = float(errors.max())
        distance = max(x.mean(), clip.duration - x.mean())
        # Around the mean, the errors of slope and offset are independent.
        bound = float(np.hypot(slope_error * distance, 3 * scatter / np.sqrt(len(x))))
        if bound > MOST_ERROR or spread > MOST_SPREAD or abs(speed - 1) > mic_sync.MAX_DRIFT:
            at = float(x[errors.argmax()])
            raise mic_sync.Stop(
                "multicam.clock-uncertain",
                f"{clip.name}: estimated error up to {1000 * bound:.1f} ms, with one match "
                f"{1000 * spread:.1f} ms away at {at:.3f} s and a shared clock rate of {(speed - 1) * 1e6:+.0f} ppm",
                "Use a longer shared recording or split the material where the recording clock changes.",
            )
        clocks[clip.name] = ClipClock(offset, speed, bound, spread, nudge)
    return clocks
