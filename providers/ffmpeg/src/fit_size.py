"""Plan the bitrates and picture size that bring a video under a file size.

A size limit is a budget of bits for the whole running time: part for the file's own bookkeeping, part for the
sound, and the rest for the picture. A picture with too few bits per pixel looks better when it is made smaller.
"""
import math

MEGABYTE = 1_000_000                    # the smaller of the two meanings, so the file also fits the other one
SAFETY = 0.97                           # encoders miss their target rate by a few percent
AUDIO_STEPS = (128_000, 96_000, 64_000, 48_000, 32_000, 24_000)
AUDIO_SHARE = 0.15
LOWEST_VIDEO = 30_000                   # bits per second; below this the picture is not worth keeping
ENOUGH_DETAIL = 0.05                    # bits per pixel and frame that H.264 needs to stay clean
FRAMES_PER_THREAD = 40                  # with fewer, a short video misses its size
SHORT_SIDES = (2160, 1440, 1080, 900, 720, 540, 480, 360, 270, 240, 180, 144)


def bookkeeping(seconds, fps, sound):
    """Bytes an MP4 spends on its index: a few for every picture and every packet of sound."""
    return 4096 + seconds * (fps * 14 + (47 * 10 if sound else 0))


def audio_rate(total):
    """A share of the budget for the sound, as one of the usual AAC rates."""
    return next((step for step in AUDIO_STEPS if step <= total * AUDIO_SHARE), AUDIO_STEPS[-1])


def rates(target_bytes, seconds, fps, sound):
    """Bits per second for picture and sound, or None when the target is too small for this running time."""
    total = (target_bytes * SAFETY - bookkeeping(seconds, fps, sound)) * 8 / seconds
    audio = audio_rate(total) if sound else 0
    video = int(total - audio)
    return (video, audio) if video >= LOWEST_VIDEO else None


def smallest_target(seconds, fps, sound):
    """The smallest number of megabytes that rates() accepts, rounded up to a tenth."""
    bits = LOWEST_VIDEO + (AUDIO_STEPS[-1] if sound else 0)
    size = (bits * seconds / 8 + bookkeeping(seconds, fps, sound)) / SAFETY
    return math.ceil(size / MEGABYTE * 10 + 1e-9) / 10


def _even(value):
    return max(2, int(round(value / 2)) * 2)


def picture(width, height, fps, video):
    """The width, height and frame rate that suit this many bits. Never larger or faster than the source."""
    rate = min(fps, 60.0)
    if video < width * height * rate * ENOUGH_DETAIL:
        rate = min(rate, 30.0)
    short = min(width, height)
    for side in (short, *(step for step in SHORT_SIDES if step < short)):
        size = (_even(width * side / short), _even(height * side / short)) if side < short else (width, height)
        if video >= size[0] * size[1] * rate * ENOUGH_DETAIL:
            break
    return (*size, rate)


def threads(frames, height, cores):
    """How many threads may encode the picture. Each one works on a frame of its own, so with many of them the encoder
    learns too late how large the frames get. The other two limits are the ones x264 has itself."""
    return max(1, min(int(frames / FRAMES_PER_THREAD), cores * 3 // 2, (height + 15) // 32))


def next_rate(video, size, target_bytes):
    """A lower picture rate after a result came out too large."""
    return int(video * target_bytes / size * 0.95)
