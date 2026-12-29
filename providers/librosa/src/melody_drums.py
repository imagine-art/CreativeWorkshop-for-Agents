"""Split music into what rings and what hits, without an AI model. Both parts keep the stereo picture."""
import os

import librosa
import numpy as np
import soundfile

WINDOW, HOP = 2048, 512
BLOCK = 4096            # frames worked on at once, so that an hour of music fits in memory
MARGIN = 64             # frames of neighbouring sound each block also sees, more than the filters reach


def _block(sound, strictness):
    """(ringing, hitting) for one stretch of all channels. One mask for all of them keeps every sound in its place."""
    spectra = [librosa.stft(channel, n_fft=WINDOW, hop_length=HOP) for channel in sound]
    loudness = np.sqrt(np.mean([np.abs(one) ** 2 for one in spectra], axis=0))
    masks = librosa.decompose.hpss(loudness, mask=True, margin=(strictness, strictness))
    return [np.stack([librosa.istft(one * mask, hop_length=HOP, n_fft=WINDOW, length=sound.shape[1])
                      for one in spectra]) for mask in masks]


def split(sound, strictness=1.0):
    length = sound.shape[1]
    parts = [np.zeros(sound.shape, np.float32) for _ in range(2)]
    for start in range(0, length, BLOCK * HOP):
        end, before = min(start + BLOCK * HOP, length), min(start, MARGIN * HOP)
        heard = sound[:, start - before:end + MARGIN * HOP]
        if heard.shape[1] < WINDOW:
            heard = np.pad(heard, ((0, 0), (0, WINDOW - heard.shape[1])))
        for whole, piece in zip(parts, _block(heard, strictness)):
            whole[:, start:end] = piece[:, before:before + end - start]
    return parts


def write(sound, rate, strictness, fmt, out_dir):
    if not sound.shape[1] or float(np.max(np.abs(sound))) < 1e-4:
        raise ValueError("nothing to separate: the recording is silent")
    parts = split(sound, strictness)
    # A part alone can reach higher than the mix. Lower both by the same amount then, so that they still fit together.
    peak = max(float(np.max(np.abs(part))) for part in parts)
    if peak > 1:
        parts = [part / peak for part in parts]
    total, outputs = sum(float(np.sum(part.astype(np.float64) ** 2)) for part in parts) or 1.0, {}
    for name, part in zip(("melody", "drums"), parts):
        path = os.path.join(out_dir, f"{name}.{fmt}")
        soundfile.write(path, part.T, rate, subtype="PCM_24")
        outputs[name] = {"path": path, "format": fmt, "props": {
            "duration": round(part.shape[1] / rate, 3), "sample_rate": int(rate), "channels": int(part.shape[0]),
            "share": round(float(np.sum(part.astype(np.float64) ** 2)) / total, 3),
            "lowered_db": round(20 * float(np.log10(max(peak, 1))), 2)}}
    return outputs
