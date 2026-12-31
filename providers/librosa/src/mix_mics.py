"""Mix the microphones of one conversation the way an engineer does: open the one that is being spoken into.

Every microphone also hears the other speakers. Adding all of them up makes voices hollow, because each one arrives
several times with small delays, and it adds up the noise of every room. How loud speaker A is in the microphone of
speaker B hardly changes during a recording. That is learned here, and what is left above it is a microphone's own
speaker. The open microphones share one amount of gain, so the noise stays the same however many people talk.
"""
import json
import os
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
import soundfile
from scipy import ndimage, signal

from fit_music import Stop
from mic_sync import Stop as ArchiveStop
from multicam_media import extract_archive

RATE = 48000
STEP = RATE // 100                      # samples per level measurement
BLOCK = 30 * RATE                       # samples that are mixed at a time
MOST, LONGEST = 16, 3 * 3600            # microphones, seconds
ACTIVE = 12.0                           # dB above its own noise at which a microphone hears somebody
CLEAR = 6.0                             # dB above the bleed that has to be somebody else
LOWEST = -75.0                          # dB below which nothing counts as a voice
TAIL = 10                               # steps for which a room keeps a voice after it stopped
AHEAD, HOLD = 6, 25                     # steps a microphone opens early and stays open
SHORTEST = 30                           # steps somebody has to speak to count as a speaker
MOST_GAIN = 20.0                        # dB by which a quiet speaker is raised, or a loud one lowered
QUIET = -120.0                          # dB that stand for silence


def _convert(files, work):
    """[(name, mono WAV at RATE)] in the order of the names."""
    if not 2 <= len(files) <= MOST:
        raise Stop("archive.count", f"the ZIP has {len(files)} files, and 2 to {MOST} microphones can be mixed",
                   "put one sound file per microphone in the ZIP and nothing else")
    done = []
    for number, name in enumerate(sorted(files)):
        wav = os.path.join(work, f"mic-{number}.wav")
        run = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", str(files[name]),
                              "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-t", str(LONGEST + 1), "-c:a", "pcm_f32le", wav],
                             capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode or not os.path.isfile(wav):
            raise Stop("audio.no-sound", f"no sound could be read from {name}", "take it out of the ZIP, or export it again")
        if soundfile.info(wav).frames > LONGEST * RATE:
            raise Stop("audio.too-long", f"{name} is longer than {LONGEST // 3600} hours", "mix the recording in parts")
        done.append((name, wav))
    return done


def _levels(wav, steps):
    """How loud a microphone is every 10 ms in dB, without the rumble below a voice."""
    rumble = signal.butter(2, 100, "highpass", fs=RATE, output="sos")
    state, power = np.zeros((len(rumble), 2)), []
    for block in soundfile.blocks(wav, BLOCK, dtype="float32"):
        block, state = signal.sosfilt(rumble, block, zi=state)
        block = np.pad(block, (0, -len(block) % STEP))
        power.append((block.reshape(-1, STEP) ** 2).mean(axis=1))
    power = np.concatenate(power) if power else np.zeros(1)
    power = np.pad(ndimage.uniform_filter1d(power, 5), (0, steps - len(power)))
    return 10 * np.log10(np.maximum(power, 10 ** (QUIET / 10)))


def _speakers(levels):
    """(bleed, own): how loud microphone j is in microphone i, and when each hears its own speaker."""
    count = len(levels)
    clear = np.zeros_like(levels)
    for row, above in zip(levels, clear):
        heard = row > QUIET + 1
        if heard.any():
            noise = np.percentile(row[heard], 10)
            if heard.mean() < 0.95:             # a gate or noise reduction cut the pauses out, so there is no noise to measure
                noise = min(noise, np.percentile(row[heard], 95) - 30)
            above[:] = np.where(row > LOWEST, row - noise, 0)
    active = clear > ACTIVE
    # The microphone in front of a speaker hears that voice clearest, whatever it was set to.
    best = np.zeros_like(active)
    best[clear.argmax(axis=0), np.arange(levels.shape[1])] = True
    own = np.stack([ndimage.binary_opening(row, np.ones(SHORTEST // 3)) for row in best & active])
    if not own.any():
        raise Stop("audio.silent", "nobody can be heard in these recordings", "check that the files hold voices")
    used = own.sum(axis=1) >= min(SHORTEST, own.sum(axis=1).max())

    # A voice that just stopped still sounds in the room, and reaches the other microphones a moment later.
    recent = ndimage.maximum_filter1d(levels, TAIL + 1, axis=1, origin=TAIL // 2)
    bleed = np.full((count, count), QUIET)
    for _ in range(3):
        for j in np.flatnonzero(used):
            alone = own[j] & (own.sum(axis=0) == 1)
            if alone.any():
                alone &= levels[j] >= np.median(levels[j][alone])
                for i in set(range(count)) - {j}:
                    bleed[i, j] = np.median((levels[i] - levels[j])[alone])
        expected = np.stack([(recent + row[:, None]).max(axis=0) for row in bleed])
        own = active & (levels > expected + CLEAR) & used[:, None]
    return bleed, own


def _shares(levels, own, loud, depth):
    """How far each microphone is open every 10 ms."""
    size = AHEAD + HOLD + 1
    voice = np.where(own, levels - loud[:, None], QUIET)
    voice = ndimage.maximum_filter1d(voice, size, axis=1, origin=(HOLD - AHEAD) // 2, mode="constant", cval=QUIET)
    power = np.where(voice > QUIET, 10 ** (voice / 10), 0)
    # While nobody speaks the last speaker's microphone stays open: opening and closing the room would be heard.
    spoken = np.flatnonzero(power.any(axis=0))
    last = np.maximum(np.searchsorted(spoken, np.arange(power.shape[1]), side="right") - 1, 0)
    power = power[:, spoken[last]]
    share = np.maximum(np.sqrt(power / power.sum(axis=0)), 10 ** (-depth / 20))
    share[~own.any(axis=1)] = 0
    window = np.hanning(11)[1:-1]
    return ndimage.convolve1d(share, window / window.sum(), axis=1, mode="nearest")


def _write(tracks, gains, places, frames, work, out):
    """Mix block by block, then write the result as loud as it is, or just below the point where it would clip."""
    channels, peak = places.shape[1], 0.0
    middle = np.arange(gains.shape[1]) * STEP + STEP / 2
    draft = os.path.join(work, "mix.wav")
    readers = [soundfile.SoundFile(wav) for _, wav in tracks]
    try:
        with soundfile.SoundFile(draft, "w", RATE, channels, subtype="FLOAT") as f:
            for start in range(0, frames, BLOCK):
                size = min(BLOCK, frames - start)
                mix, at = np.zeros((size, channels)), np.arange(start, start + size)
                for reader, gain, place in zip(readers, gains, places):
                    sound = reader.read(size, dtype="float32")
                    mix[:len(sound)] += (sound * np.interp(at[:len(sound)], middle, gain))[:, None] * place
                peak = max(peak, float(np.abs(mix).max()))
                f.write(mix)
    finally:
        for reader in readers:
            reader.close()
    scale = min(1.0, 0.97 / peak) if peak else 1.0
    with soundfile.SoundFile(out, "w", RATE, channels, subtype="PCM_24") as f:
        for block in soundfile.blocks(draft, BLOCK, dtype="float64", always_2d=True):
            f.write(block * scale)
    return scale


def mix(path, settings, out_dir):
    depth, spread = float(settings.get("turn_down", 20)), float(settings.get("spread", 0))
    with tempfile.TemporaryDirectory(dir=out_dir, prefix="mics-") as work:
        try:
            files = extract_archive(path, work)
        except ArchiveStop as problem:
            raise Stop("archive.invalid", str(problem), "supply a ZIP with one sound file per microphone") from None
        tracks = _convert(files, work)
        frames = max(soundfile.info(wav).frames for _, wav in tracks)
        steps = max(1, -(-frames // STEP))
        levels = np.stack([_levels(wav, steps) for _, wav in tracks])
        bleed, own = _speakers(levels)
        speaks = own.any(axis=1)
        loud = np.array([10 * np.log10((10 ** (row[on] / 10)).mean()) if on.any() else 0.0 for row, on in zip(levels, own)])
        raised = np.zeros(len(tracks))
        if settings.get("even", True):
            raised[speaks] = np.clip(np.median(loud[speaks]) - loud[speaks], -MOST_GAIN, MOST_GAIN)
        gains = _shares(levels, own, loud, depth) * 10 ** (raised[:, None] / 20)

        places = np.ones((len(tracks), 1))
        if spread:
            side = np.zeros(len(tracks))
            side[speaks] = np.linspace(-spread, spread, speaks.sum()) if speaks.sum() > 1 else 0
            angle = (side + 1) * np.pi / 4
            places = np.stack([np.cos(angle), np.sin(angle)], axis=1)
        out = os.path.join(out_dir, "conversation.wav")
        scale = _write(tracks, gains, places, frames, work, out)

    microphones = []
    for i, (name, _) in enumerate(tracks):
        # Against its own speaker, so that a microphone that was set louder does not seem to hear more.
        others = [bleed[i, j] + loud[j] - loud[i] for j in range(len(tracks)) if j != i and speaks[i] and speaks[j]]
        microphones.append({
            "file": name, "speaker": bool(speaks[i]), "speaking_seconds": round(float(own[i].sum()) / 100, 1),
            "level_db": round(float(loud[i]), 1) if speaks[i] else None,
            "raised_db": round(float(raised[i]), 1) if speaks[i] else None,
            "others_db": round(float(max(others)), 1) if others else None})
    report = os.path.join(out_dir, "microphones.json")
    with open(report, "w", encoding="utf-8") as f:
        json.dump({"duration": round(frames / RATE, 3), "peak_scale_db": round(20 * float(np.log10(scale)), 1),
                   "microphones": microphones}, f, indent=2, ensure_ascii=False)
    return {
        "audio": {"path": out, "format": "wav", "props": {
            "duration": round(frames / RATE, 3), "sample_rate": RATE, "channels": places.shape[1],
            "microphones": len(tracks), "speakers": int(speaks.sum())}},
        "report": {"path": report, "format": "json"}}
