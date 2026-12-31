"""Levels of a finished recording, held against what a destination publishes."""
import math
import re
import subprocess

WINDOW = 0.5        # seconds of the quietest stretch that counts as the background noise

# Each rule is (measured value, lowest, highest, unit). None means that side has no limit.
DESTINATIONS = {
    "apple-podcasts": {
        "source": "https://podcasters.apple.com/support/893-audio-requirements",
        "rules": {"integrated_lufs": (-17.0, -15.0, "LUFS"), "true_peak_dbtp": (None, -1.0, "dBTP"),
                  "sample_rate": (44100, None, "Hz")},
    },
    "audiobook": {          # ACX; the three levels are also set out in the Audacity audiobook mastering guide
        "source": "https://help.acx.com/s/article/acx-audio-submission-requirements",
        "rules": {"rms_db": (-23.0, -18.0, "dB"), "peak_db": (None, -3.0, "dB"), "noise_floor_db": (None, -60.0, "dB")},
    },
    "broadcast": {
        "source": "https://tech.ebu.ch/docs/r/r128.pdf",
        "rules": {"integrated_lufs": (-23.5, -22.5, "LUFS"), "true_peak_dbtp": (None, -1.0, "dBTP")},
    },
}

FIXES = {
    "integrated_lufs": "audio.master.normalize with target_lufs {middle}",
    "rms_db": "change the volume with audio.mix.volume until the average level is about {middle} dB, then limit the peaks",
    "true_peak_dbtp": "audio.master.limit with ceiling_db {high}, or a lower one if it still fails",
    "peak_db": "audio.master.limit with ceiling_db {high}",
    "noise_floor_db": "audio.restore.denoise, or record again in a quieter room",
    "sample_rate": "audio.format.resample with sample_rate 44100",
}


def _values(ffmpeg, path, chain):
    """Run one FFmpeg measuring filter over the first sound track and return what it says."""
    done = subprocess.run([ffmpeg, "-hide_banner", "-nostdin", "-i", path, "-map", "0:a:0", "-af", chain, "-f", "null", "-"],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError("ffmpeg could not read the sound: " + "\n".join(done.stderr.strip().splitlines()[-4:]))
    return done.stderr


def _number(text):
    value = float(text)
    return round(value, 2) if math.isfinite(value) else None     # silence reads as -inf, which JSON cannot hold


def levels(ffmpeg, path, sample_rate):
    """Peak and average level of the whole file, and the average level of its quietest half second."""
    whole = _values(ffmpeg, path, "astats=measure_perchannel=none")
    peak = re.search(r"Peak level dB:\s*(\S+)", whole)
    rms = re.search(r"RMS level dB:\s*(\S+)", whole)
    size = max(1, int(sample_rate * WINDOW))
    parts = _values(ffmpeg, path, f"asetnsamples=n={size}:p=0,astats=metadata=1:reset=1:measure_perchannel=none,"
                                  "ametadata=mode=print:key=lavfi.astats.Overall.RMS_level")
    quiet = [float(value) for value in re.findall(r"Overall\.RMS_level=(\S+)", parts)]
    return {"peak_db": _number(peak[1]) if peak else None, "rms_db": _number(rms[1]) if rms else None,
            "noise_floor_db": _number(min(quiet)) if quiet else None}


def checks(destination, measured):
    """One entry for each rule of the destination, in the order they are written."""
    found = []
    for name, (low, high, unit) in DESTINATIONS[destination]["rules"].items():
        value = measured[name]
        silent = value is None          # nothing but digital silence: quiet enough, never loud enough
        ok = low is None if silent else (low is None or value >= low) and (high is None or value <= high)
        needs = f"{low:g} to {high:g}" if low is not None and high is not None else \
            f"at least {low:g}" if low is not None else f"at most {high:g}"
        entry = {"check": name, "ok": ok, "found": value, "needs": f"{needs} {unit}"}
        if not ok:
            middle = (low + high) / 2 if low is not None and high is not None else None
            entry["fix"] = FIXES[name].format(middle=f"{middle:g}" if middle is not None else "", high=f"{high:g}" if high is not None else "")
        found.append(entry)
    return found
