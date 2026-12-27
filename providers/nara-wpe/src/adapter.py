"""nara_wpe provider: speaks provider-protocol@1 and reduces room echo with weighted prediction error."""
import json
import os
import re
import subprocess
import sys
import tempfile

import imageio_ffmpeg
import numpy as np
from nara_wpe.utils import istft, stft
from nara_wpe.wpe import wpe_v8

PROVIDER, VERSION = "nara-wpe", "0.0.11"
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
WINDOW, DELAY = 0.032, 0.04     # seconds. The first echoes belong to the voice, so only what comes after the delay is taken out
SECTION, FADE = 30, 2           # seconds. The echo is learned per section, so an hour does not have to fit in memory


class Stop(Exception):
    """The recording cannot be cleaned; say why and what to do."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def dereverb(path, settings, out_dir):
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        raw, cleaned = os.path.join(work, "sound.raw"), os.path.join(work, "cleaned.raw")
        rate, channels = _decode(path, raw)
        sound = np.memmap(raw, "<f4", "r").reshape(-1, channels)
        # Most stereo voice recordings hold one microphone twice, and a copy tells nothing more about the room.
        step = SECTION * rate
        copies = all((sound[i:i + step] == sound[i:i + step, :1]).all() for i in range(0, len(sound), step))
        source = sound[:, :1] if copies else sound
        peak = 0.0
        with open(cleaned, "wb") as f:
            for part in _sections(source, rate, settings["tail_seconds"]):
                part = np.repeat(part, channels, 1) if copies else part
                peak = max(peak, float(np.abs(part).max()))
                f.write(part.astype("<f4").tobytes())
        length = len(sound)
        del source, sound                                   # Windows cannot delete a file that is still mapped
        staged = os.path.join(work, "audio.wav")
        _ffmpeg("-f", "f32le", "-ar", str(rate), "-ac", str(channels), "-i", cleaned, "-i", path, "-map", "0:a",
                "-map_metadata", "1", "-c:a", "pcm_f32le" if peak > 1 else "pcm_s24le", "-rf64", "auto", staged)
        out = os.path.join(out_dir, "audio.wav")
        os.replace(staged, out)
    return {"audio": {"path": out, "format": "wav", "props": {
        "duration": round(length / rate, 3), "sample_rate": rate, "channels": channels, "format": "wav"}}}


def _decode(path, raw):
    report = subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-i", path], capture_output=True, text=True,
                            encoding="utf-8", errors="replace").stderr
    found = re.search(r"Stream #0:\d+.*?: Audio: .*?, (\d+) Hz", report)
    if not found:
        raise Stop("audio.no-sound", "no sound could be read from this file", "choose a sound file, or export it again")
    try:
        _ffmpeg("-xerror", "-i", path, "-map", "0:a:0", "-f", "f32le", raw)
        one = subprocess.run([FFMPEG, "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0", "-af", "atrim=end_sample=1",
                              "-f", "f32le", "-"], capture_output=True, check=True).stdout
    except (RuntimeError, subprocess.CalledProcessError) as exc:
        raise Stop("audio.unreadable", f"the sound could not be read: {exc}", "export or download it again") from None
    if not one or not os.path.getsize(raw):
        raise Stop("audio.empty", "this recording has no sound in it", "choose another file")
    return int(found.group(1)), len(one) // 4


def _sections(sound, rate, tail):
    """Clean overlapping sections and fade from one into the next, so that no seam can be heard."""
    step, fade, held = SECTION * rate, FADE * rate, None
    for start in range(0, len(sound), step):
        last = start + step + fade >= len(sound)            # a short rest joins the section before it
        part = _clean(np.asarray(sound[start:] if last else sound[start:start + step + fade], float), rate, tail)
        if held is not None:
            ramp = np.linspace(0, 1, len(held))[:, None]
            part[:len(held)] = held * (1 - ramp) + part[:len(held)] * ramp
        if last:
            yield part
            return
        held = part[step:]
        yield part[:step]


def _clean(sound, rate, tail):
    if not sound.any():
        return sound
    size = 2 ** round(np.log2(WINDOW * rate))
    shift = size // 4
    taps = max(1, round(tail * rate / shift / sound.shape[1]))      # the microphones share the work
    delay = max(1, round(DELAY * rate / shift))
    spectrum = stft(sound.T, size, shift).transpose(2, 0, 1)        # frequency, channel, time
    # A clip shorter than the filter has nothing to learn from.
    if spectrum.shape[-1] <= 2 * taps * sound.shape[1] + delay:
        return sound
    cleaned = wpe_v8(spectrum, taps=taps, delay=delay, iterations=3, statistics_mode="full")
    result = istft(cleaned.transpose(1, 2, 0), size, shift)[:, :len(sound)].T
    if len(result) != len(sound) or not np.isfinite(result).all():
        raise RuntimeError("the echo could not be separated from the sound")
    return result


def _ffmpeg(*args):
    done = subprocess.run([FFMPEG, "-v", "error", "-y", "-nostdin", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if done.returncode:
        raise RuntimeError((done.stderr.strip().splitlines() or ["unknown error"])[-1])


HANDLERS = {"audio.restore.dereverb": dereverb}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise Stop("provider.unsupported", f"nara_wpe does not implement {capability}", "check machine.yaml bindings")
    return {"outputs": HANDLERS[capability](params["inputs"]["audio"]["path"], params["settings"], params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request_id = None
        try:
            request = json.loads(line)
            request_id = request.get("id")
            method = METHODS.get(request.get("method"))
            if method is None:
                reply = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                reply = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except Stop as exc:
            reply = _error(request_id, exc.code, str(exc), exc.fix)
        except Exception as exc:
            reply = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a sound file")
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
