"""Basic Pitch provider: speaks provider-protocol@1 and writes down the notes played in a recording."""
import json
import logging
import os
import subprocess
import sys
import tempfile
import warnings

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(sys.prefix, "numba-cache"))

import imageio_ffmpeg
import numpy as np
import soundfile
import soxr

logging.disable(logging.WARNING)        # it warns about each network library that is not here, and we need only one
from basic_pitch import ICASSP_2022_MODEL_PATH, inference, note_creation  # noqa: E402
from basic_pitch.constants import AUDIO_SAMPLE_RATE, FFT_HOP  # noqa: E402
logging.disable(logging.NOTSET)

PROVIDER = "basic-pitch"
VERSION = "0.4.0"
LOWEST, HIGHEST = 21, 108               # the piano's 88 keys, which are all the network knows
SILENCE = 1e-4                          # -80 dBFS. The network evens out levels, so it hears notes in fainter hiss
NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


class Stop(Exception):
    """The recording is fine but the settings cannot work with it."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _keys(min_hz, max_hz):
    """The lowest and highest piano key inside the range. People write 293.66 for 293.665, so 5% of a step is forgiven."""
    low, high = (69 + 12 * np.log2(hz / 440) for hz in (min_hz, max_hz))
    return max(LOWEST, int(np.ceil(low - 0.05))), min(HIGHEST, int(np.floor(high + 0.05)))


def _hz(key):
    return 440 * 2 ** ((key - 69) / 12)


def _sound(path, work):
    """One channel at the rate the network was trained on. Left and right can be mirror images of each other, and
    mixing those leaves next to nothing, so the louder one is used then."""
    wav = os.path.join(work, "decoded.wav")
    proc = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", path, "-map", "0:a:0",
                           "-c:a", "pcm_f32le", "-rf64", "auto", wav],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if proc.returncode or not os.path.isfile(wav):
        raise ValueError(f"no sound could be read from this file: {proc.stderr.strip()[-300:]}")
    channels, rate = soundfile.read(wav, dtype="float32", always_2d=True)
    if not len(channels):
        return np.zeros(0, dtype=np.float32)
    sound = channels.mean(axis=1)
    levels = np.sqrt(np.mean(channels ** 2, axis=0))
    if np.sqrt(np.mean(sound ** 2)) < 0.25 * levels.max():
        sound = channels[:, int(levels.argmax())]
    return soxr.resample(sound, rate, AUDIO_SAMPLE_RATE)


def _notes(sound, s, work):
    """(start, end, MIDI note, strength from 0 to 1) of every note, in seconds."""
    lowest, highest = _keys(s["min_hz"], s["max_hz"])
    if lowest > highest:
        raise Stop(f"there is no note between {s['min_hz']:g} and {s['max_hz']:g} Hz", "raise max_hz or lower min_hz")
    if not sound.size or np.abs(sound).max() < SILENCE:
        return []
    wav = os.path.join(work, "sound.wav")
    # Basic Pitch drops the last 0.7% of what it heard, two seconds of a five-minute song. Silence at the end goes instead.
    padded = np.pad(sound, (0, len(sound) // 100 + FFT_HOP))
    soundfile.write(wav, padded, AUDIO_SAMPLE_RATE, subtype="FLOAT")
    heard = inference.run_inference(wav, ICASSP_2022_MODEL_PATH)
    if len(heard["note"]) < 3:          # a few hundredths of a second: too short to hold a note
        return []
    unsure = 1 - s["sensitivity"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # a steady sound has no changes to scale by
        found = note_creation.output_to_notes_polyphonic(
            heard["note"], heard["onset"], onset_thresh=unsure, frame_thresh=0.6 * unsure, infer_onsets=True,
            min_note_len=int(np.round(s["shortest_note"] * AUDIO_SAMPLE_RATE / FFT_HOP)),
            min_freq=_hz(lowest), max_freq=_hz(highest + 1))      # it leaves out the last
    times = note_creation.model_frames_to_time(len(heard["note"]))
    length = len(sound) / AUDIO_SAMPLE_RATE
    return sorted((float(times[start]), min(length, float(times[end])), int(note), float(strength))
                  for start, end, note, strength in found if times[start] < length)


def transcribe_notes(inp, s, out_dir):
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        sound = _sound(inp, work)
        found = _notes(sound, s, work)
    report = {
        "duration_sec": round(len(sound) / AUDIO_SAMPLE_RATE, 3),
        "note_count": len(found),
        "notes": [{"note": note, "name": f"{NAMES[note % 12]}{note // 12 - 1}", "start": round(start, 3),
                   "duration": round(end - start, 3), "velocity": min(127, max(1, round(127 * strength)))}
                  for start, end, note, strength in found],
    }
    out = os.path.join(out_dir, "notes.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    props = {"note_count": len(found)}
    if not found:
        props["warnings"] = ["No notes were found. If there is music in this recording, raise sensitivity, lower "
                             "shortest_note or widen the range between min_hz and max_hz."]
    return {"notes": {"path": out, "format": "json", "props": props}}


HANDLERS = {"audio.transcribe.notes": transcribe_notes}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["audio"]["path"], params["settings"], params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{k}@1" for k in HANDLERS]}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"{PROVIDER} does not implement {exc}", "check machine.yaml bindings")
        except Stop as exc:
            resp = _error(rid, "setting.invalid", str(exc), exc.fix)
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid audio file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
