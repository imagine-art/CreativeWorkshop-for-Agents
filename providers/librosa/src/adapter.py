"""librosa provider: speaks provider-protocol@1 for musical beat, tempo, pitch and key analysis, for fitting music to a length, for loops and for matching two recordings."""
import json
import os
import subprocess
import sys
import tempfile
import warnings

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(sys.prefix, "numba-cache"))

import imageio_ffmpeg
import librosa
import numpy as np
import soundfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
import declip  # noqa: E402
import de_ess  # noqa: E402
import dynamic_range  # noqa: E402
import chords  # noqa: E402
import fit_music  # noqa: E402
import loop  # noqa: E402
import match_room  # noqa: E402
import melody_drums  # noqa: E402
import mic_sync  # noqa: E402
import mix_mics  # noqa: E402
import multicam  # noqa: E402
import segments  # noqa: E402

PROVIDER = "librosa"


class Stop(Exception):
    """The recording is fine but the settings cannot work with it."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _listen(sound):
    """One channel to listen to. Left and right can be mirror images of each other, and mixing those leaves
    next to nothing, so the louder one is used then."""
    y, sr = sound
    if y.ndim == 1 or not y.size:
        return y.reshape(-1), sr
    mix = y.mean(axis=0)
    levels = np.sqrt(np.mean(y ** 2, axis=1))
    if np.sqrt(np.mean(mix ** 2)) < 0.25 * levels.max():
        return y[int(levels.argmax())], sr
    return mix, sr


def _read(inp, out_dir):
    """All channels at their own rate. Formats libsndfile can't open, such as M4A, AAC and WMA, go through ffmpeg first."""
    try:
        return librosa.load(inp, sr=None, mono=False)
    except soundfile.LibsndfileError:
        pass
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        wav = os.path.join(work, "sound.wav")
        proc = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-nostdin", "-i", inp,
                               "-map", "0:a:0", "-c:a", "pcm_f32le", wav],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode or not os.path.isfile(wav):
            raise ValueError(f"no sound could be read from this file: {proc.stderr.strip()[-300:]}")
        return librosa.load(wav, sr=None, mono=False)


def _load(inp, out_dir):
    """The sound as mono at its own rate."""
    return _listen(_read(inp, out_dir))


HOP = 512           # samples between two measurements of how much the sound changes


def _for_rhythm(y, sr):
    """Above 48 kHz the measurements lie so close together that beat tracking finds only every second beat."""
    return (librosa.resample(y, orig_sr=sr, target_sr=48000), 48000) if sr > 48000 else (y, sr)


def _exact_tempo(onset_envelope, sr, bpm):
    """The tempo without the steps of a whole number of measurements between two beats, which lie 3 BPM apart at 128.

    Over many beats such a step hardly matters, so the envelope is compared with itself ever more beats later, for as
    long as it still matches. Music that changes its tempo stops matching early and keeps the estimate it has by then.
    """
    if not bpm > 0:
        return 0.0
    sound = onset_envelope - onset_envelope.mean()
    count = len(sound)
    alike = librosa.autocorrelate(sound) / np.arange(count, 0, -1)      # later comparisons have fewer pairs
    beat, beats, best = 60 * sr / HOP / bpm, 1, None
    while (beats + 1) * beat < count / 2:
        middle = round(beats * beat)
        low = max(1, middle - 1)
        near = alike[low:middle + 2]
        at = low + int(near.argmax())
        left, top, right = alike[at - 1:at + 2]
        if not (top > left and top >= right) or top < 0.5 * (best or 0) or top <= 0:
            break
        best = max(best or top, top)
        beat = (at + (left - right) / (2 * (left - 2 * top + right))) / beats
        beats *= 2
    return 60 * sr / HOP / beat


def analyze_beats(inp, s, out_dir):
    y, sr = _for_rhythm(*_load(inp, out_dir))
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    bpm = float(np.asarray(tempo).reshape(-1)[0]) if np.asarray(tempo).size else 0.0
    bpm = _exact_tempo(librosa.onset.onset_strength(y=y, sr=sr), sr, bpm)
    report = {
        "tempo_bpm": round(bpm, 2),
        "beats_sec": [round(float(t), 4) for t in beats],
        "onsets_sec": [round(float(t), 4) for t in onsets],
        "beat_count": int(len(beats)),
        "onset_count": int(len(onsets)),
    }
    out = os.path.join(out_dir, "beats.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"beats": {"path": out, "format": "json",
                      "props": {"tempo_bpm": report["tempo_bpm"], "beat_count": report["beat_count"]}}}


def analyze_tempo(inp, s, out_dir):
    sound, rate = _load(inp, out_dir)
    y, sr = _for_rhythm(sound, rate)
    onset_envelope = librosa.onset.onset_strength(y=y, sr=sr)
    # With no onsets librosa still returns its prior (about 120 BPM), so report 0 like beat tracking does.
    bpm = 0.0
    if onset_envelope.any():
        bpm = _exact_tempo(onset_envelope, sr, float(librosa.feature.tempo(onset_envelope=onset_envelope, sr=sr)[0]))
    report = {"bpm": round(bpm, 2), "duration_sec": round(float(len(sound) / rate), 3), "sample_rate": int(rate)}
    out = os.path.join(out_dir, "tempo.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"tempo": {"path": out, "format": "json", "props": {"bpm": report["bpm"]}}}


def analyze_pitch(inp, s, out_dir):
    fmin = float(s.get("min_hz", 65))
    fmax = float(s.get("max_hz", 2093))
    y, sr = _load(inp, out_dir)
    fmax = min(fmax, sr / 2)        # a recording holds nothing above half its sample rate
    semitones = 12 * np.log2(fmax / fmin)
    if semitones < 1 - 1e-12:
        raise Stop(f"the pitch range from {fmin:g} to {fmax:g} Hz is empty or narrower than a semitone",
                   f"choose a max_hz clearly above min_hz, and both below {sr / 2:g} Hz for this recording")
    # pyin needs one period of fmin to fit in a frame; 2048 is too short at 192 kHz.
    frame_length = max(2048, 2 ** int(np.ceil(np.log2(sr / fmin + 2))))
    # How many semitones a second the pitch may move. Between two frames it cannot cross more than the whole range.
    semitones = max(1, int(semitones))
    speed = min(35.92, semitones * sr / (12 * (frame_length // 4)))
    f0, voiced_flag, _ = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr, frame_length=frame_length,
                                      max_transition_rate=speed)
    times = librosa.times_like(f0, sr=sr, hop_length=frame_length // 4)
    voiced = [float(v) for v in f0 if np.isfinite(v)]
    median_hz = round(float(np.median(voiced)), 2) if voiced else None
    frames = [
        {"time_sec": round(float(t), 4),
         "f0_hz": round(float(v), 2) if np.isfinite(v) else None,
         "voiced": bool(vf)}
        for t, v, vf in zip(times, f0, voiced_flag)
    ]
    report = {
        "median_hz": median_hz,
        "voiced_frames": len(voiced),
        "total_frames": len(frames),
        "frames": frames,
    }
    out = os.path.join(out_dir, "pitch.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"pitch": {"path": out, "format": "json",
                      "props": {"median_hz": median_hz, "voiced_frames": len(voiced)}}}


# How often each of the 12 notes occurs in a key, from the tonic up (Albrecht and Shanahan, 2013). They name the
# key of real recordings more often than Krumhansl and Kessler's ratings, which favour the key a fifth higher.
MAJOR_PROFILE = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
MINOR_PROFILE = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])
# Spelled the way key signatures usually are: E flat major and F sharp minor, not D sharp major or G flat minor.
MAJOR_NAMES = ["C", "D\u266d", "D", "E\u266d", "E", "F", "F\u266f", "G", "A\u266d", "A", "B\u266d", "B"]
MINOR_NAMES = ["C", "C\u266f", "D", "E\u266d", "E", "F", "F\u266f", "G", "G\u266f", "A", "B\u266d", "B"]
KEY_RATE = 22050  # seven octaves of chroma from C1 fit below its Nyquist frequency


def _camelot(tonic, scale):
    """The DJ wheel: C major is 8B and A minor, its relative minor, is 8A; each fifth up adds one."""
    major_tonic = tonic if scale == "major" else (tonic + 3) % 12
    return f"{(7 * major_tonic + 7) % 12 + 1}{'B' if scale == 'major' else 'A'}"


def analyze_key(inp, s, out_dir):
    y, sr = _load(inp, out_dir)
    if not len(y) or float(np.max(np.abs(y))) < 1e-4:
        raise ValueError("no notes to analyse: the recording is silent")
    if len(y) < sr:
        raise ValueError(f"too short to tell the key: {len(y) / sr:.2f} s, it needs at least 1 second of music")
    if sr != KEY_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=KEY_RATE)
    # Drums carry no key and blur the notes. Separating them on the 36-bins-per-octave spectrum that chroma
    # needs anyway is several times faster than on a full Fourier spectrum.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # under 1.6 s the lowest octave's filters are padded, which is fine
        spectrum = np.abs(librosa.cqt(y, sr=KEY_RATE, fmin=librosa.note_to_hz("C1"), n_bins=7 * 36, bins_per_octave=36))
    harmonic, _ = librosa.decompose.hpss(spectrum)
    chroma = librosa.feature.chroma_cqt(C=harmonic, sr=KEY_RATE, bins_per_octave=36).mean(axis=1)
    if not chroma.any() or np.ptp(chroma) < 1e-6:
        raise ValueError("no notes to analyse: the recording has no clear pitch")
    scores = []
    for scale, profile, names in (("major", MAJOR_PROFILE, MAJOR_NAMES), ("minor", MINOR_PROFILE, MINOR_NAMES)):
        for tonic in range(12):
            r = float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1])
            scores.append({"name": f"{names[tonic]} {scale}", "key": names[tonic], "scale": scale,
                           "camelot": _camelot(tonic, scale), "score": round(r, 3)})
    scores.sort(key=lambda k: -k["score"])  # stable: equal scores keep major before minor, C upwards
    best = scores[0]
    report = {
        "key": best["key"],
        "scale": best["scale"],
        "name": best["name"],
        "camelot": best["camelot"],
        "confidence": round(max(0.0, best["score"]), 3),
        "scores": [{k: v for k, v in entry.items() if k in ("name", "camelot", "score")} for entry in scores],
        "duration_sec": round(float(len(y) / KEY_RATE), 3),
        "sample_rate": int(sr),
    }
    out = os.path.join(out_dir, "key.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"key": {"path": out, "format": "json",
                    "props": {"name": report["name"], "camelot": report["camelot"],
                              "confidence": report["confidence"]}}}


def analyze_dynamic_range(inp, s, out_dir):
    if float(s.get("hop_sec", 1.0)) > float(s.get("window_sec", 3.0)):
        raise Stop(
            f"hop_sec ({s.get('hop_sec')}) cannot be larger than window_sec ({s.get('window_sec')})",
            "set hop_sec to at most window_sec",
        )
    y, sr = _read(inp, out_dir)
    return dynamic_range.analyze(y, sr, s, out_dir)


def analyze_chords(inp, s, out_dir):
    y, sr = _load(inp, out_dir)
    if not len(y) or float(np.max(np.abs(y))) < 1e-4:
        raise ValueError("no chords to find: the recording is silent")
    if len(y) < sr:
        raise ValueError(f"too short to find chords: {len(y) / sr:.2f} s, it needs at least 1 second of music")
    if sr != KEY_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=KEY_RATE)
    return chords.write(y, KEY_RATE, bool(s.get("sevenths", False)), float(s.get("shortest", 0.5)), out_dir)


def separate_melody_drums(inp, s, out_dir):
    y, sr = _read(inp, out_dir)
    return melody_drums.write(np.atleast_2d(y), sr, float(s.get("strictness", 1)), str(s.get("format", "wav")), out_dir)


def restore_declip(inp, s, out_dir):
    y, sr = _read(inp, out_dir)
    return declip.declip(np.atleast_2d(y), sr, s, out_dir)



def analyze_segments(inp, s, out_dir):
    y, sr = _load(inp, out_dir)
    return segments.analyze(y, sr, s, out_dir)

def match_room_sound(inputs, s, out_dir):
    return match_room.deliver(inputs, s or {}, out_dir, _read)


HANDLERS = {
    "audio.analyze.beats": analyze_beats,
    "audio.analyze.tempo": analyze_tempo,
    "audio.analyze.pitch": analyze_pitch,
    "audio.analyze.key": analyze_key,
    "audio.analyze.segments": analyze_segments,
    "audio.analyze.dynamic-range": analyze_dynamic_range,
    "audio.analyze.chords": analyze_chords,
    "audio.edit.fit-length": fit_music.fit,
    "audio.restore.declip": restore_declip,
    "audio.edit.loop": loop.make,
    "audio.restore.de-ess": de_ess.soften,
    "audio.separate.melody-drums": separate_melody_drums,
}
RECORDINGS_HANDLERS = {"audio.mix.microphones": mix_mics.mix}
VIDEO_HANDLERS = {"video.audio.sync": mic_sync.sync}
ARCHIVE_HANDLERS = {"video.timeline.multicam": multicam.invoke, "audio.mix.match-room": match_room_sound}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap in ARCHIVE_HANDLERS:
        return {"outputs": ARCHIVE_HANDLERS[cap](params["inputs"], params["settings"], params["output_dir"])}
    if cap in RECORDINGS_HANDLERS:
        return {"outputs": RECORDINGS_HANDLERS[cap](params["inputs"]["recordings"]["path"], params["settings"], params["output_dir"])}
    if cap in VIDEO_HANDLERS:
        inputs = params["inputs"]
        return {"outputs": VIDEO_HANDLERS[cap](inputs["video"]["path"], inputs["audio"]["path"],
                                               params["settings"], params["output_dir"])}
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["audio"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": librosa.__version__,
            "bindings": [f"{k}@1" for k in (*HANDLERS, *RECORDINGS_HANDLERS, *VIDEO_HANDLERS, *ARCHIVE_HANDLERS)]}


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
        except (mic_sync.Stop, fit_music.Stop, declip.Stop, match_room.Stop) as exc:
            resp = _error(rid, exc.code, str(exc), exc.fix)
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"librosa does not implement {exc}", "check machine.yaml bindings")
        except Stop as exc:
            resp = _error(rid, "setting.invalid", str(exc), exc.fix)
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid audio file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
