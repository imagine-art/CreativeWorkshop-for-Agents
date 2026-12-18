"""librosa provider: speaks provider-protocol@1 for musical beat, tempo, and pitch analysis."""
import json
import os
import sys
import tempfile

os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(tempfile.gettempdir(), "cw-numba-cache"))

import librosa
import numpy as np

PROVIDER = "librosa"


def analyze_beats(inp, s, out_dir):
    y, sr = librosa.load(inp, sr=None, mono=True)
    tempo, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    onsets = librosa.onset.onset_detect(y=y, sr=sr, units="time")
    bpm = float(np.asarray(tempo).reshape(-1)[0]) if np.asarray(tempo).size else 0.0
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
    y, sr = librosa.load(inp, sr=None, mono=True)
    tempos = librosa.feature.tempo(y=y, sr=sr)
    bpm = float(np.asarray(tempos).reshape(-1)[0]) if np.asarray(tempos).size else 0.0
    report = {"bpm": round(bpm, 2), "duration_sec": round(float(len(y) / sr), 3), "sample_rate": int(sr)}
    out = os.path.join(out_dir, "tempo.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"tempo": {"path": out, "format": "json", "props": {"bpm": report["bpm"]}}}


def analyze_pitch(inp, s, out_dir):
    fmin = float(s.get("min_hz", 65))
    fmax = float(s.get("max_hz", 2093))
    y, sr = librosa.load(inp, sr=None, mono=True)
    f0, voiced_flag, voiced_prob = librosa.pyin(y, fmin=fmin, fmax=fmax, sr=sr)
    times = librosa.times_like(f0, sr=sr)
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
        "frames": frames[:500],
    }
    out = os.path.join(out_dir, "pitch.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"pitch": {"path": out, "format": "json",
                      "props": {"median_hz": median_hz, "voiced_frames": len(voiced)}}}


HANDLERS = {
    "audio.analyze.beats": analyze_beats,
    "audio.analyze.tempo": analyze_tempo,
    "audio.analyze.pitch": analyze_pitch,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["audio"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": librosa.__version__,
            "bindings": [f"{k}@1" for k in HANDLERS]}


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
            resp = _error(rid, "provider.unsupported", f"librosa does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid audio file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
