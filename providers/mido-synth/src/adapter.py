"""Mido-synth provider: speaks provider-protocol@1 for polyphonic MIDI to WAV synthesis."""
import json
import math
import os
import sys
import wave

import mido
import numpy as np

PROVIDER = "mido-synth"

# (harmonics list of (mult, amp), attack_s, decay_s, sustain_level, release_s)
TIMBRES = {
    "piano":   ([(1, 1.0), (2, 0.42), (3, 0.18), (4, 0.08), (5, 0.04)], 0.006, 0.35, 0.28, 0.25),
    "organ":   ([(1, 1.0), (2, 0.65), (3, 0.45), (4, 0.35), (6, 0.15)], 0.015, 0.05, 0.90, 0.08),
    "guitar":  ([(1, 1.0), (2, 0.55), (3, 0.32), (4, 0.18), (5, 0.10)], 0.004, 0.28, 0.20, 0.18),
    "bass":    ([(1, 1.0), (2, 0.48), (3, 0.18), (4, 0.06)],            0.008, 0.22, 0.55, 0.15),
    "strings": ([(1, 1.0), (2, 0.50), (3, 0.33), (4, 0.22), (5, 0.14)], 0.120, 0.20, 0.80, 0.35),
    "brass":   ([(1, 1.0), (2, 0.72), (3, 0.48), (4, 0.30), (5, 0.18)], 0.045, 0.12, 0.78, 0.16),
    "synth":   ([(1, 1.0), (2, 0.50), (3, 0.33), (4, 0.25), (5, 0.20)], 0.010, 0.15, 0.70, 0.18),
    "pad":     ([(1, 1.0), (2, 0.30), (3, 0.15), (4, 0.08)],            0.220, 0.30, 0.75, 0.50),
}


def _program_to_timbre(program):
    if program <= 15:
        return "piano"
    if program <= 23:
        return "organ"
    if program <= 31:
        return "guitar"
    if program <= 39:
        return "bass"
    if program <= 55:
        return "strings"
    if program <= 79:
        return "brass"
    if program <= 87:
        return "synth"
    return "pad"


def _midi_note_to_hz(note, pitch_bend_semitones=0.0):
    return 440.0 * (2.0 ** (((note + pitch_bend_semitones) - 69.0) / 12.0))


def _parse_smf_notes(path, tempo_scale):
    try:
        mid = mido.MidiFile(path)
    except Exception as exc:
        raise ValueError(f"failed to parse MIDI file: {exc}") from exc

    merged = mido.merge_tracks(mid.tracks)
    ticks_per_beat = max(1, mid.ticks_per_beat)
    tempo = 500000  # 120 BPM default
    now = 0.0

    programs = {ch: 0 for ch in range(16)}
    volumes = {ch: 100 / 127.0 for ch in range(16)}
    pans = {ch: 0.5 for ch in range(16)}
    bends = {ch: 0.0 for ch in range(16)}
    sustain = {ch: False for ch in range(16)}
    active = {}      # (ch, note) -> dict
    sustained = {}   # (ch, note) -> dict
    notes = []

    for msg in merged:
        if msg.time > 0:
            now += mido.tick2second(msg.time, ticks_per_beat, tempo) / tempo_scale
        if msg.is_meta:
            if msg.type == "set_tempo":
                tempo = max(1000, msg.tempo)
            continue

        ch = getattr(msg, "channel", 0)
        if msg.type == "program_change":
            programs[ch] = msg.program
        elif msg.type == "pitchwheel":
            bends[ch] = (msg.pitch / 8192.0) * 2.0
        elif msg.type == "control_change":
            if msg.control == 7:
                volumes[ch] = msg.value / 127.0
            elif msg.control == 10:
                pans[ch] = msg.value / 127.0
            elif msg.control == 64:
                was_on = sustain[ch]
                sustain[ch] = msg.value >= 64
                if was_on and not sustain[ch]:
                    for key in [k for k in sustained if k[0] == ch]:
                        ev = sustained.pop(key)
                        ev["duration"] = max(0.03, now - ev["start"])
                        notes.append(ev)
        elif msg.type == "note_on" and msg.velocity > 0:
            key = (ch, msg.note)
            if key in active:
                prev = active.pop(key)
                prev["duration"] = max(0.03, now - prev["start"])
                notes.append(prev)
            active[key] = {
                "note": int(msg.note),
                "start": now,
                "velocity": msg.velocity / 127.0,
                "channel": ch,
                "program": programs[ch],
                "volume": volumes[ch],
                "pan": pans[ch],
                "bend": bends[ch],
            }
        elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
            key = (ch, msg.note)
            ev = active.pop(key, None)
            if ev is not None:
                if sustain[ch] and ch != 9:
                    sustained[key] = ev
                else:
                    ev["duration"] = max(0.03, now - ev["start"])
                    notes.append(ev)

    end_time = max(now, 0.25)
    for ev in list(active.values()) + list(sustained.values()):
        ev["duration"] = max(0.05, end_time - ev["start"])
        notes.append(ev)

    return notes, "midi"


def _parse_json_notes(path, tempo_scale):
    with open(path, encoding="utf-8-sig") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or not isinstance(data.get("notes"), list):
        raise ValueError("JSON MIDI score must be an object containing a 'notes' list")
    notes = []
    for item in data["notes"]:
        if not isinstance(item, dict) or "note" not in item:
            continue
        pitch = int(item["note"])
        if not (0 <= pitch <= 127):
            raise ValueError(f"MIDI note out of range 0..127: {pitch}")
        start = max(0.0, float(item.get("start", 0.0))) / tempo_scale
        dur = max(0.03, float(item.get("duration", 0.4))) / tempo_scale
        vel = float(item.get("velocity", 100))
        if vel > 1.0:
            vel = min(127.0, max(1.0, vel)) / 127.0
        notes.append({
            "note": pitch,
            "start": start,
            "duration": dur,
            "velocity": vel,
            "channel": int(item.get("channel", 0)) & 0x0F,
            "program": int(item.get("program", 0)) & 0x7F,
            "volume": float(item.get("volume", 0.85)),
            "pan": min(1.0, max(0.0, float(item.get("pan", 0.5)))),
            "bend": float(item.get("bend", 0.0)),
        })
    return notes, "json"


def _load_events(path, tempo_scale):
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head == b"MThd":
        return _parse_smf_notes(path, tempo_scale)
    return _parse_json_notes(path, tempo_scale)


def _adsr_envelope(n_hold, n_rel, sr, attack, decay, sustain):
    total = n_hold + n_rel
    env = np.zeros(total, dtype=np.float32)
    n_att = min(n_hold, max(1, int(attack * sr)))
    n_dec = min(max(0, n_hold - n_att), int(decay * sr))

    env[:n_att] = np.linspace(0.0, 1.0, n_att, endpoint=False, dtype=np.float32)
    if n_dec > 0:
        env[n_att:n_att + n_dec] = np.linspace(1.0, sustain, n_dec, endpoint=False, dtype=np.float32)
    if n_att + n_dec < n_hold:
        env[n_att + n_dec:n_hold] = sustain

    end_lvl = float(env[n_hold - 1]) if n_hold > 0 else sustain
    if n_rel > 0:
        env[n_hold:] = end_lvl * np.exp(-np.linspace(0.0, 5.0, n_rel, dtype=np.float32))
    return env


def _synth_percussion(note, sr, seed):
    rng = np.random.default_rng(seed)
    if note in (35, 36):  # Kick drum
        dur = 0.24
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        freq = 140.0 * np.exp(-t * 28.0) + 46.0
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        return np.sin(phase) * np.exp(-t * 14.0)
    if note in (38, 40):  # Snare drum
        dur = 0.22
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        body = np.sin(2.0 * np.pi * 185.0 * t) * np.exp(-t * 22.0) * 0.5
        noise = rng.standard_normal(len(t)).astype(np.float32) * np.exp(-t * 18.0) * 0.65
        return body + noise
    if note in (42, 44, 46):  # Hi-hat
        dur = 0.28 if note == 46 else 0.09
        t = np.arange(int(dur * sr), dtype=np.float32) / sr
        raw = rng.standard_normal(len(t)).astype(np.float32)
        hp = np.diff(raw, prepend=0.0)
        return hp * np.exp(-t * (10.0 if note == 46 else 42.0)) * 0.45
    # Generic tom / percussive hit
    dur = 0.20
    t = np.arange(int(dur * sr), dtype=np.float32) / sr
    base_hz = max(70.0, min(480.0, _midi_note_to_hz(note)))
    return np.sin(2.0 * np.pi * base_hz * t) * np.exp(-t * 18.0) * 0.7


def _apply_reverb(stereo, sr, wet):
    if wet <= 0.0:
        return stereo
    out = stereo.copy()
    delays_ms = ((29.7, 0.36), (37.1, 0.30), (43.3, 0.24), (53.9, 0.18))
    for idx, (ms, decay) in enumerate(delays_ms):
        shift = int(sr * ms / 1000.0)
        if shift <= 0 or shift >= len(stereo):
            continue
        ch_in = idx % 2
        ch_out = (idx + 1) % 2
        out[shift:, ch_out] += stereo[:-shift, ch_in] * (decay * wet)
    return out


def synthesize_midi(inp, settings, out_dir):
    if not inp or not os.path.isfile(inp):
        raise ValueError(f"input MIDI/score file not found: {inp}")

    s = settings or {}
    sr = s.get("sample_rate", 44100)
    if isinstance(sr, bool) or sr not in (22050, 44100, 48000):
        raise ValueError("sample_rate must be 22050, 44100, or 48000")

    gain = s.get("gain", 0.85)
    if isinstance(gain, bool) or not isinstance(gain, (int, float)) or not math.isfinite(float(gain)) or not (0.1 <= float(gain) <= 2.0):
        raise ValueError("gain must be a number between 0.1 and 2.0")
    gain = float(gain)

    instrument = str(s.get("instrument", "auto")).strip().lower()
    if instrument != "auto" and instrument not in TIMBRES:
        raise ValueError(f"instrument must be auto or one of {', '.join(TIMBRES)}; got {instrument!r}")

    tempo_scale = s.get("tempo_scale", 1.0)
    if isinstance(tempo_scale, bool) or not isinstance(tempo_scale, (int, float)) or not math.isfinite(float(tempo_scale)) or not (0.25 <= float(tempo_scale) <= 4.0):
        raise ValueError("tempo_scale must be a number between 0.25 and 4.0")
    tempo_scale = float(tempo_scale)

    reverb = s.get("reverb", 0.15)
    if isinstance(reverb, bool) or not isinstance(reverb, (int, float)) or not math.isfinite(float(reverb)) or not (0.0 <= float(reverb) <= 1.0):
        raise ValueError("reverb must be a number between 0.0 and 1.0")
    reverb = float(reverb)

    notes, src_kind = _load_events(inp, tempo_scale)
    if not notes:
        raise ValueError("MIDI input contains no playable note events")

    max_end = max(ev["start"] + ev["duration"] for ev in notes)
    tail_s = 0.65 if reverb > 0 else 0.45
    total_samples = max(sr // 4, int(math.ceil((max_end + tail_s) * sr)))
    buf = np.zeros((total_samples, 2), dtype=np.float32)

    for idx, ev in enumerate(notes):
        start_i = int(round(ev["start"] * sr))
        if start_i >= total_samples:
            continue
        amp = float(ev["velocity"]) * float(ev["volume"]) * 0.26
        pan = float(ev["pan"])
        l_gain = math.cos(pan * math.pi * 0.5)
        r_gain = math.sin(pan * math.pi * 0.5)

        if ev["channel"] == 9:
            sig = _synth_percussion(ev["note"], sr, seed=1000 + idx) * amp
        else:
            timbre_name = _program_to_timbre(ev["program"]) if instrument == "auto" else instrument
            harmonics, att, dec, sus, rel = TIMBRES[timbre_name]
            n_hold = max(1, int(round(ev["duration"] * sr)))
            n_rel = max(1, int(round(rel * sr)))
            n_tot = n_hold + n_rel
            t = np.arange(n_tot, dtype=np.float32) / sr
            f0 = _midi_note_to_hz(ev["note"], ev["bend"])
            wave_sum = np.zeros(n_tot, dtype=np.float32)
            nyquist = sr * 0.48
            norm = 0.0
            for mult, h_amp in harmonics:
                freq = f0 * mult
                if freq >= nyquist:
                    continue
                wave_sum += np.sin(2.0 * np.pi * freq * t) * h_amp
                norm += h_amp
            if norm > 0:
                wave_sum /= norm
            env = _adsr_envelope(n_hold, n_rel, sr, att, dec, sus)
            sig = wave_sum * env * amp

        end_i = min(total_samples, start_i + len(sig))
        seg = sig[:end_i - start_i]
        buf[start_i:end_i, 0] += seg * l_gain
        buf[start_i:end_i, 1] += seg * r_gain

    buf = _apply_reverb(buf, sr, reverb)
    buf = np.tanh(buf * gain)
    pcm = np.clip(np.round(buf * 32767.0), -32768, 32767).astype("<i2")

    out_path = os.path.join(out_dir, "synthesized.wav")
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    duration_s = round(total_samples / sr, 3)
    return {
        "audio": {
            "path": out_path,
            "format": "wav",
            "props": {
                "format": "wav",
                "source_kind": src_kind,
                "sample_rate": sr,
                "channels": 2,
                "duration": duration_s,
                "note_count": len(notes),
                "bytes": os.path.getsize(out_path),
            },
        }
    }


HANDLERS = {
    "audio.synthesize.midi": synthesize_midi,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    inputs = params["inputs"]
    chosen = inputs.get("midi") or inputs.get("score") or next(iter(inputs.values()))
    inp = chosen["path"]
    return {"outputs": HANDLERS[cap](inp, params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": getattr(mido, "__version__", "1.3.3"),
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
            resp = _error(rid, "provider.unsupported", f"mido-synth does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}",
                          "supply a valid Standard MIDI file (.mid) or JSON note sequence and check synthesis settings")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
