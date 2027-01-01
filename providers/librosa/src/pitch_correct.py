"""Scale-aware vocal and melody pitch correction with formant and vibrato preservation."""
import json
import os
import warnings

import librosa
import numpy as np
import soundfile
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, filtfilt


class Stop(Exception):
    """Input or setting problem with an actionable fix."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code = code
        self.fix = fix


# Albrecht and Shanahan (2013) key profiles, matching audio.analyze.key
_MAJOR_PROFILE = np.array([0.238, 0.006, 0.111, 0.006, 0.137, 0.094, 0.016, 0.214, 0.009, 0.080, 0.008, 0.081])
_MINOR_PROFILE = np.array([0.220, 0.006, 0.104, 0.123, 0.019, 0.103, 0.012, 0.214, 0.062, 0.022, 0.061, 0.052])
_NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_KEY_RATE = 22050

_NOTE_TO_PC = {
    "c": 0, "b#": 0,
    "c#": 1, "db": 1,
    "d": 2,
    "d#": 3, "eb": 3,
    "e": 4, "fb": 4,
    "f": 5, "e#": 5,
    "f#": 6, "gb": 6,
    "g": 7,
    "g#": 8, "ab": 8,
    "a": 9,
    "a#": 10, "bb": 10,
    "b": 11, "cb": 11,
}

_SCALE_INTERVALS = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "chromatic": tuple(range(12)),
    "pentatonic-major": (0, 2, 4, 7, 9),
    "pentatonic-minor": (0, 3, 5, 7, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
    "mixolydian": (0, 2, 4, 5, 7, 9, 10),
    "harmonic-minor": (0, 2, 3, 5, 7, 8, 11),
    "blues": (0, 3, 5, 6, 7, 10),
}

_MAX_SHIFT_SEMITONES = 6.0


def _parse_note(token):
    cleaned = token.strip().replace("♯", "#").replace("♭", "b").lower()
    if cleaned not in _NOTE_TO_PC:
        raise Stop(
            "setting.invalid",
            f"unrecognized musical note {token!r}",
            "use standard note names such as C, C#, Db, D, Eb, E, F, F#, G, Ab, A, Bb, or B",
        )
    return _NOTE_TO_PC[cleaned]


def _parse_custom_notes(notes_str):
    raw = [tok.strip() for tok in str(notes_str or "").split(",") if tok.strip()]
    if not raw:
        raise Stop(
            "setting.invalid",
            "scale is set to 'custom' but no notes were provided",
            "pass a comma-separated list of pitch classes in notes, such as 'C,D,E,G,A'",
        )
    pcs = sorted({_parse_note(tok) for tok in raw})
    return pcs


def _listen_mono(y):
    """Collapse multi-channel audio to mono, avoiding out-of-phase cancellation."""
    if y.ndim == 1 or not y.size:
        return y.reshape(-1)
    mix = y.mean(axis=0)
    levels = np.sqrt(np.mean(y ** 2, axis=1))
    if levels.max() > 0 and np.sqrt(np.mean(mix ** 2)) < 0.25 * levels.max():
        return y[int(levels.argmax())]
    return mix


def _estimate_key(mono, sr, voiced_midi):
    """Estimate (tonic_pc, mode, confidence) using chroma CQT or voiced pitch histogram."""
    if len(mono) >= sr and float(np.max(np.abs(mono))) >= 1e-4:
        y_k = mono if sr == _KEY_RATE else librosa.resample(mono, orig_sr=sr, target_sr=_KEY_RATE)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            spec = np.abs(
                librosa.cqt(y_k, sr=_KEY_RATE, fmin=librosa.note_to_hz("C1"), n_bins=7 * 36, bins_per_octave=36)
            )
        harmonic, _ = librosa.decompose.hpss(spec)
        chroma = librosa.feature.chroma_cqt(C=harmonic, sr=_KEY_RATE, bins_per_octave=36).mean(axis=1)
        if chroma.any() and np.ptp(chroma) >= 1e-6:
            best = None
            for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
                for tonic in range(12):
                    r = float(np.corrcoef(chroma, np.roll(profile, tonic))[0, 1])
                    if np.isfinite(r) and (best is None or r > best[2]):
                        best = (tonic, mode, r)
            if best is not None and best[2] >= 0.25:
                return best[0], best[1], round(max(0.0, best[2]), 3)

    # Fallback for short recordings or pure tones: pitch-class histogram of voiced frames
    if voiced_midi.size > 0:
        hist = np.zeros(12, dtype=np.float64)
        for m in voiced_midi:
            hist[int(np.rint(m)) % 12] += 1.0
        if np.ptp(hist) > 0:
            best = None
            for mode, profile in (("major", _MAJOR_PROFILE), ("minor", _MINOR_PROFILE)):
                for tonic in range(12):
                    r = float(np.corrcoef(hist, np.roll(profile, tonic))[0, 1])
                    if np.isfinite(r) and (best is None or r > best[2]):
                        best = (tonic, mode, r)
            if best is not None and best[2] >= 0.25:
                return best[0], best[1], round(max(0.0, best[2]), 3)

    return 0, "chromatic", 0.0


def _resolve_scale(key_setting, scale_setting, notes_setting, mono, sr, voiced_midi, warns):
    """Return (scale_pcs, key_name, scale_name, auto_detected, key_confidence)."""
    scale_req = str(scale_setting or "auto").strip().lower()
    key_req = str(key_setting or "auto").strip()

    if scale_req == "custom":
        pcs = _parse_custom_notes(notes_setting)
        names = [_NOTE_NAMES_SHARP[p] for p in pcs]
        return pcs, names[0], "custom", False, None

    if scale_req != "auto" and scale_req not in _SCALE_INTERVALS:
        raise Stop(
            "setting.invalid",
            f"unsupported scale {scale_req!r}",
            "choose auto, major, minor, chromatic, pentatonic-major, pentatonic-minor, dorian, mixolydian, harmonic-minor, blues, or custom",
        )

    if scale_req == "chromatic":
        return list(range(12)), "C", "chromatic", False, None

    if key_req.lower() == "auto":
        tonic, detected_mode, conf = _estimate_key(mono, sr, voiced_midi)
        if scale_req == "auto":
            if detected_mode == "chromatic":
                warns.append("key could not be confidently detected; falling back to chromatic scale")
                return list(range(12)), "C", "chromatic", True, 0.0
            mode = detected_mode
        else:
            mode = scale_req
            if detected_mode == "chromatic":
                warns.append("key could not be confidently detected; using C as tonic")
                tonic = 0
        pcs = sorted((tonic + iv) % 12 for iv in _SCALE_INTERVALS[mode])
        return pcs, _NOTE_NAMES_SHARP[tonic], mode, True, conf

    tonic = _parse_note(key_req)
    if scale_req == "auto":
        # Pick major vs minor for the user's chosen tonic
        _, detected_mode, conf = _estimate_key(mono, sr, voiced_midi)
        mode = detected_mode if detected_mode in ("major", "minor") else "major"
        pcs = sorted((tonic + iv) % 12 for iv in _SCALE_INTERVALS[mode])
        return pcs, _NOTE_NAMES_SHARP[tonic], mode, False, conf

    pcs = sorted((tonic + iv) % 12 for iv in _SCALE_INTERVALS[scale_req])
    return pcs, _NOTE_NAMES_SHARP[tonic], scale_req, False, None


def _nearest_scale_midi(midi_values, scale_pcs):
    """Snap continuous MIDI note values to the nearest pitch in scale_pcs with light hysteresis."""
    pcs = np.asarray(scale_pcs, dtype=np.float64)
    # Build candidate offsets spanning +/- 1 octave around the floor octave
    candidates = np.concatenate([pcs - 12.0, pcs, pcs + 12.0])
    out = np.empty_like(midi_values, dtype=np.float64)
    prev_target = None
    hysteresis = 0.08  # 8 cents preference for staying on the previous scale note at exact midpoints
    for idx, m in enumerate(midi_values):
        octave_base = np.floor(m / 12.0) * 12.0
        cands = octave_base + candidates
        dists = np.abs(cands - m)
        best_i = int(np.argmin(dists))
        target = float(cands[best_i])
        if prev_target is not None and abs(prev_target - m) <= dists[best_i] + hysteresis:
            target = prev_target
        out[idx] = target
        prev_target = target
    return out


def _find_voiced_segments(voiced_mask):
    """Return list of (start_idx, end_idx) half-open intervals where voiced_mask is True."""
    segments = []
    n = len(voiced_mask)
    i = 0
    while i < n:
        if voiced_mask[i]:
            j = i + 1
            while j < n and voiced_mask[j]:
                j += 1
            segments.append((i, j))
            i = j
        else:
            i += 1
    return segments


def _lowpass_pitch(midi_seg, frame_rate, cutoff_hz=3.0):
    """Extract the slow pitch trajectory (below cutoff_hz) to preserve 4-8 Hz vibrato."""
    n = len(midi_seg)
    if n < 9 or frame_rate <= 2.0 * cutoff_hz + 1.0:
        return midi_seg.copy()
    nyq = 0.5 * frame_rate
    wn = min(0.95, max(0.01, cutoff_hz / nyq))
    b, a = butter(2, wn, btype="low")
    padlen = min(3 * max(len(a), len(b)), n - 1)
    if padlen < 1:
        return midi_seg.copy()
    return filtfilt(b, a, midi_seg, padlen=padlen)


def _compute_shift_curve(f0, voiced_mask, scale_pcs, strength, retune_speed, preserve_vibrato, frame_rate, duration_sec):
    """Compute per-frame pitch shift in semitones and per-segment summary statistics."""
    n_frames = len(f0)
    shift_semi = np.zeros(n_frames, dtype=np.float64)
    target_midi_full = np.full(n_frames, np.nan, dtype=np.float64)
    segments_info = []
    scale_factor = float(strength) / 100.0
    # Map retune_speed [0..100] -> Gaussian smoothing sigma in seconds [0.0 .. 0.14]
    smooth_sec = (float(retune_speed) / 100.0) ** 1.4 * 0.14
    smooth_frames = smooth_sec * frame_rate

    for start, end in _find_voiced_segments(voiced_mask):
        seg_f0 = f0[start:end]
        seg_midi = 69.0 + 12.0 * np.log2(seg_f0 / 440.0)
        if preserve_vibrato and (end - start) >= max(9, int(round(0.22 * frame_rate))):
            base_midi = _lowpass_pitch(seg_midi, frame_rate, cutoff_hz=3.0)
        else:
            base_midi = seg_midi

        target_midi = _nearest_scale_midi(base_midi, scale_pcs)
        raw_shift = (target_midi - base_midi) * scale_factor
        raw_shift = np.clip(raw_shift, -_MAX_SHIFT_SEMITONES, _MAX_SHIFT_SEMITONES)

        if smooth_frames >= 0.4 and (end - start) >= 3:
            smoothed = gaussian_filter1d(raw_shift, sigma=smooth_frames, mode="nearest")
        else:
            smoothed = raw_shift

        # Gentle cosine taper at segment edges (~15 ms) so wet/dry transitions are click-free
        taper = min((end - start) // 4, max(1, int(round(0.015 * frame_rate))))
        if taper >= 2:
            ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(taper) / taper))
            smoothed = smoothed.copy()
            smoothed[:taper] *= ramp
            smoothed[-taper:] *= ramp[::-1]

        shift_semi[start:end] = smoothed
        target_midi_full[start:end] = target_midi

        # Summarize segment
        cents = smoothed * 100.0
        med_target = int(np.rint(np.median(target_midi)))
        note_label = f"{_NOTE_NAMES_SHARP[med_target % 12]}{med_target // 12 - 1}"
        seg_start = round(min(start / frame_rate, duration_sec), 3)
        seg_end = round(min(end / frame_rate, duration_sec), 3)
        segments_info.append({
            "start_sec": seg_start,
            "end_sec": seg_end,
            "duration_sec": round(max(0.0, seg_end - seg_start), 3),
            "target_note": note_label,
            "avg_correction_cents": round(float(np.mean(cents)), 1),
            "max_correction_cents": round(float(np.max(np.abs(cents))), 1),
        })

    return shift_semi, target_midi_full, segments_info


def _detect_input_warnings(mono, sr, voiced_mask, hop_length, warns):
    """Warn on noisy or polyphonic/chordal recordings where monophonic pitch correction degrades."""
    if not np.any(voiced_mask):
        return
    flatness = librosa.feature.spectral_flatness(y=mono, hop_length=hop_length)[0]
    m = min(len(flatness), len(voiced_mask))
    v_flat = flatness[:m][voiced_mask[:m]]
    if v_flat.size > 0 and float(np.median(v_flat)) > 0.12:
        warns.append("elevated background noise detected in voiced segments; pitch tracking may be less accurate")

    # Polyphony heuristic: check how much chroma energy sits outside the dominant pitch class per frame
    if len(mono) >= max(2048, sr // 4):
        chroma = librosa.feature.chroma_stft(y=mono, sr=sr, hop_length=hop_length)
        mc = min(chroma.shape[1], len(voiced_mask))
        v_chroma = chroma[:, :mc][:, voiced_mask[:mc]]
        if v_chroma.size > 0:
            col_sum = np.sum(v_chroma, axis=0)
            valid = col_sum > 1e-6
            if np.any(valid):
                norm = v_chroma[:, valid] / col_sum[valid]
                # Sort descending per frame; monophonic tone concentrates energy in 1 pitch class (+ slight 5th/3rd bleed)
                s = np.sort(norm, axis=0)[::-1]
                # Strong 2nd and 3rd distinct pitch classes indicate chords/polyphony
                multi_note = (s[1] > 0.15) & (s[2] > 0.10)
                if float(np.mean(multi_note)) > 0.30:
                    warns.append("input appears polyphonic or chordal; pitch correction works best on solo vocals or monophonic melodies")


def _shift_channel_pv(y, sr, ratio_per_frame, voiced_frame_mask, n_fft, hop_length, preserve_formants):
    """Time-varying phase-vocoder pitch shift with optional formant envelope preservation and dry bypass on unvoiced regions."""
    n_samples = len(y)
    if not np.any(voiced_frame_mask) or np.all(np.abs(ratio_per_frame - 1.0) < 1e-4):
        return y.astype(np.float32, copy=True)

    S = librosa.stft(y, n_fft=n_fft, hop_length=hop_length, window="hann")
    n_bins, n_frames = S.shape
    mag = np.abs(S)
    ang = np.angle(S)

    bin_freq = 2.0 * np.pi * np.arange(n_bins, dtype=np.float64) * hop_length / n_fft
    dphi = np.zeros_like(ang, dtype=np.float64)
    dphi[:, 1:] = ang[:, 1:] - ang[:, :-1] - bin_freq[:, None]
    dphi[:, 1:] = (dphi[:, 1:] + np.pi) % (2.0 * np.pi) - np.pi
    true_freq = bin_freq[:, None] + dphi

    if len(ratio_per_frame) != n_frames:
        x_old = np.linspace(0.0, 1.0, len(ratio_per_frame))
        x_new = np.linspace(0.0, 1.0, n_frames)
        ratios = np.interp(x_new, x_old, ratio_per_frame)
    else:
        ratios = np.asarray(ratio_per_frame, dtype=np.float64)

    syn_mag = np.zeros_like(mag, dtype=np.float64)
    syn_freq = np.zeros_like(true_freq, dtype=np.float64)
    bins = np.arange(n_bins, dtype=np.float64)

    # Backward mapping avoids spectral holes when shifting up and double-counting when shifting down
    for i in range(n_frames):
        r = ratios[i]
        if abs(r - 1.0) < 1e-4:
            syn_mag[:, i] = mag[:, i]
            syn_freq[:, i] = true_freq[:, i]
            continue
        src = bins / r
        valid = src < (n_bins - 1)
        src_v = src[valid]
        lo = np.floor(src_v).astype(np.int64)
        frac = src_v - lo
        syn_mag[valid, i] = (1.0 - frac) * mag[lo, i] + frac * mag[lo + 1, i]
        nearest = np.rint(src_v).astype(np.int64)
        syn_freq[valid, i] = true_freq[nearest, i] * r
        syn_freq[~valid, i] = bin_freq[~valid]

    if preserve_formants:
        eps = 1e-7
        sigma = max(2.0, 240.0 * n_fft / float(sr))  # ~240 Hz spectral envelope bandwidth
        active = np.abs(ratios - 1.0) >= 1e-4
        if np.any(active):
            log_orig = np.log(mag[:, active] + eps)
            log_syn = np.log(syn_mag[:, active] + eps)
            env_orig = gaussian_filter1d(log_orig, sigma=sigma, axis=0)
            env_syn = gaussian_filter1d(log_syn, sigma=sigma, axis=0)
            gain = np.exp(np.clip(env_orig - env_syn, np.log(0.25), np.log(4.0)))
            syn_mag[:, active] *= gain

    syn_ang = np.zeros_like(ang, dtype=np.float64)
    syn_ang[:, 0] = ang[:, 0]
    for i in range(1, n_frames):
        if abs(ratios[i] - 1.0) < 1e-4 and abs(ratios[i - 1] - 1.0) < 1e-4:
            syn_ang[:, i] = ang[:, i]
        else:
            syn_ang[:, i] = syn_ang[:, i - 1] + syn_freq[:, i]

    S_out = syn_mag * np.exp(1j * syn_ang)
    wet = librosa.istft(S_out, hop_length=hop_length, n_fft=n_fft, window="hann", length=n_samples)

    # Blend wet only on voiced regions; unvoiced and silent regions stay bit-exact dry
    sample_mask = np.interp(
        np.linspace(0.0, 1.0, n_samples),
        np.linspace(0.0, 1.0, len(voiced_frame_mask)),
        voiced_frame_mask.astype(np.float64),
    )
    ramp_samples = max(1, int(round(0.008 * sr)))
    if ramp_samples > 1 and n_samples > ramp_samples * 2:
        sample_mask = gaussian_filter1d(sample_mask, sigma=ramp_samples / 2.0, mode="nearest")
        sample_mask = np.clip(sample_mask, 0.0, 1.0)
        # Keep pure silence/unvoiced strictly 0 so silent gaps stay bit-exact untouched
        local_env = gaussian_filter1d(np.abs(y).astype(np.float64), sigma=max(1.0, 0.003 * sr), mode="nearest")
        sample_mask[local_env < 1e-4] = 0.0
        sample_mask[sample_mask < 0.01] = 0.0
        sample_mask[sample_mask > 0.99] = 1.0

    out = (1.0 - sample_mask) * y + sample_mask * wet
    return out.astype(np.float32)


def correct(y, sr, settings, out_dir):
    """Run vocal pitch correction on mono or multi-channel audio y at sample rate sr."""
    audio = np.asarray(y, dtype=np.float32)
    if audio.size == 0 or (audio.ndim == 2 and audio.shape[1] == 0):
        raise Stop("input.empty", "the audio file contains no samples", "provide a non-empty audio recording")
    if not np.all(np.isfinite(audio)):
        raise Stop("input.corrupt", "the audio file contains NaN or infinite samples", "re-export or clean the audio file")

    was_1d = audio.ndim == 1
    channels = audio.reshape(1, -1) if was_1d else audio
    n_channels, n_samples = channels.shape
    duration_sec = n_samples / float(sr)

    fmin = float(settings.get("min_hz", 65.0))
    fmax_req = float(settings.get("max_hz", 1100.0))
    fmax = min(fmax_req, sr / 2.0 - 1.0)
    if fmin <= 0 or fmax <= fmin or 12.0 * np.log2(fmax / fmin) < 1.0 - 1e-12:
        raise Stop(
            "setting.invalid",
            f"pitch range {fmin:g} to {fmax:g} Hz is empty or narrower than one semitone",
            f"set max_hz clearly above min_hz and below {sr / 2:g} Hz for this recording",
        )

    strength = float(settings.get("strength", 85.0))
    retune_speed = float(settings.get("retune_speed", 40.0))
    preserve_vibrato = bool(settings.get("preserve_vibrato", True))
    preserve_formants = bool(settings.get("preserve_formants", True))
    fmt = str(settings.get("format", "wav")).strip().lower()
    if fmt not in ("wav", "flac"):
        raise Stop("setting.invalid", f"unsupported output format {fmt!r}", "use 'wav' or 'flac'")

    mono = _listen_mono(channels)
    warns = []

    # Silent recording fast path
    if float(np.max(np.abs(mono))) < 1e-5:
        warns.append("no voiced frames detected; recording is silent and was returned unchanged")
        scale_pcs, key_name, scale_name, auto_det, key_conf = _resolve_scale(
            settings.get("key", "auto"), settings.get("scale", "auto"), settings.get("notes", ""),
            mono, sr, np.array([]), warns,
        )
        return _write_outputs(
            channels, sr, fmt, out_dir, was_1d,
            key_name, scale_name, scale_pcs, auto_det, key_conf,
            strength, retune_speed, preserve_vibrato, preserve_formants,
            0.0, 0, 0, [], warns, 0.0,
        )

    # Pitch tracking with pYIN
    pyin_frame = max(2048, 2 ** int(np.ceil(np.log2(sr / fmin + 2))))
    pyin_hop = pyin_frame // 4
    semitone_span = max(1, int(12.0 * np.log2(fmax / fmin)))
    max_speed = min(35.92, semitone_span * sr / (12.0 * pyin_hop))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        f0, voiced_flag, _ = librosa.pyin(
            mono, fmin=fmin, fmax=fmax, sr=sr,
            frame_length=pyin_frame, hop_length=pyin_hop,
            max_transition_rate=max_speed,
        )
    # Gate pYIN's wide-window voiced flag with short-window RMS so silent gaps stay unvoiced
    rms_short = librosa.feature.rms(y=mono, frame_length=min(512, pyin_frame), hop_length=pyin_hop)[0]
    m_rms = min(len(rms_short), len(voiced_flag))
    energy_gate = np.zeros(len(voiced_flag), dtype=bool)
    energy_gate[:m_rms] = rms_short[:m_rms] > max(1e-4, 0.005 * float(np.max(np.abs(mono))))
    voiced_mask = np.asarray(voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0) & energy_gate
    voiced_f0 = f0[voiced_mask]
    voiced_midi = 69.0 + 12.0 * np.log2(voiced_f0 / 440.0) if voiced_f0.size else np.array([])
    voiced_pct = round(100.0 * float(np.mean(voiced_mask)), 1) if len(voiced_mask) else 0.0

    scale_pcs, key_name, scale_name, auto_det, key_conf = _resolve_scale(
        settings.get("key", "auto"), settings.get("scale", "auto"), settings.get("notes", ""),
        mono, sr, voiced_midi, warns,
    )

    if voiced_f0.size == 0:
        warns.append("no voiced frames detected; audio returned unchanged")
        return _write_outputs(
            channels, sr, fmt, out_dir, was_1d,
            key_name, scale_name, scale_pcs, auto_det, key_conf,
            strength, retune_speed, preserve_vibrato, preserve_formants,
            0.0, 0, len(voiced_mask), [], warns, 0.0,
        )

    _detect_input_warnings(mono, sr, voiced_mask, pyin_hop, warns)

    frame_rate = sr / float(pyin_hop)
    shift_semi, _, segments_info = _compute_shift_curve(
        f0, voiced_mask, scale_pcs, strength, retune_speed, preserve_vibrato, frame_rate, duration_sec,
    )

    if strength <= 0.0 or np.all(np.abs(shift_semi) < 1e-4):
        corrected = channels.copy()
    else:
        ratio_per_frame = np.power(2.0, shift_semi / 12.0)
        pv_n_fft = 2048 if sr <= 48000 else 4096
        pv_hop = pv_n_fft // 8
        corrected = np.stack([
            _shift_channel_pv(ch, sr, ratio_per_frame, voiced_mask, pv_n_fft, pv_hop, preserve_formants)
            for ch in channels
        ])

    # Prevent clipping if pitch shifting slightly increased peak above full scale
    lowered_db = 0.0
    peak = float(np.max(np.abs(corrected)))
    if peak > 1.0:
        lowered_db = round(20.0 * float(np.log10(peak)), 2)
        corrected = corrected / peak

    return _write_outputs(
        corrected, sr, fmt, out_dir, was_1d,
        key_name, scale_name, scale_pcs, auto_det, key_conf,
        strength, retune_speed, preserve_vibrato, preserve_formants,
        voiced_pct, int(np.sum(voiced_mask)), len(voiced_mask),
        segments_info, warns, lowered_db,
    )


def _write_outputs(
    corrected, sr, fmt, out_dir, was_1d,
    key_name, scale_name, scale_pcs, auto_det, key_conf,
    strength, retune_speed, preserve_vibrato, preserve_formants,
    voiced_pct, voiced_frames, total_frames, segments_info, warns, lowered_db,
):
    n_channels, n_samples = corrected.shape
    audio_path = os.path.join(out_dir, f"corrected.{fmt}")
    data = corrected[0] if was_1d else corrected.T
    soundfile.write(audio_path, data, int(sr), subtype="PCM_24")

    all_avg = [abs(seg["avg_correction_cents"]) for seg in segments_info]
    mean_abs_cents = round(float(np.mean(all_avg)), 1) if all_avg else 0.0

    report = {
        "key": key_name,
        "scale": scale_name,
        "scale_notes": [_NOTE_NAMES_SHARP[p] for p in scale_pcs],
        "key_auto_detected": bool(auto_det),
        "key_confidence": key_conf,
        "strength": round(float(strength), 1),
        "retune_speed": round(float(retune_speed), 1),
        "preserve_vibrato": bool(preserve_vibrato),
        "preserve_formants": bool(preserve_formants),
        "sample_rate": int(sr),
        "channels": int(n_channels),
        "duration_sec": round(n_samples / float(sr), 4),
        "voiced_percent": voiced_pct,
        "voiced_frames": int(voiced_frames),
        "total_frames": int(total_frames),
        "mean_abs_correction_cents": mean_abs_cents,
        "segment_count": len(segments_info),
        "segments": segments_info,
        "lowered_db": lowered_db,
        "warnings": warns,
    }
    report_path = os.path.join(out_dir, "pitch-report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return {
        "audio": {
            "path": audio_path,
            "format": fmt,
            "props": {
                "duration": round(n_samples / float(sr), 3),
                "sample_rate": int(sr),
                "channels": int(n_channels),
                "key": f"{key_name} {scale_name}",
                "voiced_percent": voiced_pct,
                "mean_abs_correction_cents": mean_abs_cents,
            },
        },
        "report": {
            "path": report_path,
            "format": "json",
            "props": {
                "key": key_name,
                "scale": scale_name,
                "voiced_percent": voiced_pct,
                "segment_count": len(segments_info),
                "warning_count": len(warns),
            },
        },
    }
