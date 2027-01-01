"""Measure audio dynamic range, crest factor, true peak, DR score, and loudness spread."""
import json
import math
import os

import numpy as np
from scipy import signal

FLOOR_LINEAR = 1e-10
CLIP_THRESHOLD = 0.9999
OVERSAMPLE_FACTOR = 4
OVERSAMPLE_CHUNK = 262_144


def _lin_to_db(value):
    if value <= FLOOR_LINEAR:
        return None
    return round(float(20.0 * math.log10(value)), 2)


def _true_peak_linear(channel):
    """Estimate 4x oversampled true peak in bounded memory chunks."""
    n = len(channel)
    if n == 0:
        return 0.0
    if n < 8:
        return float(np.max(np.abs(channel)))
    pad = 32
    peak = float(np.max(np.abs(channel)))
    for start in range(0, n, OVERSAMPLE_CHUNK):
        lo = max(0, start - pad)
        hi = min(n, start + OVERSAMPLE_CHUNK + pad)
        seg = np.asarray(channel[lo:hi], dtype=np.float64)
        up = signal.resample_poly(seg, OVERSAMPLE_FACTOR, 1)
        trim_lo = (start - lo) * OVERSAMPLE_FACTOR
        trim_hi = len(up) - (hi - min(n, start + OVERSAMPLE_CHUNK)) * OVERSAMPLE_FACTOR
        core = up[trim_lo:trim_hi] if trim_hi > trim_lo else up
        if core.size:
            seg_peak = float(np.max(np.abs(core)))
            if seg_peak > peak:
                peak = seg_peak
    return peak


def _dr_rms(samples):
    """RMS as DR meters take it: twice the mean square, so that a sine's RMS equals its peak."""
    return float(np.sqrt(2.0 * np.mean(samples ** 2)))


def _dr_score_channel(channel, block_samples):
    """Pleasurize-style DR score: difference between 2nd-highest block peak and top-20% RMS."""
    n = len(channel)
    if n == 0:
        return None
    full_blocks = n // block_samples
    if full_blocks == 0:
        peak = float(np.max(np.abs(channel)))
        rms = _dr_rms(channel)
        if peak <= FLOOR_LINEAR or rms <= FLOOR_LINEAR:
            return None
        return float(20.0 * math.log10(peak / rms))

    trimmed = channel[:full_blocks * block_samples].reshape(full_blocks, block_samples)
    block_rms = np.sqrt(2.0 * np.mean(trimmed ** 2, axis=1))
    block_peaks = np.max(np.abs(trimmed), axis=1)

    if n % block_samples:
        # End with a full window so a short remainder is scored on the same scale.
        tail = channel[-block_samples:]
        block_rms = np.append(block_rms, _dr_rms(tail))
        block_peaks = np.append(block_peaks, np.max(np.abs(tail)))

    active = block_rms > FLOOR_LINEAR
    if not np.any(active):
        return None
    rms_sorted = np.sort(block_rms[active])[::-1]
    peaks_sorted = np.sort(block_peaks[active])[::-1]

    top_count = max(1, int(math.ceil(0.2 * len(rms_sorted))))
    top_rms = float(np.sqrt(np.mean(rms_sorted[:top_count] ** 2)))
    ref_peak = float(peaks_sorted[1] if len(peaks_sorted) >= 2 else peaks_sorted[0])
    if top_rms <= FLOOR_LINEAR or ref_peak <= FLOOR_LINEAR:
        return None
    return float(20.0 * math.log10(ref_peak / top_rms))


def _rate_dr(dr_score):
    if dr_score is None:
        return "silent"
    if dr_score < 6.0:
        return "heavily_compressed"
    if dr_score < 8.0:
        return "compressed"
    if dr_score < 12.0:
        return "moderate"
    if dr_score < 15.0:
        return "dynamic"
    return "very_dynamic"


def _analyze_channel(channel, sr, block_samples):
    x = np.asarray(channel, dtype=np.float64)
    sample_peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    true_peak = _true_peak_linear(x)
    clipped = int(np.sum(np.abs(x) >= CLIP_THRESHOLD))
    dr = _dr_score_channel(x, block_samples)

    peak_db = _lin_to_db(sample_peak)
    tp_db = _lin_to_db(true_peak)
    rms_db = _lin_to_db(rms)
    crest_db = round(peak_db - rms_db, 2) if (peak_db is not None and rms_db is not None) else None
    tp_crest_db = round(tp_db - rms_db, 2) if (tp_db is not None and rms_db is not None) else None

    return {
        "peak_dbfs": peak_db,
        "true_peak_dbtp": tp_db,
        "rms_dbfs": rms_db,
        "crest_db": crest_db,
        "true_peak_crest_db": tp_crest_db,
        "dr_score": round(dr, 2) if dr is not None else None,
        "clipped_samples": clipped,
        "clipped_ratio": round(clipped / len(x), 6) if len(x) else 0.0,
        "_sample_peak": sample_peak,
        "_true_peak": true_peak,
        "_rms_sq": rms ** 2,
    }


def _sliding_windows(channels, sr, win_samples, hop_samples, gate_db):
    n = channels.shape[1]
    if n == 0:
        return []
    starts = [0] if n <= win_samples else list(range(0, n - win_samples + 1, hop_samples))
    if n > win_samples and starts[-1] + win_samples < n:
        starts.append(n - win_samples)

    windows = []
    for start in starts:
        seg = channels[:, start:min(n, start + win_samples)]
        seg_rms = float(np.sqrt(np.mean(seg ** 2)))
        seg_peak = float(np.max(np.abs(seg)))
        rms_db = _lin_to_db(seg_rms)
        peak_db = _lin_to_db(seg_peak)
        crest = round(peak_db - rms_db, 2) if (peak_db is not None and rms_db is not None) else None
        active = rms_db is not None and rms_db >= gate_db
        windows.append({
            "time_sec": round(start / sr, 3),
            "peak_dbfs": peak_db,
            "rms_dbfs": rms_db,
            "crest_db": crest,
            "active": active,
        })
    return windows


def analyze(y, sr, settings, out_dir):
    window_sec = float(settings.get("window_sec", 3.0))
    hop_sec = float(settings.get("hop_sec", 1.0))
    gate_db = float(settings.get("gate_db", -70.0))
    include_timeline = bool(settings.get("include_timeline", False))
    per_channel = bool(settings.get("per_channel", True))

    if hop_sec > window_sec:
        raise ValueError(f"hop_sec ({hop_sec}) cannot be larger than window_sec ({window_sec})")

    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        channels = arr.reshape(1, -1)
    else:
        channels = arr
    num_channels, num_samples = channels.shape
    if num_samples == 0 or sr <= 0:
        raise ValueError("the audio file contains no samples")

    duration_sec = round(num_samples / float(sr), 3)
    win_samples = max(1, int(round(window_sec * sr)))
    hop_samples = max(1, int(round(hop_sec * sr)))

    warnings_list = []
    if num_samples < win_samples:
        warnings_list.append(
            f"Recording ({duration_sec}s) is shorter than window_sec ({window_sec}s); analyzed as one block"
        )

    ch_raw = [_analyze_channel(channels[i], sr, win_samples) for i in range(num_channels)]
    overall_peak_lin = max(c["_sample_peak"] for c in ch_raw)
    overall_tp_lin = max(c["_true_peak"] for c in ch_raw)
    overall_rms_lin = math.sqrt(sum(c["_rms_sq"] for c in ch_raw) / num_channels)
    total_clipped = sum(c["clipped_samples"] for c in ch_raw)
    total_samples = num_channels * num_samples

    peak_dbfs = _lin_to_db(overall_peak_lin)
    true_peak_dbtp = _lin_to_db(overall_tp_lin)
    rms_dbfs = _lin_to_db(overall_rms_lin)
    is_silent = peak_dbfs is None or rms_dbfs is None

    crest_db = round(peak_dbfs - rms_dbfs, 2) if not is_silent else None
    tp_crest_db = round(true_peak_dbtp - rms_dbfs, 2) if (true_peak_dbtp is not None and rms_dbfs is not None) else None

    ch_drs = [c["dr_score"] for c in ch_raw if c["dr_score"] is not None]
    dr_score = round(sum(ch_drs) / len(ch_drs), 2) if ch_drs else None
    dr_rating = _rate_dr(dr_score)

    windows = _sliding_windows(channels, sr, win_samples, hop_samples, gate_db)
    active_windows = [w for w in windows if w["active"] and w["rms_dbfs"] is not None]
    active_ratio = round(len(active_windows) / len(windows), 4) if windows else 0.0

    percentiles = None
    dynamic_spread_db = None
    short_term_crest = None
    if active_windows:
        rms_vals = np.array([w["rms_dbfs"] for w in active_windows], dtype=np.float64)
        crest_vals = np.array([w["crest_db"] for w in active_windows if w["crest_db"] is not None], dtype=np.float64)
        p10, p50, p90, p95 = np.percentile(rms_vals, [10, 50, 90, 95])
        percentiles = {
            "p10_dbfs": round(float(p10), 2),
            "p50_dbfs": round(float(p50), 2),
            "p90_dbfs": round(float(p90), 2),
            "p95_dbfs": round(float(p95), 2),
        }
        dynamic_spread_db = round(float(p95 - p10), 2)
        if crest_vals.size:
            short_term_crest = {
                "min_db": round(float(np.min(crest_vals)), 2),
                "median_db": round(float(np.median(crest_vals)), 2),
                "max_db": round(float(np.max(crest_vals)), 2),
            }

    if is_silent:
        warnings_list.append("Recording is silent; dynamic range cannot be measured")
    else:
        if not active_windows:
            warnings_list.append(f"All analysis windows fell below gate_db ({gate_db} dBFS)")
        if dr_score is not None and dr_score < 6.0:
            warnings_list.append(
                f"Heavily compressed (DR {dr_score}): very little transient headroom remains"
            )
        if true_peak_dbtp is not None and true_peak_dbtp > 0.0:
            warnings_list.append(
                f"True peak exceeds 0 dBFS ({true_peak_dbtp:+.2f} dBTP): inter-sample clipping likely on playback"
            )
        if total_clipped > 0:
            warnings_list.append(f"Detected {total_clipped} full-scale clipped sample(s)")

    channel_imbalance_db = None
    if num_channels > 1:
        ch_rms_vals = [c["rms_dbfs"] for c in ch_raw if c["rms_dbfs"] is not None]
        if len(ch_rms_vals) >= 2:
            channel_imbalance_db = round(max(ch_rms_vals) - min(ch_rms_vals), 2)
            if channel_imbalance_db >= 3.0:
                warnings_list.append(
                    f"Channel level imbalance of {channel_imbalance_db} dB between loudest and quietest channels"
                )

    report = {
        "duration_sec": duration_sec,
        "sample_rate": int(sr),
        "channels": int(num_channels),
        "is_silent": is_silent,
        "peak_dbfs": peak_dbfs,
        "true_peak_dbtp": true_peak_dbtp,
        "rms_dbfs": rms_dbfs,
        "crest_db": crest_db,
        "true_peak_crest_db": tp_crest_db,
        "dr_score": dr_score,
        "dr_rating": dr_rating,
        "dynamic_spread_db": dynamic_spread_db,
        "percentiles_dbfs": percentiles,
        "short_term_crest_db": short_term_crest,
        "window_count": len(windows),
        "active_window_count": len(active_windows),
        "active_ratio": active_ratio,
        "clipped_samples": total_clipped,
        "clipped_ratio": round(total_clipped / total_samples, 6) if total_samples else 0.0,
        "inter_sample_clipping": bool(true_peak_dbtp is not None and true_peak_dbtp > 0.0),
        "channel_imbalance_db": channel_imbalance_db,
        "warnings": warnings_list,
    }

    if per_channel and num_channels > 1:
        report["per_channel"] = [
            {
                "channel": idx + 1,
                "peak_dbfs": c["peak_dbfs"],
                "true_peak_dbtp": c["true_peak_dbtp"],
                "rms_dbfs": c["rms_dbfs"],
                "crest_db": c["crest_db"],
                "dr_score": c["dr_score"],
                "clipped_samples": c["clipped_samples"],
            }
            for idx, c in enumerate(ch_raw)
        ]

    if include_timeline:
        report["timeline"] = windows

    out_path = os.path.join(out_dir, "dynamic-range.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
        f.write("\n")

    props = {
        "dr_score": dr_score,
        "dr_rating": dr_rating,
        "crest_db": crest_db,
        "peak_dbfs": peak_dbfs,
        "true_peak_dbtp": true_peak_dbtp,
        "rms_dbfs": rms_dbfs,
        "dynamic_spread_db": dynamic_spread_db,
        "channels": int(num_channels),
        "duration_sec": duration_sec,
        "format": "json",
        "bytes": os.path.getsize(out_path),
    }
    if warnings_list:
        props["warnings"] = warnings_list
    return {"report": {"path": out_path, "format": "json", "props": props}}
