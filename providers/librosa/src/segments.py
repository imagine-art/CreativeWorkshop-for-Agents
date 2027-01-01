"""Structural audio segmentation using timbre/chroma clustering and cosine label matching."""
import json
import math
import os
import warnings

import librosa
import fit_music
import numpy as np


def _cosine(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _label_for(idx):
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    if idx < len(letters):
        return letters[idx]
    return f"S{idx + 1}"


def _merge_short(boundaries, duration, min_len):
    """Merge consecutive boundaries so each segment is at least min_len seconds."""
    pts = [0.0] + [b for b in sorted(set(boundaries)) if 0.0 < b < duration] + [duration]
    changed = True
    while changed and len(pts) > 2:
        changed = False
        lengths = [pts[i + 1] - pts[i] for i in range(len(pts) - 1)]
        min_idx = int(np.argmin(lengths))
        if lengths[min_idx] < min_len:
            # Drop the interior boundary adjacent to the shortest segment
            if min_idx == 0:
                pts.pop(1)
            elif min_idx == len(lengths) - 1:
                pts.pop(-2)
            else:
                # Merge with whichever neighbour is shorter
                if lengths[min_idx - 1] <= lengths[min_idx + 1]:
                    pts.pop(min_idx)
                else:
                    pts.pop(min_idx + 1)
            changed = True
    return pts


def analyze(y, sr, settings, out_dir):
    max_segments = int(settings.get("max_segments", 6))
    min_seg = float(settings.get("min_segment_seconds", 2.0))
    sim_thresh = float(settings.get("similarity_threshold", 0.85))

    if not (2 <= max_segments <= 24):
        raise ValueError("max_segments must be between 2 and 24")
    if not (0.5 <= min_seg <= 30.0):
        raise ValueError("min_segment_seconds must be between 0.5 and 30.0")
    if not (0.3 <= sim_thresh <= 0.99):
        raise ValueError("similarity_threshold must be between 0.3 and 0.99")

    duration = float(len(y)) / float(sr) if sr > 0 else 0.0
    if duration <= 0.0 or len(y) == 0:
        raise ValueError("audio recording is empty")
    if float(np.abs(y).max()) < 1e-4:
        raise fit_music.Stop("audio.silent", "the recording is silent", "choose a file with sound")

    hop = 512
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, hop_length=hop)
        rms = librosa.feature.rms(y=y, hop_length=hop)[0]

    # Stack normalized MFCC + chroma features
    n_frames = mfcc.shape[1]
    feats = np.vstack([
        librosa.util.normalize(mfcc[1:], axis=0),
        librosa.util.normalize(chroma, axis=0),
    ])

    possible = max(1, int(math.floor(duration / min_seg)))
    k = min(max_segments, possible, max(1, n_frames // 4))

    if k <= 1 or n_frames < 8:
        boundaries = [0.0, duration]
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame_bounds = librosa.segment.agglomerative(feats, k=k)
        times = librosa.frames_to_time(frame_bounds, sr=sr, hop_length=hop).tolist()
        boundaries = _merge_short(times, duration, min_seg)

    # Compute per-segment descriptors and group repeating sections by cosine similarity
    max_rms = float(np.max(rms)) if rms.size else 0.0
    prototypes = []
    segments = []
    for i in range(len(boundaries) - 1):
        start = float(boundaries[i])
        end = float(boundaries[i + 1])
        f0 = max(0, min(n_frames - 1, int(librosa.time_to_frames(start, sr=sr, hop_length=hop))))
        f1 = max(f0 + 1, min(n_frames, int(librosa.time_to_frames(end, sr=sr, hop_length=hop))))

        vec = np.mean(feats[:, f0:f1], axis=1)
        seg_rms = float(np.mean(rms[f0:f1])) if rms.size else 0.0
        rel_energy = round(seg_rms / max_rms, 4) if max_rms > 1e-9 else 0.0
        energy_db = round(20.0 * math.log10(max(seg_rms, 1e-7)), 2)

        best_label = None
        best_sim = -1.0
        for label, proto in prototypes:
            sim = _cosine(vec, proto)
            if sim >= sim_thresh and sim > best_sim:
                best_sim = sim
                best_label = label
        if best_label is None:
            best_label = _label_for(len(prototypes))
            prototypes.append((best_label, vec))

        segments.append({
            "index": i,
            "label": best_label,
            "start": round(start, 3),
            "end": round(end, 3),
            "duration": round(end - start, 3),
            "relative_energy": rel_energy,
            "energy_db": energy_db,
        })

    payload = {
        "duration": round(duration, 3),
        "sample_rate": int(sr),
        "segment_count": len(segments),
        "unique_labels": len(prototypes),
        "segments": segments,
    }
    out_path = os.path.join(out_dir, "segments.json")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    return {"data": {"path": out_path, "format": "json",
                     "props": {"segment_count": len(segments), "unique_labels": len(prototypes), "duration": round(duration, 3)}}}
