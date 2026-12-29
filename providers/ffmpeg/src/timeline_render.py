"""Declarative multi-track timeline renderer (clips, transitions, titles, audio tracks)."""
import json
import math
import os
import re
import shutil
import subprocess
import tempfile

import imageio_ffmpeg

XFADE_MAP = {
    "cut": None,
    "crossfade": "fade",
    "fade": "fade",
    "fade_black": "fadeblack",
    "wipeleft": "wipeleft",
    "wiperight": "wiperight",
    "slideleft": "slideleft",
    "slideright": "slideright",
    "dissolve": "dissolve",
}

HEX_RE = re.compile(r"^#?[0-9a-fA-F]{6}$")


def _probe_media(ffmpeg_bin, path):
    proc = subprocess.run(
        [ffmpeg_bin, "-hide_banner", "-i", path],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    info = proc.stderr
    width, height, fps, duration = 0, 0, 0.0, 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", info)
    if m_dur:
        duration = int(m_dur.group(1)) * 3600 + int(m_dur.group(2)) * 60 + float(m_dur.group(3))
    m_vid = re.search(r"Stream #\d+:\d+[^\n]*Video:[^\n]*?(\d{2,5})x(\d{2,5})", info)
    if m_vid:
        width, height = int(m_vid.group(1)), int(m_vid.group(2))
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s+fps", info)
    if m_fps:
        fps = float(m_fps.group(1))
    has_audio = bool(re.search(r"Stream #\d+:\d+[^\n]*Audio:", info))
    return {"width": width, "height": height, "fps": fps, "duration": duration, "has_audio": has_audio}


def _atempo_chain(speed):
    """Build a valid ffmpeg atempo filter chain for any speed in [0.25, 4.0]."""
    factors = []
    rem = float(speed)
    while rem > 2.0:
        factors.append(2.0)
        rem /= 2.0
    while rem < 0.5:
        factors.append(0.5)
        rem /= 0.5
    factors.append(rem)
    return ",".join(f"atempo={f:.6f}" for f in factors)


def _even(n):
    n = int(round(n))
    return max(2, n - (n % 2))


def _find_font_file():
    here = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(here, "..", "Poppins-ExtraBold.ttf"),
        os.path.join(here, "..", "..", "..", ".cw", "envs", "ffmpeg", "Poppins-ExtraBold.ttf"),
    ]
    for p in candidates:
        ap = os.path.abspath(p)
        if os.path.isfile(ap):
            return ap
    return None


def _load_timeline(timeline_path):
    if not timeline_path or not os.path.isfile(timeline_path):
        raise ValueError(f"timeline JSON file not found: {timeline_path}")
    with open(timeline_path, encoding="utf-8-sig") as fh:
        try:
            data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid timeline JSON: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("clips"), list) or not data["clips"]:
        raise ValueError("timeline JSON must contain a non-empty 'clips' list")
    return data


def render_edit(video_path, settings, out_dir, timeline=None, audio=None, **_extra):
    if not video_path or not os.path.isfile(video_path):
        raise ValueError(f"primary video file not found: {video_path}")
    if not timeline:
        raise ValueError("supply a timeline JSON file as the 'timeline' input")

    s = settings or {}
    extra_raw = str(s.get("extra_videos", "") or "").strip()
    sources = [video_path]
    if extra_raw:
        for item in extra_raw.split(","):
            p = item.strip()
            if p:
                if not os.path.isfile(p):
                    raise ValueError(f"extra video not found: {p}")
                sources.append(p)

    default_trans_dur = float(s.get("transition_duration", 0.5))
    if not math.isfinite(default_trans_dur) or default_trans_dur < 0.0 or default_trans_dur > 3.0:
        raise ValueError("transition_duration must be between 0.0 and 3.0 seconds")

    data = _load_timeline(timeline)
    ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    probes = [_probe_media(ffmpeg_bin, p) for p in sources]
    p0 = probes[0]
    if p0["width"] <= 0 or p0["height"] <= 0:
        raise ValueError(f"could not read video stream dimensions from {video_path}")

    req_w = int(s.get("width", 0) or 0)
    req_h = int(s.get("height", 0) or 0)
    req_fps = float(s.get("fps", 0) or 0.0)
    out_w = _even(req_w if req_w > 0 else p0["width"])
    out_h = _even(req_h if req_h > 0 else p0["height"])
    out_fps = req_fps if req_fps > 0 else (p0["fps"] if p0["fps"] > 0 else 30.0)
    if out_w < 16 or out_w > 3840 or out_h < 16 or out_h > 2160:
        raise ValueError(f"output resolution {out_w}x{out_h} is out of range")
    if out_fps <= 0 or out_fps > 120:
        raise ValueError(f"fps must be between 1 and 120, got {out_fps}")

    # Parse and validate clips
    clips = []
    for idx, raw_clip in enumerate(data["clips"]):
        if not isinstance(raw_clip, dict):
            raise ValueError(f"clip #{idx} must be a JSON object")
        src_idx = int(raw_clip.get("source", 0))
        if src_idx < 0 or src_idx >= len(sources):
            raise ValueError(f"clip #{idx} references source {src_idx}, but only {len(sources)} video(s) were supplied")
        src_dur = probes[src_idx]["duration"]
        t_in = float(raw_clip.get("in", 0.0))
        t_out = float(raw_clip.get("out", src_dur))
        if t_in < 0 or t_out <= t_in:
            raise ValueError(f"clip #{idx} has invalid in/out range ({t_in}..{t_out})")
        if src_dur > 0 and t_in >= src_dur:
            raise ValueError(f"clip #{idx} in={t_in}s exceeds source duration {src_dur:.2f}s")
        if src_dur > 0:
            t_out = min(t_out, src_dur)
        speed = float(raw_clip.get("speed", 1.0))
        if not math.isfinite(speed) or speed < 0.25 or speed > 4.0:
            raise ValueError(f"clip #{idx} speed must be between 0.25 and 4.0, got {speed}")
        volume = float(raw_clip.get("volume", 1.0))
        if not math.isfinite(volume) or volume < 0.0 or volume > 4.0:
            raise ValueError(f"clip #{idx} volume must be between 0.0 and 4.0")
        eff_dur = (t_out - t_in) / speed
        if eff_dur < 0.05:
            raise ValueError(f"clip #{idx} effective duration is too short ({eff_dur:.3f}s)")

        trans = raw_clip.get("transition") or {}
        if isinstance(trans, str):
            trans = {"type": trans}
        t_type = str(trans.get("type", "cut")).strip().lower()
        if t_type not in XFADE_MAP:
            raise ValueError(f"clip #{idx} has unsupported transition type {t_type!r}; choose from {', '.join(XFADE_MAP)}")
        t_dur = float(trans.get("duration", default_trans_dur)) if t_type != "cut" else 0.0
        if t_dur < 0.0 or t_dur > 3.0:
            raise ValueError(f"clip #{idx} transition duration must be between 0.0 and 3.0")

        clips.append({
            "source": src_idx,
            "in": t_in,
            "out": t_out,
            "speed": speed,
            "volume": volume,
            "eff_dur": eff_dur,
            "trans_type": t_type,
            "trans_dur": t_dur,
        })

    # Parse titles
    titles = []
    for idx, raw_t in enumerate(data.get("titles") or []):
        if not isinstance(raw_t, dict):
            raise ValueError(f"title #{idx} must be a JSON object")
        text = str(raw_t.get("text", "")).strip()
        if not text:
            continue
        start = max(0.0, float(raw_t.get("start", 0.0)))
        end = float(raw_t.get("end", start + 2.0))
        if end <= start:
            raise ValueError(f"title #{idx} end ({end}) must be greater than start ({start})")
        pos = str(raw_t.get("position", "bottom")).strip().lower()
        if pos not in ("top", "center", "bottom"):
            raise ValueError(f"title #{idx} position must be top, center, or bottom")
        font_size = max(10, min(200, int(raw_t.get("font_size", max(18, out_h // 16)))))
        color = str(raw_t.get("color", "#ffffff")).strip()
        if not HEX_RE.match(color):
            raise ValueError(f"title #{idx} color must be a 6-digit hex color, got {color!r}")
        if not color.startswith("#"):
            color = "#" + color
        titles.append({"text": text, "start": start, "end": end, "position": pos, "font_size": font_size, "color": color})

    # Parse extra audio tracks
    audio_tracks = []
    for idx, raw_a in enumerate(data.get("audio_tracks") or []):
        if not isinstance(raw_a, dict):
            raise ValueError(f"audio_track #{idx} must be a JSON object")
        declared = str(raw_a.get("input", "")).strip()
        if declared:
            if declared != "audio" or not audio or not os.path.isfile(audio):
                raise ValueError(f"audio_track #{idx} needs the declared audio input")
            ap = audio
        else:
            ap = str(raw_a.get("path", "")).strip()
            if not ap or not os.path.isfile(ap):
                raise ValueError(f"audio_track #{idx} file not found: {ap!r}")
        audio_tracks.append({
            "path": ap,
            "start": max(0.0, float(raw_a.get("start", 0.0))),
            "volume": max(0.0, min(4.0, float(raw_a.get("volume", 0.5)))),
            "fade_in": max(0.0, float(raw_a.get("fade_in", 0.0))),
            "fade_out": max(0.0, float(raw_a.get("fade_out", 0.0))),
        })

    work_dir = tempfile.mkdtemp(prefix="cw-timeline-")
    try:
        cmd = [ffmpeg_bin, "-y", "-hide_banner", "-loglevel", "error"]
        for src in sources:
            cmd.extend(["-i", src])
        audio_input_start = len(sources)
        for tr in audio_tracks:
            cmd.extend(["-i", tr["path"]])

        filters = []
        for idx, clip in enumerate(clips):
            si = clip["source"]
            vf = (
                f"[{si}:v]trim=start={clip['in']:.6f}:end={clip['out']:.6f},"
                f"setpts=(PTS-STARTPTS)/{clip['speed']:.6f},"
                f"scale={out_w}:{out_h}:force_original_aspect_ratio=decrease,"
                f"pad={out_w}:{out_h}:(ow-iw)/2:(oh-ih)/2:color=black,"
                f"setsar=1,fps={out_fps:.6f},format=yuv420p[v{idx}]"
            )
            filters.append(vf)
            if probes[si]["has_audio"]:
                af = (
                    f"[{si}:a]atrim=start={clip['in']:.6f}:end={clip['out']:.6f},"
                    f"asetpts=PTS-STARTPTS,{_atempo_chain(clip['speed'])},"
                    f"aformat=sample_rates=48000:channel_layouts=stereo,"
                    f"volume={clip['volume']:.4f}[a{idx}]"
                )
            else:
                af = f"anullsrc=r=48000:cl=stereo:d={clip['eff_dur']:.6f}[a{idx}]"
            filters.append(af)

        # Chain clips with cuts or xfade/acrossfade transitions
        cur_v, cur_a = "v0", "a0"
        cur_dur = clips[0]["eff_dur"]
        for idx in range(1, len(clips)):
            prev_clip = clips[idx - 1]
            next_clip = clips[idx]
            xf_name = XFADE_MAP[prev_clip["trans_type"]]
            t_dur = min(prev_clip["trans_dur"], cur_dur * 0.45, next_clip["eff_dur"] * 0.45) if xf_name else 0.0
            nv, na = f"vm{idx}", f"am{idx}"
            if xf_name and t_dur >= 0.05:
                offset = max(0.0, cur_dur - t_dur)
                filters.append(f"[{cur_v}]settb=AVTB[{cur_v}x]")
                filters.append(f"[v{idx}]settb=AVTB[v{idx}x]")
                filters.append(
                    f"[{cur_v}x][v{idx}x]xfade=transition={xf_name}:duration={t_dur:.6f}:offset={offset:.6f}[{nv}]"
                )
                filters.append(
                    f"[{cur_a}][a{idx}]acrossfade=d={t_dur:.6f}:c1=tri:c2=tri[{na}]"
                )
                cur_dur = cur_dur + next_clip["eff_dur"] - t_dur
            else:
                filters.append(f"[{cur_v}][v{idx}]concat=n=2:v=1:a=0[{nv}c]")
                filters.append(f"[{nv}c]settb=AVTB,fps={out_fps:.6f},setpts=PTS-STARTPTS[{nv}]")
                filters.append(f"[{cur_a}][a{idx}]concat=n=2:v=0:a=1[{na}c]")
                filters.append(f"[{na}c]asetpts=PTS-STARTPTS[{na}]")
                cur_dur = cur_dur + next_clip["eff_dur"]
            cur_v, cur_a = nv, na

        # Apply title overlays using relative filenames inside work_dir for Windows safety
        font_src = _find_font_file()
        font_rel = None
        if font_src and titles:
            font_rel = "title_font.ttf"
            shutil.copyfile(font_src, os.path.join(work_dir, font_rel))

        for t_idx, title in enumerate(titles):
            txt_rel = f"title_{t_idx}.txt"
            with open(os.path.join(work_dir, txt_rel), "w", encoding="utf-8") as fh:
                fh.write(title["text"])
            y_expr = {"top": "h*0.08", "center": "(h-text_h)/2", "bottom": "h-text_h-h*0.08"}[title["position"]]
            hex_color = "0x" + title["color"].lstrip("#")
            parts = [
                f"textfile='{txt_rel}'",
                f"fontsize={title['font_size']}",
                f"fontcolor={hex_color}",
                "x=(w-text_w)/2",
                f"y={y_expr}",
                "box=1",
                "boxcolor=0x000000@0.55",
                "boxborderw=10",
                f"enable='between(t,{title['start']:.3f},{title['end']:.3f})'",
            ]
            if font_rel:
                parts.insert(0, f"fontfile='{font_rel}'")
            nxt = f"vt{t_idx}"
            filters.append(f"[{cur_v}]drawtext={':'.join(parts)}[{nxt}]")
            cur_v = nxt

        # Mix extra audio tracks if supplied
        if audio_tracks:
            mix_labels = [f"[{cur_a}]"]
            for a_idx, tr in enumerate(audio_tracks):
                in_idx = audio_input_start + a_idx
                delay_ms = int(round(tr["start"] * 1000))
                chain = [
                    "aformat=sample_rates=48000:channel_layouts=stereo",
                    f"volume={tr['volume']:.4f}",
                ]
                if tr["fade_in"] > 0:
                    chain.append(f"afade=t=in:st=0:d={tr['fade_in']:.3f}")
                if tr["fade_out"] > 0 and cur_dur > tr["fade_out"]:
                    st_out = max(0.0, cur_dur - tr["start"] - tr["fade_out"])
                    chain.append(f"afade=t=out:st={st_out:.3f}:d={tr['fade_out']:.3f}")
                if delay_ms > 0:
                    chain.append(f"adelay={delay_ms}|{delay_ms}")
                lbl = f"xa{a_idx}"
                filters.append(f"[{in_idx}:a]{','.join(chain)}[{lbl}]")
                mix_labels.append(f"[{lbl}]")
            filters.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=first:normalize=0[afinal]")
            cur_a = "afinal"

        out_path = os.path.join(out_dir, "rendered-edit.mp4")
        cmd.extend([
            "-filter_complex", ";".join(filters),
            "-map", f"[{cur_v}]",
            "-map", f"[{cur_a}]",
            "-c:v", "libx264",
            "-preset", "fast",
            "-crf", "20",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-b:a", "192k",
            "-threads", "1",
            "-bitexact",
            "-fflags", "+bitexact",
            "-flags:v", "+bitexact",
            "-flags:a", "+bitexact",
            "-map_metadata", "-1",
            "-movflags", "+faststart",
            out_path,
        ])
        proc = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg timeline render failed: {proc.stderr.strip()[:400]}")

        out_info = _probe_media(ffmpeg_bin, out_path)
        return {
            "video": {
                "path": out_path,
                "format": "mp4",
                "props": {
                    "format": "mp4",
                    "width": out_info["width"] or out_w,
                    "height": out_info["height"] or out_h,
                    "fps": round(out_info["fps"] or out_fps, 3),
                    "duration": round(out_info["duration"] or cur_dur, 3),
                    "clips": len(clips),
                    "titles": len(titles),
                    "audio_tracks": len(audio_tracks),
                    "bytes": os.path.getsize(out_path),
                },
            }
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
