"""Slit-scan / time-slice composite photograph generator for the ffmpeg provider."""
import os
import subprocess

DIRECTIONS = ("left-to-right", "right-to-left", "top-to-bottom", "bottom-to-top", "diagonal")


def _extract_rgb_frames(ffmpeg_bin, inp, vf, count, width, height):
    """Decode up to count rgb24 frames of size (width, height) from FFmpeg."""
    cmd = [
        ffmpeg_bin, "-hide_banner", "-v", "error", "-nostdin",
        "-i", inp,
        "-map", "0:V:0",
        "-vf", vf,
        "-frames:v", str(count),
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise RuntimeError(f"ffmpeg frame decode failed: {err}")
    frame_size = width * height * 3
    raw = proc.stdout
    n = len(raw) // frame_size
    return [memoryview(raw)[i * frame_size:(i + 1) * frame_size] for i in range(n)]


def _encode_png(ffmpeg_bin, rgb_bytes, width, height, out_path):
    cmd = [
        ffmpeg_bin, "-hide_banner", "-v", "error", "-nostdin", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
        "-i", "pipe:0",
        "-frames:v", "1", "-update", "1",
        out_path,
    ]
    proc = subprocess.run(cmd, input=rgb_bytes, capture_output=True)
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()[-300:]
        raise RuntimeError(f"ffmpeg PNG encode failed: {err}")


def _compose_vertical(frames, w, h, feather, reverse):
    n = len(frames)
    ordered = list(reversed(frames)) if reverse else frames
    out = bytearray(w * h * 3)
    stride = w * 3

    col_map = []
    slice_w = w / n
    feather = min(feather, slice_w)  # adjacent blends must not overlap
    half_f = feather / 2.0
    for x in range(w):
        pos = (x + 0.5) / slice_w
        idx = min(n - 1, int(pos))
        if feather > 0:
            left_edge = idx * slice_w
            right_edge = (idx + 1) * slice_w
            if idx > 0 and (x + 0.5 - left_edge) < half_f:
                t = 0.5 + (x + 0.5 - left_edge) / feather
                col_map.append((idx - 1, idx, t))
            elif idx < n - 1 and (right_edge - (x + 0.5)) < half_f:
                t = 0.5 + (right_edge - (x + 0.5)) / feather
                col_map.append((idx + 1, idx, t))
            else:
                col_map.append((idx, idx, 1.0))
        else:
            col_map.append((idx, idx, 1.0))

    if feather == 0:
        bands = []
        start = 0
        cur_idx = col_map[0][0]
        for x in range(1, w):
            if col_map[x][0] != cur_idx:
                bands.append((start, x, ordered[cur_idx]))
                start = x
                cur_idx = col_map[x][0]
        bands.append((start, w, ordered[cur_idx]))
        for y in range(h):
            row_off = y * stride
            for x0, x1, fr in bands:
                b0 = row_off + x0 * 3
                b1 = row_off + x1 * 3
                out[b0:b1] = fr[b0:b1]
    else:
        for y in range(h):
            row_off = y * stride
            for x, (ia, ib, t) in enumerate(col_map):
                p = row_off + x * 3
                if ia == ib:
                    fr = ordered[ib]
                    out[p:p + 3] = fr[p:p + 3]
                else:
                    fa = ordered[ia]
                    fb = ordered[ib]
                    inv = 1.0 - t
                    out[p] = int(fa[p] * inv + fb[p] * t + 0.5)
                    out[p + 1] = int(fa[p + 1] * inv + fb[p + 1] * t + 0.5)
                    out[p + 2] = int(fa[p + 2] * inv + fb[p + 2] * t + 0.5)
    return bytes(out)


def _compose_horizontal(frames, w, h, feather, reverse):
    n = len(frames)
    ordered = list(reversed(frames)) if reverse else frames
    out = bytearray(w * h * 3)
    stride = w * 3
    slice_h = h / n
    feather = min(feather, slice_h)
    half_f = feather / 2.0

    for y in range(h):
        pos = (y + 0.5) / slice_h
        idx = min(n - 1, int(pos))
        row_off = y * stride
        ia, ib, t = idx, idx, 1.0
        if feather > 0:
            top_edge = idx * slice_h
            bot_edge = (idx + 1) * slice_h
            if idx > 0 and (y + 0.5 - top_edge) < half_f:
                t = 0.5 + (y + 0.5 - top_edge) / feather
                ia, ib = idx - 1, idx
            elif idx < n - 1 and (bot_edge - (y + 0.5)) < half_f:
                t = 0.5 + (bot_edge - (y + 0.5)) / feather
                ia, ib = idx + 1, idx
        if ia == ib:
            out[row_off:row_off + stride] = ordered[ib][row_off:row_off + stride]
        else:
            fa = ordered[ia]
            fb = ordered[ib]
            inv = 1.0 - t
            for i in range(row_off, row_off + stride):
                out[i] = int(fa[i] * inv + fb[i] * t + 0.5)
    return bytes(out)


def _compose_diagonal(frames, w, h, feather):
    n = len(frames)
    out = bytearray(w * h * 3)
    stride = w * 3
    denom = float(max(1, (w - 1) + (h - 1)))
    f_norm = min(1.0, feather * n / denom) if feather > 0 else 0.0

    for y in range(h):
        row_off = y * stride
        for x in range(w):
            pos = ((x + y) / denom) * n
            idx = min(n - 1, int(pos))
            p = row_off + x * 3
            if f_norm > 0.0:
                frac = pos - idx
                half = f_norm * 0.5
                if idx > 0 and frac < half:
                    t = 0.5 + frac / f_norm
                    fa, fb = frames[idx - 1], frames[idx]
                    inv = 1.0 - t
                    out[p] = int(fa[p] * inv + fb[p] * t + 0.5)
                    out[p + 1] = int(fa[p + 1] * inv + fb[p + 1] * t + 0.5)
                    out[p + 2] = int(fa[p + 2] * inv + fb[p + 2] * t + 0.5)
                    continue
                if idx < n - 1 and (1.0 - frac) < half:
                    t = 0.5 + (1.0 - frac) / f_norm
                    fa, fb = frames[idx + 1], frames[idx]
                    inv = 1.0 - t
                    out[p] = int(fa[p] * inv + fb[p] * t + 0.5)
                    out[p + 1] = int(fa[p + 1] * inv + fb[p + 1] * t + 0.5)
                    out[p + 2] = int(fa[p + 2] * inv + fb[p + 2] * t + 0.5)
                    continue
            fr = frames[idx]
            out[p:p + 3] = fr[p:p + 3]
    return bytes(out)


def render_time_slice(inp, settings, out_dir, ffmpeg_bin, probe_fn, sdr_fn, square_fn, stop_cls):
    slices = int(settings.get("slices", 24))
    if not (2 <= slices <= 240):
        raise ValueError("slices must be between 2 and 240")

    direction = str(settings.get("direction", "left-to-right"))
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {', '.join(DIRECTIONS)}")

    feather = int(settings.get("feather", 0))
    if not (0 <= feather <= 64):
        raise ValueError("feather must be between 0 and 64")

    max_width = int(settings.get("max_width", 1920))
    if not (64 <= max_width <= 3840):
        raise ValueError("max_width must be between 64 and 3840")

    start_frac = float(settings.get("start_fraction", 0.0))
    end_frac = float(settings.get("end_fraction", 1.0))
    if not (0.0 <= start_frac <= 0.95) or not (0.05 <= end_frac <= 1.0) or start_frac >= end_frac:
        raise ValueError("start_fraction must be less than end_fraction within [0.0, 1.0]")

    info = probe_fn(inp, exclude_cover_art=True)
    if not info.get("has_video"):
        raise stop_cls("video.no-picture", "Time-slice needs a video stream", "Choose a file with a moving picture")

    dur = float(info.get("duration") or 0.0)
    if dur <= 0.0:
        dur = 1.0 / (float(info.get("fps") or 25.0))

    src_w = int(info.get("display_width") or info.get("width") or 320)
    src_h = int(info.get("display_height") or info.get("height") or 240)
    pixel = float(info.get("pixel_aspect") or 1.0)
    if abs(pixel - 1) >= 0.01:          # DV and DVD footage: show it in the shape players do
        src_w = round(src_w * pixel)
    out_w = min(src_w, max_width)
    out_w = max(2, out_w)
    out_h = max(2, int(round(src_h * (out_w / float(src_w)))))

    t_start = dur * start_frac
    t_end = dur * end_frac
    span = max(0.01, t_end - t_start)

    trim_prefix = f"trim=start={t_start:.6f}:end={t_end:.6f},setpts=PTS-STARTPTS,"
    fps_expr = f"fps={slices}/{span:.6f}"
    vf = f"{trim_prefix}{fps_expr},{sdr_fn(info)}{square_fn(info)}scale={out_w}:{out_h}:flags=lanczos"

    frames = _extract_rgb_frames(ffmpeg_bin, inp, vf, slices, out_w, out_h)
    if not frames:
        vf_fallback = f"setpts=PTS-STARTPTS,{sdr_fn(info)}{square_fn(info)}scale={out_w}:{out_h}:flags=lanczos"
        frames = _extract_rgb_frames(ffmpeg_bin, inp, vf_fallback, slices, out_w, out_h)
    if not frames:
        raise stop_cls("video.no-frames", "No video frames could be decoded", "Check that the video file is playable")

    if len(frames) == 1:
        frames = [frames[0], frames[0]]

    if direction == "left-to-right":
        composite = _compose_vertical(frames, out_w, out_h, feather, reverse=False)
    elif direction == "right-to-left":
        composite = _compose_vertical(frames, out_w, out_h, feather, reverse=True)
    elif direction == "top-to-bottom":
        composite = _compose_horizontal(frames, out_w, out_h, feather, reverse=False)
    elif direction == "bottom-to-top":
        composite = _compose_horizontal(frames, out_w, out_h, feather, reverse=True)
    else:
        composite = _compose_diagonal(frames, out_w, out_h, feather)

    out_path = os.path.join(out_dir, "time-slice.png")
    _encode_png(ffmpeg_bin, composite, out_w, out_h, out_path)

    return {
        "image": {
            "path": out_path,
            "format": "png",
            "props": {
                "width": out_w,
                "height": out_h,
                "slices": len(frames),
                "direction": direction,
                "feather": feather,
                "format": "png",
                "bytes": os.path.getsize(out_path),
            },
        }
    }
