"""Add decaying motion-echo, lighten/screen light trails, or RGB time-split trails to video."""
from collections import deque
import os
import subprocess
import tempfile

import cv2
import imageio_ffmpeg
import numpy as np


MAX_HISTORY_BYTES = 2 * 1024 ** 3


def _blend_frame(history, mode, decay, trails, stride):
    """Blend the newest frame in `history` (uint8, oldest first) with its earlier echoes."""
    newest = len(history) - 1
    frame_f = history[newest].astype(np.float32) / 255.0

    if mode == "rgb-split":
        # OpenCV stores BGR: keep B from oldest, G from mid, R from current frame
        out = frame_f.copy()
        out[:, :, 1] = history[max(0, newest - stride)][:, :, 1] / 255.0
        out[:, :, 0] = history[max(0, newest - stride * 2)][:, :, 0] / 255.0
        return frame_f, out

    out = frame_f.copy()
    total = 1.0
    for echo in range(1, trails + 1):
        index = newest - echo * stride
        if index < 0:
            break
        weight = decay ** echo
        past = history[index].astype(np.float32) * (weight / 255.0)
        if mode == "echo":
            out += past
            total += weight
        elif mode == "lighten":
            np.maximum(out, past, out=out)
        elif mode == "screen":
            out = 1.0 - (1.0 - out) * (1.0 - past)
        else:
            raise ValueError(f"unsupported motion-trails mode: {mode!r}")
    if mode == "echo":
        out /= total
    return frame_f, out


def apply_motion_trails(video_path, settings, out_dir):
    mode = str(settings.get("mode", "echo")).strip().lower()
    if mode not in ("echo", "lighten", "screen", "rgb-split"):
        raise ValueError(f"unsupported motion-trails mode: {mode!r}")
    decay = max(0.1, min(0.95, float(settings.get("decay", 0.72))))
    trails = max(2, min(16, int(settings.get("trails", 6))))
    stride = max(1, min(10, int(settings.get("stride", 2))))
    strength = max(0.1, min(1.0, float(settings.get("strength", 0.85))))

    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        raise ValueError("could not open input video")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if not (0.5 <= fps <= 240.0):
        fps = 25.0

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    out_path = os.path.join(out_dir, "motion_trails.mp4")

    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        raw_mp4 = os.path.join(work, "video_only.mp4")
        writer = None
        width = height = 0
        frame_idx = 0
        max_hist = (2 if mode == "rgb-split" else trails) * stride + 1
        history = deque(maxlen=max_hist)

        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if writer is None:
                    height, width = frame.shape[:2]
                    if frame.nbytes * max_hist > MAX_HISTORY_BYTES:
                        raise ValueError("trails and stride together reach too far back for a video this large; "
                                         "lower one of them or scale the video down first")
                    writer = cv2.VideoWriter(raw_mp4, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("failed to initialize OpenCV video writer")

                history.append(frame)
                frame_f, trailed = _blend_frame(history, mode, decay, trails, stride)
                if strength < 1.0:
                    blended = frame_f * (1.0 - strength) + trailed * strength
                else:
                    blended = trailed
                out_u8 = np.clip(np.rint(blended * 255.0), 0, 255).astype(np.uint8)
                writer.write(out_u8)
                frame_idx += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if frame_idx == 0:
            raise ValueError("input video contained no readable frames")

        cmd = [
            ffmpeg, "-v", "error", "-y", "-nostdin",
            "-i", raw_mp4,
            "-i", video_path,
            "-map", "0:v:0",
            "-map", "1:a?",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-crf", "20",
            "-c:a", "aac",
            out_path,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0 or not os.path.isfile(out_path):
            raise RuntimeError(f"ffmpeg mux failed: {proc.stderr.strip()[-300:]}")

    return {
        "video": {
            "path": out_path,
            "format": "mp4",
            "props": {
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "frames": frame_idx,
                "mode": mode,
                "decay": decay,
            },
        }
    }
