"""Character visual consistency analyzer for videos using DINOv2-small + color palette checks."""
from __future__ import annotations

import io
import json
import math
import os
import sys
import zipfile
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps

MODEL_FILES = "dinov2-small"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
_EMBEDDER = None


class ConsistencyError(Exception):
    """Structured error carrying a protocol error code and actionable fix."""

    def __init__(self, code: str, message: str, fix: str):
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix


@dataclass
class ReferenceItem:
    name: str
    image: Image.Image
    aspect_ratio: float
    embedding: np.ndarray | None = None
    color_hist: np.ndarray | None = None
    lab_mean: np.ndarray | None = None
    lab_std: np.ndarray | None = None


def _model_dir() -> str:
    files_dir = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    return os.path.join(files_dir, MODEL_FILES)


def _ensure_windows_username() -> None:
    if os.name != "nt":
        return
    if any(os.environ.get(key) for key in ("LOGNAME", "USER", "LNAME", "USERNAME")):
        return
    import ntpath

    user_profile = os.environ.get("USERPROFILE", "")
    username = ntpath.basename(user_profile.rstrip("\\/"))
    os.environ["USERNAME"] = username or "creativeworkshop"


class DinoEmbedder:
    """Offline CPU DINOv2-small image embedder using Pillow/NumPy preprocessing."""

    def __init__(self, model_dir: str):
        _ensure_windows_username()
        import torch
        from transformers import Dinov2Model

        weights_path = os.path.join(model_dir, "model.safetensors")
        if not os.path.isfile(weights_path):
            raise ConsistencyError(
                "transformers.model_missing",
                f"DINOv2-Small weights were not found in {model_dir}",
                "Run 'bin/cw add transformers' while connected to the internet.",
            )

        pre_path = os.path.join(model_dir, "preprocessor_config.json")
        self.image_size = 224
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        if os.path.isfile(pre_path):
            with open(pre_path, encoding="utf-8") as handle:
                cfg = json.load(handle)
            crop = cfg.get("crop_size") or {}
            if isinstance(crop, dict) and crop.get("height"):
                self.image_size = int(crop["height"])
            if cfg.get("image_mean"):
                self.mean = np.asarray(cfg["image_mean"], dtype=np.float32)
            if cfg.get("image_std"):
                self.std = np.asarray(cfg["image_std"], dtype=np.float32)

        self._torch = torch
        self._model = Dinov2Model.from_pretrained(
            model_dir,
            local_files_only=True,
            use_safetensors=True,
        )
        self._model.to("cpu")
        self._model.eval()

    def _preprocess_one(self, image: Image.Image) -> np.ndarray:
        rgb = image.convert("RGB")
        w, h = rgb.size
        # Pad to square using border median color to preserve character proportions
        if w != h:
            side = max(w, h)
            arr_raw = np.asarray(rgb, dtype=np.uint8)
            border = np.concatenate(
                [arr_raw[0, :], arr_raw[-1, :], arr_raw[:, 0], arr_raw[:, -1]],
                axis=0,
            )
            pad_color = tuple(int(v) for v in np.median(border, axis=0))
            canvas = Image.new("RGB", (side, side), pad_color)
            canvas.paste(rgb, ((side - w) // 2, (side - h) // 2))
            rgb = canvas
        resized = rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        arr = np.asarray(resized, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        return np.transpose(arr, (2, 0, 1))

    def embed(self, images: list[Image.Image], batch_size: int = 16) -> np.ndarray:
        if not images:
            return np.zeros((0, 768), dtype=np.float32)
        torch = self._torch
        chunks: list[np.ndarray] = []
        for start in range(0, len(images), batch_size):
            batch_imgs = images[start : start + batch_size]
            tensor = torch.from_numpy(
                np.stack([self._preprocess_one(im) for im in batch_imgs], axis=0)
            )
            with torch.inference_mode():
                outputs = self._model(pixel_values=tensor)
                hidden = outputs.last_hidden_state  # [B, 1 + N_patches, D]
                cls_tok = hidden[:, 0, :]
                patch_mean = hidden[:, 1:, :].mean(dim=1) if hidden.shape[1] > 1 else cls_tok
                cls_norm = torch.nn.functional.normalize(cls_tok, dim=-1)
                patch_norm = torch.nn.functional.normalize(patch_mean, dim=-1)
                combined = torch.cat([cls_norm * 0.85, patch_norm * 0.52], dim=-1)
                combined = torch.nn.functional.normalize(combined, dim=-1)
                chunks.append(combined.cpu().numpy().astype(np.float32))
        return np.concatenate(chunks, axis=0)


def _load_embedder() -> DinoEmbedder:
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = DinoEmbedder(_model_dir())
    return _EMBEDDER


def _parse_region(region_str: str) -> tuple[float, float, float, float] | None:
    text = (region_str or "").strip()
    if not text:
        return None
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ConsistencyError(
            "setting.invalid",
            f"region must have four comma-separated numbers 'x,y,w,h', got {region_str!r}",
            "Provide normalized coordinates such as '0.1,0.1,0.8,0.8' or leave region empty.",
        )
    try:
        x, y, w, h = (float(p) for p in parts)
    except ValueError as exc:
        raise ConsistencyError(
            "setting.invalid",
            f"region contains a non-numeric value: {region_str!r}",
            "Use four decimal numbers between 0 and 1, e.g. '0.1,0.1,0.8,0.8'.",
        ) from exc
    if not all(math.isfinite(v) for v in (x, y, w, h)):
        raise ConsistencyError(
            "setting.invalid",
            "region values must be finite numbers",
            "Use four finite decimal numbers between 0 and 1.",
        )
    if x < 0.0 or y < 0.0 or w <= 0.0 or h <= 0.0 or x + w > 1.0001 or y + h > 1.0001:
        raise ConsistencyError(
            "setting.invalid",
            f"region ({x}, {y}, {w}, {h}) must stay within [0, 1] with positive width and height",
            "Ensure 0 <= x, y < 1, w > 0, h > 0, x + w <= 1, and y + h <= 1.",
        )
    w = min(w, 1.0 - x)
    h = min(h, 1.0 - y)
    return (x, y, w, h)


def _validate_settings(raw: dict) -> dict:
    sample_rate = float(raw.get("sample_rate", 2.0))
    threshold = float(raw.get("threshold", 0.78))
    presence_threshold = float(raw.get("presence_threshold", 0.55))
    color_weight = float(raw.get("color_weight", 0.35))
    min_drift_frames = int(raw.get("min_drift_frames", 1))
    max_contact_frames = int(raw.get("max_contact_frames", 6))
    region = _parse_region(str(raw.get("region", "")))

    if not (0.25 <= sample_rate <= 15.0):
        raise ConsistencyError(
            "setting.invalid",
            f"sample_rate {sample_rate} is outside [0.25, 15]",
            "Choose a sample_rate between 0.25 and 15 frames per second.",
        )
    if not (0.1 <= threshold <= 0.99):
        raise ConsistencyError(
            "setting.invalid",
            f"threshold {threshold} is outside [0.1, 0.99]",
            "Choose a threshold between 0.1 and 0.99.",
        )
    if not (0.05 <= presence_threshold <= 0.95):
        raise ConsistencyError(
            "setting.invalid",
            f"presence_threshold {presence_threshold} is outside [0.05, 0.95]",
            "Choose a presence_threshold between 0.05 and 0.95.",
        )
    if presence_threshold >= threshold:
        raise ConsistencyError(
            "setting.invalid",
            f"presence_threshold ({presence_threshold}) must be strictly lower than threshold ({threshold})",
            "Lower presence_threshold below threshold so missing frames are distinct from drifted frames.",
        )
    if not (0.0 <= color_weight <= 0.7):
        raise ConsistencyError(
            "setting.invalid",
            f"color_weight {color_weight} is outside [0, 0.7]",
            "Choose a color_weight between 0 and 0.7.",
        )
    if not (1 <= min_drift_frames <= 30):
        raise ConsistencyError(
            "setting.invalid",
            f"min_drift_frames {min_drift_frames} is outside [1, 30]",
            "Choose an integer min_drift_frames between 1 and 30.",
        )
    if not (1 <= max_contact_frames <= 16):
        raise ConsistencyError(
            "setting.invalid",
            f"max_contact_frames {max_contact_frames} is outside [1, 16]",
            "Choose an integer max_contact_frames between 1 and 16.",
        )

    return {
        "sample_rate": sample_rate,
        "threshold": threshold,
        "presence_threshold": presence_threshold,
        "color_weight": color_weight,
        "min_drift_frames": min_drift_frames,
        "max_contact_frames": max_contact_frames,
        "region": region,
    }


def _open_rgb_image(path_or_bytes: str | bytes, label: str) -> Image.Image:
    try:
        if isinstance(path_or_bytes, bytes):
            opened = Image.open(io.BytesIO(path_or_bytes))
        else:
            opened = Image.open(path_or_bytes)
        with opened as img:
            transposed = ImageOps.exif_transpose(img)
            if transposed.width <= 0 or transposed.height <= 0:
                raise ValueError("image has zero dimensions")
            if transposed.mode in ("RGBA", "LA") or (
                transposed.mode == "P" and "transparency" in transposed.info
            ):
                rgba = transposed.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (128, 128, 128, 255))
                return Image.alpha_composite(bg, rgba).convert("RGB")
            return transposed.convert("RGB")
    except Exception as exc:
        raise ConsistencyError(
            "input.invalid",
            f"could not read reference image {label}: {exc}",
            "Provide a valid PNG, JPEG, or WebP reference image.",
        ) from exc


def _load_references(
    reference_path: str, extra_archive_path: str | None, warnings: list[str]
) -> list[ReferenceItem]:
    if not reference_path or not os.path.isfile(reference_path):
        raise ConsistencyError(
            "input.missing",
            "reference image file was not found",
            "Pass a valid character reference image via the 'reference' input.",
        )
    primary_img = _open_rgb_image(reference_path, os.path.basename(reference_path))
    if min(primary_img.size) < 32:
        warnings.append(
            f"Primary reference image is small ({primary_img.width}x{primary_img.height}); "
            "higher-resolution references improve consistency accuracy."
        )
    items = [
        ReferenceItem(
            name=os.path.basename(reference_path) or "reference",
            image=primary_img,
            aspect_ratio=primary_img.width / max(1, primary_img.height),
        )
    ]

    if extra_archive_path:
        if not os.path.isfile(extra_archive_path):
            raise ConsistencyError(
                "input.missing",
                f"extra_references archive was not found: {extra_archive_path}",
                "Pass an existing ZIP archive of character reference images or omit extra_references.",
            )
        if not zipfile.is_zipfile(extra_archive_path):
            raise ConsistencyError(
                "input.invalid",
                "extra_references must be a valid ZIP archive",
                "Pack additional reference images into a standard .zip file.",
            )
        added = 0
        skipped = 0
        with zipfile.ZipFile(extra_archive_path, "r") as zf:
            for member in sorted(zf.namelist()):
                if member.endswith("/") or member.startswith("__MACOSX/"):
                    continue
                base = os.path.basename(member)
                if not base or base.startswith("."):
                    continue
                ext = os.path.splitext(base)[1].lower()
                if ext not in IMAGE_EXTENSIONS:
                    skipped += 1
                    continue
                img = _open_rgb_image(zf.read(member), member)
                if min(img.size) < 32:
                    warnings.append(
                        f"Extra reference '{base}' is small ({img.width}x{img.height})."
                    )
                items.append(
                    ReferenceItem(
                        name=base,
                        image=img,
                        aspect_ratio=img.width / max(1, img.height),
                    )
                )
                added += 1
        if added == 0:
            raise ConsistencyError(
                "input.invalid",
                "extra_references ZIP archive contains no readable image files",
                "Include at least one PNG, JPEG, or WebP image in the archive, or omit extra_references.",
            )
        if skipped > 0:
            warnings.append(
                f"Skipped {skipped} non-image file(s) in extra_references archive."
            )
    return items


def _srgb_to_lab(rgb_01: np.ndarray) -> np.ndarray:
    """Convert sRGB float32 array in [0, 1] with shape (..., 3) to approximate CIELAB."""
    linear = np.where(
        rgb_01 <= 0.04045,
        rgb_01 / 12.92,
        np.power((rgb_01 + 0.055) / 1.055, 2.4),
    )
    r, g, b = linear[..., 0], linear[..., 1], linear[..., 2]
    x = (0.4124564 * r + 0.3575761 * g + 0.1804375 * b) / 0.95047
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = (0.0193339 * r + 0.1191920 * g + 0.9503041 * b) / 1.08883

    eps = 0.008856
    kappa = 903.3

    def _f(t: np.ndarray) -> np.ndarray:
        return np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = _f(x), _f(y), _f(z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b_ch = 200.0 * (fy - fz)
    return np.stack([L, a, b_ch], axis=-1).astype(np.float32)


def _background_distance(arr_rgb: np.ndarray) -> tuple[np.ndarray, float]:
    """Compute per-pixel distance to top/bottom border background colors (handles studio & sky+ground)."""
    arr_f = arr_rgb.astype(np.float32)
    mid = arr_f.shape[0] // 2
    top_border = np.concatenate([arr_f[0, :], arr_f[:mid, 0], arr_f[:mid, -1]], axis=0)
    bot_border = np.concatenate([arr_f[-1, :], arr_f[mid:, 0], arr_f[mid:, -1]], axis=0)
    bg_top = np.median(top_border, axis=0)
    bg_bot = np.median(bot_border, axis=0)
    spread = 0.5 * (
        float(np.mean(np.abs(top_border - bg_top)))
        + float(np.mean(np.abs(bot_border - bg_bot)))
    )
    d_top = np.linalg.norm(arr_f - bg_top, axis=-1)
    d_bot = np.linalg.norm(arr_f - bg_bot, axis=-1)
    return np.minimum(d_top, d_bot), spread


def _foreground_weights(arr_rgb: np.ndarray) -> np.ndarray:
    """Downweight uniform or two-tone background borders while staying safe on busy scenes."""
    h, w, _ = arr_rgb.shape
    if h < 8 or w < 8:
        return np.ones((h, w), dtype=np.float32)
    dist, spread = _background_distance(arr_rgb)
    if spread > 30.0:
        return np.ones((h, w), dtype=np.float32)
    fg = (dist > max(20.0, spread * 1.9)).astype(np.float32)
    fg_ratio = float(fg.mean())
    if fg_ratio < 0.02 or fg_ratio > 0.95:
        return np.ones((h, w), dtype=np.float32)
    return np.where(fg > 0.5, 1.0, 0.04).astype(np.float32)


def _color_descriptor(image: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (weighted 128-bin HSV histogram, Lab mean, Lab std)."""
    thumb = image.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    arr_rgb = np.asarray(thumb, dtype=np.uint8)
    weights = _foreground_weights(arr_rgb)
    w_flat = weights.reshape(-1)
    w_sum = float(w_flat.sum()) + 1e-8

    hsv = np.asarray(thumb.convert("HSV"), dtype=np.uint8)
    h_bin = (hsv[..., 0].astype(np.int32) * 8) // 256
    s_bin = (hsv[..., 1].astype(np.int32) * 4) // 256
    v_bin = (hsv[..., 2].astype(np.int32) * 4) // 256
    bins = (h_bin * 16 + s_bin * 4 + v_bin).reshape(-1)
    hist = np.bincount(bins, weights=w_flat, minlength=128).astype(np.float32)
    hist /= float(hist.sum()) + 1e-8

    lab = _srgb_to_lab(arr_rgb.astype(np.float32) / 255.0).reshape(-1, 3)
    lab_mean = (lab * w_flat[:, None]).sum(axis=0) / w_sum
    lab_var = (((lab - lab_mean[None, :]) ** 2) * w_flat[:, None]).sum(axis=0) / w_sum
    lab_std = np.sqrt(np.maximum(lab_var, 0.0)).astype(np.float32)
    return hist, lab_mean.astype(np.float32), lab_std


def _compare_color(
    hist_a: np.ndarray,
    mean_a: np.ndarray,
    std_a: np.ndarray,
    hist_b: np.ndarray,
    mean_b: np.ndarray,
    std_b: np.ndarray,
) -> float:
    bhattacharyya = float(np.sum(np.sqrt(np.maximum(hist_a * hist_b, 0.0))))
    delta_mean = float(np.linalg.norm(mean_a - mean_b))
    delta_std = float(np.linalg.norm(std_a - std_b))
    lab_sim = math.exp(-(delta_mean + 0.5 * delta_std) / 26.0)
    score = 0.65 * (bhattacharyya ** 1.35) + 0.35 * lab_sim
    return float(max(0.0, min(1.0, score)))


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 1e-8 else 0.0


def _foreground_box(frame: Image.Image) -> tuple[float, float, float, float] | None:
    """Detect a contrasting foreground subject bounding box on uniform or two-tone backgrounds."""
    thumb = frame.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(thumb, dtype=np.uint8)
    dist, spread = _background_distance(arr)
    if spread > 32.0:
        return None
    mask = dist > max(20.0, spread * 1.9)
    ys, xs = np.where(mask)
    if len(xs) < 12:
        return None
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw = (x2 - x1) / 64.0
    bh = (y2 - y1) / 64.0
    area = bw * bh
    if area < 0.02 or area > 0.90:
        return None
    pad_x = bw * 0.12
    pad_y = bh * 0.12
    nx1 = max(0.0, x1 / 64.0 - pad_x)
    ny1 = max(0.0, y1 / 64.0 - pad_y)
    nx2 = min(1.0, x2 / 64.0 + pad_x)
    ny2 = min(1.0, y2 / 64.0 + pad_y)
    return (nx1, ny1, nx2 - nx1, ny2 - ny1)


def _candidate_boxes(
    frame: Image.Image, fixed_region: tuple[float, float, float, float] | None
) -> list[tuple[float, float, float, float]]:
    if fixed_region is not None:
        return [fixed_region]
    raw: list[tuple[float, float, float, float]] = [(0.0, 0.0, 1.0, 1.0)]
    fg = _foreground_box(frame)
    if fg is not None:
        raw.append(fg)
    raw.extend(
        [
            (0.15, 0.08, 0.70, 0.84),
            (0.0, 0.05, 0.56, 0.90),
            (0.44, 0.05, 0.56, 0.90),
        ]
    )
    unique: list[tuple[float, float, float, float]] = []
    for box in raw:
        if all(_box_iou(box, prev) < 0.82 for prev in unique):
            unique.append(box)
    return unique


def _crop_norm(image: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    w, h = image.size
    x1 = max(0, min(w - 1, int(round(box[0] * w))))
    y1 = max(0, min(h - 1, int(round(box[1] * h))))
    x2 = max(x1 + 1, min(w, int(round((box[0] + box[2]) * w))))
    y2 = max(y1 + 1, min(h, int(round((box[1] + box[3]) * h))))
    return image.crop((x1, y1, x2, y2))


def _sample_video_frames(
    video_path: str, sample_rate: float
) -> tuple[list[tuple[int, float, Image.Image]], dict]:
    """Decode and sample frames from a video at sample_rate fps using PyAV."""
    if not video_path or not os.path.isfile(video_path):
        raise ConsistencyError(
            "input.missing",
            "input video file was not found",
            "Pass a valid video file via the 'video' input.",
        )
    import av

    try:
        container = av.open(video_path)
    except Exception as exc:
        raise ConsistencyError(
            "input.invalid",
            f"could not open video file: {exc}",
            "Provide a valid MP4, MKV, MOV, or WebM video file.",
        ) from exc

    sampled: list[tuple[int, float, Image.Image]] = []
    with container:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise ConsistencyError(
                "input.invalid",
                "input file contains no video stream",
                "Provide a file with at least one decodable video track.",
            )
        stream = video_streams[0]
        avg_fps = float(stream.average_rate) if stream.average_rate else 24.0
        if avg_fps <= 0.0:
            avg_fps = 24.0
        time_base = float(stream.time_base) if stream.time_base else (1.0 / avg_fps)

        interval = 1.0 / sample_rate
        next_sample_time = 0.0
        origin = None
        last_time = 0.0
        total_decoded = 0
        width, height = 0, 0

        for idx, frame in enumerate(container.decode(stream)):
            total_decoded += 1
            if width == 0:
                width, height = frame.width, frame.height
            if frame.pts is not None:
                # Report times from the first picture, even if the stream starts at a nonzero PTS.
                if origin is None:
                    origin = frame.pts * time_base - idx / avg_fps
                t_sec = float(frame.pts * time_base - origin)
            else:
                t_sec = idx / avg_fps
            if t_sec < 0.0:
                t_sec = idx / avg_fps
            last_time = max(last_time, t_sec)
            if idx == 0 or t_sec + 1e-6 >= next_sample_time:
                pil_frame = frame.to_image().convert("RGB")
                sampled.append((idx, round(t_sec, 3), pil_frame))
                while next_sample_time <= t_sec + 1e-6:
                    next_sample_time += interval

        if total_decoded == 0 or not sampled:
            raise ConsistencyError(
                "input.invalid",
                "video contains no decodable frames",
                "Re-encode or provide a non-empty video with valid video frames.",
            )
        duration = round(max(last_time + (1.0 / avg_fps), sampled[-1][1]), 3)
        meta = {
            "width": width,
            "height": height,
            "fps": round(avg_fps, 3),
            "duration_seconds": duration,
            "total_frames_decoded": total_decoded,
        }
    return sampled, meta


def _group_ranges(
    frames: list[dict], target_status: str, min_frames: int, sample_interval: float
) -> list[dict]:
    ranges: list[dict] = []
    run: list[dict] = []

    def _flush() -> None:
        if len(run) >= min_frames:
            start_s = run[0]["time_seconds"]
            end_s = round(run[-1]["time_seconds"] + sample_interval, 3)
            scores = [f["combined_score"] for f in run]
            reasons_set: list[str] = []
            for f in run:
                for r in f["reasons"]:
                    if r not in reasons_set:
                        reasons_set.append(r)
            ranges.append(
                {
                    "start_seconds": start_s,
                    "end_seconds": end_s,
                    "duration_seconds": round(max(0.0, end_s - start_s), 3),
                    "frame_count": len(run),
                    "min_score": round(min(scores), 4),
                    "mean_score": round(sum(scores) / len(scores), 4),
                    "reasons": reasons_set,
                }
            )

    for entry in frames:
        if entry["status"] == target_status:
            run.append(entry)
        else:
            _flush()
            run = []
    _flush()
    return ranges


def _render_contact_sheet(
    primary_ref: Image.Image,
    sampled_frames: list[tuple[int, float, Image.Image]],
    frame_reports: list[dict],
    settings: dict,
    overall_score: float,
    output_path: str,
) -> tuple[int, int]:
    """Render a dark-slate visual summary PNG with reference, timeline, and worst frames."""
    width = 960
    pad = 16
    header_h = 54
    timeline_h = 150

    max_cards = settings["max_contact_frames"]
    # Pick lowest-scoring frames (prioritizing missing/drifted, then lowest consistent)
    indexed = list(enumerate(frame_reports))
    indexed.sort(key=lambda pair: (pair[1]["combined_score"], pair[1]["time_seconds"]))
    chosen = indexed[:max_cards]

    cols = 3
    rows = max(1, math.ceil(len(chosen) / cols))
    card_w = (width - pad * (cols + 1)) // cols
    thumb_h = 155
    card_h = thumb_h + 52
    grid_top = header_h + timeline_h + pad * 2
    height = grid_top + rows * (card_h + pad) + pad

    canvas = Image.new("RGB", (width, height), (18, 22, 29))
    draw = ImageDraw.Draw(canvas)

    # Header bar
    draw.rectangle([0, 0, width, header_h], fill=(27, 33, 44))
    consistent_n = sum(1 for f in frame_reports if f["status"] == "consistent")
    drifted_n = sum(1 for f in frame_reports if f["status"] == "drifted")
    missing_n = sum(1 for f in frame_reports if f["status"] == "missing")
    header_text = (
        f"Character Consistency Report  |  Overall: {overall_score:.2f}  |  "
        f"OK: {consistent_n}  Drift: {drifted_n}  Missing: {missing_n}"
    )
    draw.text((pad, 19), header_text, fill=(235, 240, 248))

    # Reference thumbnail on left of timeline band
    band_top = header_h + pad
    ref_box_w = 136
    draw.rectangle(
        [pad, band_top, pad + ref_box_w, band_top + timeline_h],
        fill=(28, 34, 46),
        outline=(65, 76, 96),
    )
    ref_thumb = ImageOps.contain(primary_ref, (ref_box_w - 12, timeline_h - 28))
    rx = pad + (ref_box_w - ref_thumb.width) // 2
    ry = band_top + 6 + (timeline_h - 28 - ref_thumb.height) // 2
    canvas.paste(ref_thumb, (rx, ry))
    draw.text((pad + 8, band_top + timeline_h - 18), "Reference", fill=(180, 192, 210))

    # Timeline chart on right of reference thumbnail
    chart_x1 = pad * 2 + ref_box_w
    chart_x2 = width - pad
    chart_y1 = band_top
    chart_y2 = band_top + timeline_h
    draw.rectangle([chart_x1, chart_y1, chart_x2, chart_y2], fill=(24, 29, 39), outline=(65, 76, 96))

    plot_x1, plot_y1 = chart_x1 + 38, chart_y1 + 14
    plot_x2, plot_y2 = chart_x2 - 14, chart_y2 - 24
    pw = max(1, plot_x2 - plot_x1)
    ph = max(1, plot_y2 - plot_y1)

    def _y_for(score: float) -> int:
        return int(round(plot_y2 - max(0.0, min(1.0, score)) * ph))

    # Threshold & presence lines
    th_y = _y_for(settings["threshold"])
    pr_y = _y_for(settings["presence_threshold"])
    draw.line([(plot_x1, th_y), (plot_x2, th_y)], fill=(235, 175, 58), width=1)
    draw.line([(plot_x1, pr_y), (plot_x2, pr_y)], fill=(224, 82, 82), width=1)
    draw.text((chart_x1 + 5, th_y - 6), f"{settings['threshold']:.2f}", fill=(235, 175, 58))
    draw.text((chart_x1 + 5, pr_y - 6), f"{settings['presence_threshold']:.2f}", fill=(224, 82, 82))

    # Plot scores
    n_pts = len(frame_reports)
    pts: list[tuple[int, int]] = []
    for idx, entry in enumerate(frame_reports):
        px = plot_x1 + int(round((idx / max(1, n_pts - 1)) * pw)) if n_pts > 1 else (plot_x1 + pw // 2)
        py = _y_for(entry["combined_score"])
        pts.append((px, py))
    if len(pts) >= 2:
        draw.line(pts, fill=(96, 185, 255), width=2)
    for (px, py), entry in zip(pts, frame_reports):
        color = (
            (84, 206, 132)
            if entry["status"] == "consistent"
            else (242, 182, 68)
            if entry["status"] == "drifted"
            else (232, 86, 86)
        )
        draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=color)

    t_start = frame_reports[0]["time_seconds"] if frame_reports else 0.0
    t_end = frame_reports[-1]["time_seconds"] if frame_reports else 0.0
    draw.text((plot_x1, plot_y2 + 6), f"t={t_start:.1f}s", fill=(160, 172, 190))
    draw.text((plot_x2 - 52, plot_y2 + 6), f"t={t_end:.1f}s", fill=(160, 172, 190))
    draw.text((plot_x1 + pw // 2 - 58, chart_y1 + 2), "Similarity Timeline", fill=(180, 192, 210))

    # Frame cards
    status_colors = {
        "consistent": (84, 206, 132),
        "drifted": (242, 182, 68),
        "missing": (232, 86, 86),
    }
    for card_idx, (frame_pos, entry) in enumerate(chosen):
        r = card_idx // cols
        c = card_idx % cols
        cx = pad + c * (card_w + pad)
        cy = grid_top + r * (card_h + pad)
        accent = status_colors.get(entry["status"], (160, 170, 185))
        draw.rectangle([cx, cy, cx + card_w, cy + card_h], fill=(27, 33, 44), outline=accent, width=2)

        pil_frame = sampled_frames[frame_pos][2].copy()
        # Draw matched region box on frame before resizing
        bx, by, bw, bh = entry["matched_box"]
        if bw < 0.99 or bh < 0.99:
            fdraw = ImageDraw.Draw(pil_frame)
            fw, fh = pil_frame.size
            fdraw.rectangle(
                [int(bx * fw), int(by * fh), int((bx + bw) * fw), int((by + bh) * fh)],
                outline=accent,
                width=max(2, fw // 120),
            )
        thumb = ImageOps.contain(pil_frame, (card_w - 12, thumb_h - 8))
        tx = cx + (card_w - thumb.width) // 2
        ty = cy + 6 + (thumb_h - 8 - thumb.height) // 2
        canvas.paste(thumb, (tx, ty))

        line1 = f"t={entry['time_seconds']:.2f}s  [{entry['status'].upper()}]  score={entry['combined_score']:.2f}"
        line2 = f"vis={entry['embedding_score']:.2f}  col={entry['color_score']:.2f}"
        if entry["reasons"]:
            line2 += f"  ({entry['reasons'][0]})"
        draw.text((cx + 8, cy + thumb_h + 6), line1[:42], fill=accent)
        draw.text((cx + 8, cy + thumb_h + 26), line2[:44], fill=(195, 205, 220))

    canvas.save(output_path, format="PNG")
    return width, height


def analyze_character_consistency(
    video_path: str,
    reference_path: str,
    output_dir: str,
    settings_raw: dict,
    extra_references_path: str | None = None,
    embedder=None,
) -> dict:
    """Run full character consistency analysis and write report.json + contact-sheet.png."""
    settings = _validate_settings(settings_raw or {})
    warnings: list[str] = []

    references = _load_references(reference_path, extra_references_path, warnings)
    sampled_frames, video_meta = _sample_video_frames(video_path, settings["sample_rate"])
    if len(sampled_frames) < 2:
        warnings.append(
            "Only one frame was sampled from the video; increase sample_rate for finer temporal coverage."
        )

    active_embedder = embedder if embedder is not None else _load_embedder()

    # Embed and extract color descriptors for all reference images
    ref_embeddings = active_embedder.embed([ref.image for ref in references])
    for ref, emb in zip(references, ref_embeddings):
        ref.embedding = emb
        ref.color_hist, ref.lab_mean, ref.lab_std = _color_descriptor(ref.image)

    # Collect candidate crops across all sampled frames and embed in batches
    all_crops: list[Image.Image] = []
    frame_candidate_slices: list[tuple[int, int, list[tuple[float, float, float, float]]]] = []
    for _idx, _t, pil_frame in sampled_frames:
        boxes = _candidate_boxes(pil_frame, settings["region"])
        start_i = len(all_crops)
        for box in boxes:
            all_crops.append(_crop_norm(pil_frame, box))
        frame_candidate_slices.append((start_i, len(all_crops), boxes))

    crop_embeddings = active_embedder.embed(all_crops)
    ref_matrix = np.stack([ref.embedding for ref in references], axis=0)  # [R, D]

    threshold = settings["threshold"]
    presence_threshold = settings["presence_threshold"]
    color_weight = settings["color_weight"]

    frame_reports: list[dict] = []
    for (frame_idx, t_sec, pil_frame), (start_i, end_i, boxes) in zip(
        sampled_frames, frame_candidate_slices
    ):
        cand_embs = crop_embeddings[start_i:end_i]  # [C, D]
        sims = np.matmul(cand_embs, ref_matrix.T)  # [C, R]
        best_flat = int(np.argmax(sims))
        best_c, best_r = divmod(best_flat, len(references))
        raw_cos = float(sims[best_c, best_r])
        embedding_score = max(0.0, min(1.0, raw_cos))

        matched_box = boxes[best_c]
        matched_crop = all_crops[start_i + best_c]
        matched_ref = references[best_r]

        c_hist, c_mean, c_std = _color_descriptor(matched_crop)
        color_score = _compare_color(
            c_hist,
            c_mean,
            c_std,
            matched_ref.color_hist,
            matched_ref.lab_mean,
            matched_ref.lab_std,
        )
        combined_score = (1.0 - color_weight) * embedding_score + color_weight * color_score

        reasons: list[str] = []
        if embedding_score < presence_threshold:
            status = "missing"
            reasons.append("character_not_found")
        elif combined_score < threshold:
            status = "drifted"
            if embedding_score < threshold:
                reasons.append("appearance_shift")
            if color_weight > 0.0 and color_score < threshold:
                reasons.append("color_palette_shift")
            if matched_box != (0.0, 0.0, 1.0, 1.0):
                crop_aspect = matched_crop.width / max(1, matched_crop.height)
                ratio = crop_aspect / max(1e-3, matched_ref.aspect_ratio)
                if abs(math.log(max(1e-3, ratio))) > 0.45:
                    reasons.append("proportion_shift")
            if not reasons:
                reasons.append("appearance_shift")
        else:
            status = "consistent"

        frame_reports.append(
            {
                "frame_index": frame_idx,
                "time_seconds": t_sec,
                "status": status,
                "combined_score": round(combined_score, 4),
                "embedding_score": round(embedding_score, 4),
                "color_score": round(color_score, 4),
                "best_reference": matched_ref.name,
                "matched_box": [round(v, 4) for v in matched_box],
                "reasons": reasons,
            }
        )

    sample_interval = 1.0 / settings["sample_rate"]
    drift_ranges = _group_ranges(
        frame_reports, "drifted", settings["min_drift_frames"], sample_interval
    )
    missing_ranges = _group_ranges(frame_reports, "missing", 1, sample_interval)

    present_scores = [f["combined_score"] for f in frame_reports if f["status"] != "missing"]
    missing_frames = [f["frame_index"] for f in frame_reports if f["status"] == "missing"]
    drifted_frames = [f["frame_index"] for f in frame_reports if f["status"] == "drifted"]
    consistent_frames = [f["frame_index"] for f in frame_reports if f["status"] == "consistent"]

    if not present_scores:
        overall_score = 0.0
        warnings.append(
            "Character was not detected in any sampled frame above presence_threshold."
        )
    else:
        present_ratio = len(present_scores) / len(frame_reports)
        mean_present = sum(present_scores) / len(present_scores)
        overall_score = round(mean_present * (0.5 + 0.5 * present_ratio), 4)

    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "consistency-report.json")
    contact_path = os.path.join(output_dir, "contact-sheet.png")

    report = {
        "video": video_meta,
        "references": [
            {"name": ref.name, "width": ref.image.width, "height": ref.image.height}
            for ref in references
        ],
        "settings": {
            "sample_rate": settings["sample_rate"],
            "threshold": threshold,
            "presence_threshold": presence_threshold,
            "color_weight": color_weight,
            "min_drift_frames": settings["min_drift_frames"],
            "region": list(settings["region"]) if settings["region"] else None,
            "max_contact_frames": settings["max_contact_frames"],
        },
        "summary": {
            "overall_score": overall_score,
            "sampled_frames": len(frame_reports),
            "consistent_frames": len(consistent_frames),
            "drifted_frames": len(drifted_frames),
            "missing_frames": len(missing_frames),
            "consistency_ratio": round(len(consistent_frames) / len(frame_reports), 4),
            "drift_range_count": len(drift_ranges),
            "missing_range_count": len(missing_ranges),
            "min_score": round(min(f["combined_score"] for f in frame_reports), 4),
            "max_score": round(max(f["combined_score"] for f in frame_reports), 4),
        },
        "drift_ranges": drift_ranges,
        "missing_ranges": missing_ranges,
        "missing_frame_indices": missing_frames,
        "frames": frame_reports,
        "warnings": warnings,
    }

    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    sheet_w, sheet_h = _render_contact_sheet(
        references[0].image,
        sampled_frames,
        frame_reports,
        settings,
        overall_score,
        contact_path,
    )

    return {
        "outputs": {
            "report": {
                "path": report_path,
                "format": "json",
                "props": {
                    "overall_score": overall_score,
                    "sampled_frames": len(frame_reports),
                    "drift_range_count": len(drift_ranges),
                    "missing_frames": len(missing_frames),
                },
            },
            "contact_sheet": {
                "path": contact_path,
                "format": "png",
                "props": {
                    "width": sheet_w,
                    "height": sheet_h,
                    "mode": "RGB",
                },
            },
        }
    }
