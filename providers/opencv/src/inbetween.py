"""2D animation in-between frame generation using bidirectional dense optical flow."""
import json
import math
import os
import re
import subprocess
import zipfile

import cv2
import imageio_ffmpeg
import numpy as np

IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"})
MAX_KEYFRAMES = 200
MAX_OUTPUT_FRAMES = 2000
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_SIDE = 4096
MAX_PIXELS = 16 * 1024 * 1024
MIN_SIDE = 8
ZIP_FIXED_TIME = (2020, 1, 1, 0, 0, 0)
# Upper bound on the decoded size of all key drawings together (width x height x 4 bytes each).
MAX_TOTAL_DECODED_BYTES = 2 * 1024 * 1024 * 1024

NAMED_BEZIERS = {
    "linear": (0.0, 0.0, 1.0, 1.0),
    "ease-in": (0.42, 0.0, 1.0, 1.0),
    "ease-out": (0.0, 0.0, 0.58, 1.0),
    "ease-in-out": (0.42, 0.0, 0.58, 1.0),
}


class Unreadable(Exception):
    """Raised when the input archive or an image inside it cannot be decoded."""


class Unsuitable(Exception):
    """Raised when keyframes do not meet interpolation requirements."""
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _natural_key(name):
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def _is_safe_member(name):
    if not name or name.startswith("/") or name.startswith("\\"):
        return False
    norm = name.replace("\\", "/")
    if re.match(r"^[A-Za-z]:", norm):
        return False
    parts = [p for p in norm.split("/") if p]
    return ".." not in parts


def _to_bgra8(image, filename):
    if image is None or image.size == 0:
        raise Unreadable(f"could not decode image {filename!r}")
    if image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif np.issubdtype(image.dtype, np.floating):
        image = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        alpha = np.full(image.shape, 255, dtype=np.uint8)
        return np.dstack([bgr, alpha])
    channels = image.shape[2]
    if channels == 1:
        bgr = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
        return np.dstack([bgr, alpha])
    if channels == 2:
        bgr = cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
        return np.dstack([bgr, image[:, :, 1]])
    if channels == 3:
        alpha = np.full(image.shape[:2], 255, dtype=np.uint8)
        return np.dstack([image, alpha])
    if channels == 4:
        return image.copy()
    raise Unreadable(f"unsupported channel count ({channels}) in {filename!r}")


def _header_dimensions(raw):
    """Return (width, height) from a PNG, BMP or JPEG header without decoding pixels, or None."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        return int.from_bytes(raw[16:20], "big"), int.from_bytes(raw[20:24], "big")
    if len(raw) >= 26 and raw[:2] == b"BM":
        width = int.from_bytes(raw[18:22], "little", signed=True)
        height = int.from_bytes(raw[22:26], "little", signed=True)
        if width > 0 and height != 0:
            return width, abs(height)
        return None
    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        pos = 2
        while pos + 4 <= len(raw):
            if raw[pos] != 0xFF:
                return None
            marker = raw[pos + 1]
            if marker == 0xFF:
                pos += 1
                continue
            if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
                pos += 2
                continue
            if marker in (0xDA, 0xD9):
                return None
            seg_len = int.from_bytes(raw[pos + 2:pos + 4], "big")
            if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                if pos + 9 > len(raw):
                    return None
                height = int.from_bytes(raw[pos + 5:pos + 7], "big")
                width = int.from_bytes(raw[pos + 7:pos + 9], "big")
                return (width, height) if width and height else None
            if seg_len < 2:
                return None
            pos += 2 + seg_len
    return None


def _check_dimensions(width, height, filename):
    if width < MIN_SIDE or height < MIN_SIDE:
        raise Unsuitable(
            f"keyframe {filename!r} is too small ({width}x{height}; minimum is {MIN_SIDE}x{MIN_SIDE})",
            "supply key drawings that are at least 8x8 pixels",
        )
    if width > MAX_SIDE or height > MAX_SIDE or width * height > MAX_PIXELS:
        raise Unsuitable(
            f"keyframe {filename!r} is too large ({width}x{height}; limit is {MAX_SIDE}px per side and 16M pixels)",
            "downscale the key drawings before interpolating",
        )


def _too_much_decoded(total_pixels):
    decoded_bytes = total_pixels * 4
    if decoded_bytes > MAX_TOTAL_DECODED_BYTES:
        raise Unsuitable(
            f"the key drawings decode to about {decoded_bytes / (1024 * 1024):.0f} MiB in total, "
            f"exceeding the {MAX_TOTAL_DECODED_BYTES // (1024 * 1024)} MiB limit",
            "downscale the key drawings or split the sequence into smaller archives",
        )


class KeyframeArchive:
    """Validated key drawings in a ZIP archive, decoded one at a time on demand.

    Only the archive index is kept in memory; callers decode the one or two key
    drawings they currently need, so memory does not grow with the key count.
    """

    def __init__(self, archive_path):
        if not os.path.isfile(archive_path):
            raise Unreadable(f"archive not found: {archive_path}")
        try:
            self._zf = zipfile.ZipFile(archive_path, "r")
        except (zipfile.BadZipFile, OSError) as exc:
            raise Unreadable(f"input is not a valid ZIP archive: {exc}") from exc
        try:
            self._index()
        except BaseException:
            self._zf.close()
            raise

    def close(self):
        self._zf.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

    def _index(self):
        infos = [info for info in self._zf.infolist() if not info.is_dir()]
        for info in infos:
            if not _is_safe_member(info.filename):
                raise Unsuitable(
                    f"archive contains unsafe member path {info.filename!r}",
                    "re-pack the keyframes with relative filenames only",
                )
        image_infos = []
        for info in infos:
            norm = info.filename.replace("\\", "/")
            parts = [p for p in norm.split("/") if p]
            if not parts or parts[0] == "__MACOSX" or any(p.startswith(".") for p in parts):
                continue
            ext = os.path.splitext(parts[-1])[1].lower()
            if ext in IMAGE_EXTENSIONS:
                image_infos.append(info)

        image_infos.sort(key=lambda i: _natural_key(i.filename))
        if len(image_infos) < 2:
            raise Unsuitable(
                f"found {len(image_infos)} key drawing(s); at least 2 are required",
                "pack two or more keyframe drawings (PNG, JPEG, WebP, TIFF, or BMP) into a ZIP archive",
            )
        if len(image_infos) > MAX_KEYFRAMES:
            raise Unsuitable(
                f"archive has {len(image_infos)} keyframes, exceeding the limit of {MAX_KEYFRAMES}",
                "split the sequence into shorter batches of at most 200 keyframes",
            )

        total_bytes = 0
        for info in image_infos:
            if info.file_size > MAX_MEMBER_BYTES:
                raise Unsuitable(
                    f"keyframe {info.filename!r} is too large ({info.file_size} bytes)",
                    "resize keyframes or compress them as PNG before packing",
                )
            total_bytes += info.file_size
            if total_bytes > MAX_TOTAL_BYTES:
                raise Unsuitable(
                    "total uncompressed archive size exceeds the 256 MB limit",
                    "reduce keyframe resolution or split the sequence into smaller archives",
                )

        # Check the total decoded size from image headers before any key drawing is decoded,
        # so an oversized sequence is refused without decoding (or retaining) the remaining keys.
        header_pixels = 0
        headers_complete = True
        for info in image_infos:
            with self._zf.open(info) as member:
                head = member.read(65536)
            dims = _header_dimensions(head)
            if dims is None:
                headers_complete = False
                continue
            header_pixels += dims[0] * dims[1]
            _too_much_decoded(header_pixels)

        self.infos = image_infos
        self.names = [info.filename for info in image_infos]
        self._check_headers_complete = not headers_complete

    def __len__(self):
        return len(self.infos)

    def read_raw(self, index):
        info = self.infos[index]
        raw = self._zf.read(info)
        if len(raw) > MAX_MEMBER_BYTES:
            raise Unsuitable(
                f"keyframe {info.filename!r} exceeds the per-file size limit",
                "resize keyframes before packing",
            )
        return raw

    def decode(self, index, raw=None):
        """Decode one key drawing to BGRA8 and check its per-image size limits."""
        filename = self.names[index]
        if raw is None:
            raw = self.read_raw(index)
        decoded = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        bgra = _to_bgra8(decoded, filename)
        height, width = bgra.shape[:2]
        _check_dimensions(width, height, filename)
        return bgra

    def inspect(self):
        """Decode every key once, one at a time, to validate sizes and gather sequence-wide facts.

        Returns (width, height, has_alpha, matte, warnings). No decoded key is kept.
        """
        expected_shape = None
        first_name = None
        has_alpha = False
        lumas = []
        warnings = []
        total_pixels = 0
        for index, filename in enumerate(self.names):
            bgra = self.decode(index)
            height, width = bgra.shape[:2]
            if expected_shape is None:
                expected_shape = (height, width)
                first_name = filename
            elif (height, width) != expected_shape:
                eh, ew = expected_shape
                raise Unsuitable(
                    f"keyframe {filename!r} is {width}x{height}, which does not match {first_name!r} ({ew}x{eh})",
                    "align all keyframes onto one shared canvas first (for example with animation.frames.align)",
                )
            if self._check_headers_complete:
                total_pixels += width * height
                _too_much_decoded(total_pixels)
            alpha = bgra[:, :, 3]
            if int(alpha.min()) < 255:
                has_alpha = True
            if int(alpha.max()) == 0:
                warnings.append(f"Keyframe {index + 1} ({filename}) is completely transparent with no visible pixels.")
            mask = alpha > 16
            if np.any(mask):
                bgr = bgra[:, :, :3][mask].astype(np.float32)
                luma = 0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]
                lumas.append(float(luma.mean()))
            del bgra, alpha, mask
        height, width = expected_shape
        if not has_alpha or not lumas:
            matte = 255
        else:
            matte = 255 if (sum(lumas) / len(lumas)) < 160.0 else 0
        return width, height, has_alpha, matte, warnings


def parse_bezier(text):
    """Parse four comma-separated cubic Bezier control points x1,y1,x2,y2 in [0, 1]."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("custom_bezier must be four comma-separated numbers like '0.42,0,0.58,1'")
    parts = [p.strip() for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError(f"custom_bezier expects 4 numbers (x1,y1,x2,y2), got {len(parts)}")
    vals = []
    for p in parts:
        try:
            v = float(p)
        except ValueError as exc:
            raise ValueError(f"custom_bezier contains non-numeric value {p!r}") from exc
        if not math.isfinite(v) or v < 0.0 or v > 1.0:
            raise ValueError(f"custom_bezier values must be finite numbers in 0..1, got {v}")
        vals.append(v)
    return tuple(vals)


def eval_cubic_bezier(u, x1, y1, x2, y2):
    """Evaluate cubic Bezier easing curve y(x=u) for u in [0, 1]."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    if (x1, y1, x2, y2) == (0.0, 0.0, 1.0, 1.0):
        return float(u)

    def bezier(s, p1, p2):
        inv = 1.0 - s
        return 3.0 * inv * inv * s * p1 + 3.0 * inv * s * s * p2 + s * s * s

    def dbezier(s, p1, p2):
        inv = 1.0 - s
        return 3.0 * inv * inv * p1 + 6.0 * inv * s * (p2 - p1) + 3.0 * s * s * (1.0 - p2)

    lo, hi, s = 0.0, 1.0, u
    for _ in range(8):
        err = bezier(s, x1, x2) - u
        if abs(err) < 1e-7:
            break
        slope = dbezier(s, x1, x2)
        if abs(slope) < 1e-6:
            break
        candidate = s - err / slope
        if lo < candidate < hi:
            s = candidate
        else:
            break
    if abs(bezier(s, x1, x2) - u) >= 1e-6:
        lo, hi = 0.0, 1.0
        for _ in range(32):
            s = 0.5 * (lo + hi)
            if bezier(s, x1, x2) < u:
                lo = s
            else:
                hi = s
    return float(max(0.0, min(1.0, bezier(s, y1, y2))))


def easing_values(count, easing, custom_bezier):
    """Return list of (u, t) timing pairs for count in-betweens."""
    if easing == "custom":
        x1, y1, x2, y2 = parse_bezier(custom_bezier)
    elif easing in NAMED_BEZIERS:
        x1, y1, x2, y2 = NAMED_BEZIERS[easing]
    else:
        raise ValueError(f"unsupported easing {easing!r}")
    out = []
    for idx in range(1, count + 1):
        u = idx / (count + 1)
        t = eval_cubic_bezier(u, x1, y1, x2, y2)
        out.append((u, t))
    return out


def _choose_matte_value(frames_bgra):
    """Pick a high-contrast background luminance (255 or 0) for transparent line art."""
    lumas = []
    for bgra in frames_bgra:
        mask = bgra[:, :, 3] > 16
        if np.any(mask):
            bgr = bgra[:, :, :3][mask].astype(np.float32)
            luma = 0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]
            lumas.append(float(luma.mean()))
    if not lumas:
        return 255
    return 255 if (sum(lumas) / len(lumas)) < 160.0 else 0


def _to_flow_gray(bgra, matte):
    """Composite BGRA onto a high-contrast matte and convert to 8-bit grayscale for optical flow."""
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    bgr = bgra[:, :, :3].astype(np.float32)
    comp = bgr * alpha + float(matte) * (1.0 - alpha)
    gray = 0.114 * comp[:, :, 0] + 0.587 * comp[:, :, 1] + 0.299 * comp[:, :, 2]
    return np.clip(np.round(gray), 0, 255).astype(np.uint8)


def _dis_flow(gray0, gray1, quality):
    """Compute dense optical flow from gray0 to gray1 using DIS (or Farneback for tiny frames)."""
    height, width = gray0.shape[:2]
    if min(height, width) < 16:
        return cv2.calcOpticalFlowFarneback(
            gray0, gray1, None, 0.5, 2, 7, 3, 5, 1.1, 0
        ).astype(np.float32)

    if quality == "fast":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_ULTRAFAST)
        dis.setUseSpatialPropagation(True)
    elif quality == "accurate":
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        dis.setPatchSize(8)
        dis.setPatchStride(3)
        dis.setGradientDescentIterations(25)
        dis.setVariationalRefinementIterations(6)
        dis.setUseSpatialPropagation(True)
    else:
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setVariationalRefinementIterations(3)
        dis.setUseSpatialPropagation(True)

    return dis.calc(gray0, gray1, None).astype(np.float32)


def _estimate_coarse_shift(gray0, gray1, bgra0, bgra1, has_alpha, matte):
    """Estimate a coarse global translation (dx, dy) for large 2D subject jumps."""
    if has_alpha:
        a0 = bgra0[:, :, 3].astype(np.float32)
        a1 = bgra1[:, :, 3].astype(np.float32)
        s0, s1 = float(a0.sum()), float(a1.sum())
        if s0 > 1e-3 and s1 > 1e-3:
            h, w = a0.shape
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            dx = float((xx * a1).sum() / s1 - (xx * a0).sum() / s0)
            dy = float((yy * a1).sum() / s1 - (yy * a0).sum() / s0)
            return dx, dy
    bg = float(np.median(np.concatenate([gray0[0], gray0[-1], gray0[:, 0], gray0[:, -1]])))
    f0 = np.abs(gray0.astype(np.float32) - bg)
    f1 = np.abs(gray1.astype(np.float32) - bg)
    if float(f0.max()) > 1.0 and float(f1.max()) > 1.0:
        (dx, dy), response = cv2.phaseCorrelate(f0, f1)
        if response > 0.15:
            return float(dx), float(dy)
    return 0.0, 0.0


def _shift_image(img, dx, dy, border_val):
    height, width = img.shape[:2]
    mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        img, mat, (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_val,
    )


def _compute_bidirectional_flow(gray0, gray1, bgra0, bgra1, has_alpha, matte, quality, mask0, mask1):
    """Compute bidirectional flow, automatically testing a coarse-shift initialization for large 2D jumps."""
    fwd_direct = _dis_flow(gray0, gray1, quality)
    bwd_direct = _dis_flow(gray1, gray0, quality)
    rel_f0, rel_b0, stats0 = _consistency_and_metrics(gray0, gray1, fwd_direct, bwd_direct, mask0, mask1)

    dx, dy = _estimate_coarse_shift(gray0, gray1, bgra0, bgra1, has_alpha, matte)
    if math.hypot(dx, dy) < 6.0:
        return fwd_direct, bwd_direct, rel_f0, rel_b0, stats0

    # Shift key1 back onto key0 to let DIS solve only the local deformation, then add the global shift.
    shifted1 = _shift_image(gray1, -dx, -dy, float(matte))
    res_fwd = _dis_flow(gray0, shifted1, quality)
    fwd_coarse = res_fwd.copy()
    fwd_coarse[:, :, 0] += dx
    fwd_coarse[:, :, 1] += dy

    shifted0 = _shift_image(gray0, dx, dy, float(matte))
    res_bwd = _dis_flow(gray1, shifted0, quality)
    bwd_coarse = res_bwd.copy()
    bwd_coarse[:, :, 0] -= dx
    bwd_coarse[:, :, 1] -= dy

    rel_f1, rel_b1, stats1 = _consistency_and_metrics(gray0, gray1, fwd_coarse, bwd_coarse, mask0, mask1)
    if stats1["confidence"] > stats0["confidence"] + 0.02:
        return fwd_coarse, bwd_coarse, rel_f1, rel_b1, stats1
    return fwd_direct, bwd_direct, rel_f0, rel_b0, stats0


def _consistency_and_metrics(gray0, gray1, flow_fwd, flow_bwd, mask0, mask1):
    """Measure forward-backward flow consistency, occlusion reliability, and motion statistics."""
    height, width = gray0.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)

    map_x = grid_x + flow_fwd[:, :, 0]
    map_y = grid_y + flow_fwd[:, :, 1]
    bwd_at_fwd = cv2.remap(flow_bwd, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err_fwd = np.linalg.norm(flow_fwd + bwd_at_fwd, axis=2)
    oob_fwd = (map_x < 0) | (map_x > width - 1) | (map_y < 0) | (map_y > height - 1)

    map_bx = grid_x + flow_bwd[:, :, 0]
    map_by = grid_y + flow_bwd[:, :, 1]
    fwd_at_bwd = cv2.remap(flow_fwd, map_bx, map_by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    err_bwd = np.linalg.norm(flow_bwd + fwd_at_bwd, axis=2)
    oob_bwd = (map_bx < 0) | (map_bx > width - 1) | (map_by < 0) | (map_by > height - 1)

    mag_fwd = np.linalg.norm(flow_fwd, axis=2)
    mag_bwd = np.linalg.norm(flow_bwd, axis=2)

    tol_fwd = np.maximum(1.5, 0.05 * mag_fwd + 1.0)
    tol_bwd = np.maximum(1.5, 0.05 * mag_bwd + 1.0)
    rel_fwd = np.exp(-np.square(err_fwd / tol_fwd)).astype(np.float32)
    rel_bwd = np.exp(-np.square(err_bwd / tol_bwd)).astype(np.float32)
    rel_fwd[oob_fwd] *= 0.25
    rel_bwd[oob_bwd] *= 0.25

    warped1_to_0 = cv2.remap(gray1, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    photo_err0 = np.abs(gray0.astype(np.float32) - warped1_to_0.astype(np.float32)) / 255.0
    warped0_to_1 = cv2.remap(gray0, map_bx, map_by, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    photo_err1 = np.abs(gray1.astype(np.float32) - warped0_to_1.astype(np.float32)) / 255.0

    reg0 = mask0 if np.any(mask0) else np.ones((height, width), dtype=bool)
    reg1 = mask1 if np.any(mask1) else np.ones((height, width), dtype=bool)

    mags = np.concatenate([mag_fwd[reg0], mag_bwd[reg1]])
    mean_motion = float(mags.mean())
    p95_motion = float(np.percentile(mags, 95))
    max_motion = float(mags.max())
    consistency = float(0.5 * (rel_fwd[reg0].mean() + rel_bwd[reg1].mean()))
    mean_photo = 0.5 * (float(photo_err0[reg0].mean()) + float(photo_err1[reg1].mean()))
    photometric = float(max(0.0, 1.0 - 2.0 * mean_photo))
    confidence = float(max(0.0, min(1.0, 0.6 * consistency + 0.4 * photometric)))

    stats = {
        "mean_motion_px": round(mean_motion, 2),
        "p95_motion_px": round(p95_motion, 2),
        "max_motion_px": round(max_motion, 2),
        "motion_ratio": round(p95_motion / float(max(width, height)), 4),
        "consistency_score": round(consistency, 4),
        "photometric_score": round(photometric, 4),
        "confidence": round(confidence, 4),
    }
    return rel_fwd, rel_bwd, stats


def _splat_intermediate_flow(flow, reliability, scale):
    """Forward-splat a flow field to intermediate time to cover fast-moving 2D shapes cleanly."""
    height, width = flow.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)
    dst_x = np.rint(grid_x + scale * flow[:, :, 0]).astype(np.int32)
    dst_y = np.rint(grid_y + scale * flow[:, :, 1]).astype(np.int32)

    valid = (dst_x >= 0) & (dst_x < width) & (dst_y >= 0) & (dst_y < height)
    flat_idx = dst_y[valid] * width + dst_x[valid]
    weights = (reliability[valid] + 0.05).astype(np.float32)

    # Prefer moving foreground pixels over static background when they land on the same pixel.
    mag = np.linalg.norm(flow, axis=2)[valid]
    priority = weights * (1.0 + 0.5 * np.minimum(mag, 20.0))

    acc_w = np.bincount(flat_idx, weights=priority, minlength=height * width).reshape(height, width)
    acc_u = np.bincount(flat_idx, weights=priority * (-scale * flow[:, :, 0][valid]), minlength=height * width).reshape(height, width)
    acc_v = np.bincount(flat_idx, weights=priority * (-scale * flow[:, :, 1][valid]), minlength=height * width).reshape(height, width)
    acc_rel = np.bincount(flat_idx, weights=priority * reliability[valid], minlength=height * width).reshape(height, width)

    covered = acc_w > 1e-6
    out_flow = np.zeros((height, width, 2), dtype=np.float32)
    out_rel = np.zeros((height, width), dtype=np.float32)
    out_flow[:, :, 0][covered] = acc_u[covered] / acc_w[covered]
    out_flow[:, :, 1][covered] = acc_v[covered] / acc_w[covered]
    out_rel[covered] = acc_rel[covered] / acc_w[covered]
    return out_flow, out_rel, covered


def _premultiply(bgra):
    alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
    rgb = bgra[:, :, :3].astype(np.float32) * alpha
    return np.concatenate([rgb, alpha * 255.0], axis=2)


def _unpremultiply(premul):
    alpha = np.clip(premul[:, :, 3:4], 0.0, 255.0)
    rgb = np.zeros_like(premul[:, :, :3])
    mask = alpha[:, :, 0] > 0.5
    rgb[mask] = premul[:, :, :3][mask] * (255.0 / alpha[mask])
    out = np.concatenate([np.clip(np.round(rgb), 0, 255), np.clip(np.round(alpha), 0, 255)], axis=2)
    return out.astype(np.uint8)


def _synthesize_frame(premul0, premul1, flow_fwd, flow_bwd, rel_fwd, rel_bwd, t, has_alpha=True):
    """Warp both keyframes to time t and blend with occlusion-aware weights."""
    height, width = premul0.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)

    ft0_fallback = -(1.0 - t) * t * flow_fwd + (t * t) * flow_bwd
    ft1_fallback = ((1.0 - t) * (1.0 - t)) * flow_fwd - t * (1.0 - t) * flow_bwd

    splat0, srel0, cov0 = _splat_intermediate_flow(flow_fwd, rel_fwd, t)
    splat1, srel1, cov1 = _splat_intermediate_flow(flow_bwd, rel_bwd, 1.0 - t)

    ft0 = np.where(cov0[:, :, None], splat0, ft0_fallback)
    ft1 = np.where(cov1[:, :, None], splat1, ft1_fallback)

    ft0 = cv2.GaussianBlur(ft0, (3, 3), 0.7)
    ft1 = cv2.GaussianBlur(ft1, (3, 3), 0.7)

    bmode = cv2.BORDER_CONSTANT if has_alpha else cv2.BORDER_REPLICATE
    warp0 = cv2.remap(premul0, grid_x + ft0[:, :, 0], grid_y + ft0[:, :, 1],
                      cv2.INTER_LINEAR, borderMode=bmode, borderValue=(0, 0, 0, 0))
    warp1 = cv2.remap(premul1, grid_x + ft1[:, :, 0], grid_y + ft1[:, :, 1],
                      cv2.INTER_LINEAR, borderMode=bmode, borderValue=(0, 0, 0, 0))

    vis0 = np.where(cov0, srel0, 0.35 * rel_fwd)
    vis1 = np.where(cov1, srel1, 0.35 * rel_bwd)

    w0 = (1.0 - t) * (vis0 + 0.05)
    w1 = t * (vis1 + 0.05)
    wsum = np.maximum(w0 + w1, 1e-6)
    blended = (warp0 * w0[:, :, None] + warp1 * w1[:, :, None]) / wsum[:, :, None]
    return _unpremultiply(blended)


class _PreviewWriter:
    """Encode frames into a deterministic H.264 MP4 preview as they are produced."""

    def __init__(self, width, height, has_alpha, matte, fps, out_path):
        self.pad_w = width % 2
        self.pad_h = height % 2
        self.has_alpha = has_alpha
        self.matte = matte
        enc_w = width + self.pad_w
        enc_h = height + self.pad_h
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()

        cmd = [
            ffmpeg_bin,
            "-y",
            "-v", "error",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{enc_w}x{enc_h}",
            "-r", f"{fps:.6f}",
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-crf", "20",
            "-preset", "fast",
            "-threads", "1",
            "-fflags", "+bitexact",
            "-flags:v", "+bitexact",
            "-movflags", "+faststart",
            "-metadata", "creation_time=1970-01-01T00:00:00Z",
            out_path,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

    def write(self, bgra):
        matte = self.matte
        if self.has_alpha:
            alpha = bgra[:, :, 3:4].astype(np.float32) / 255.0
            bgr = np.clip(
                np.round(bgra[:, :, :3].astype(np.float32) * alpha + float(matte) * (1.0 - alpha)),
                0, 255,
            ).astype(np.uint8)
        else:
            bgr = bgra[:, :, :3]
        if self.pad_w or self.pad_h:
            if self.has_alpha:
                bgr = cv2.copyMakeBorder(
                    bgr, 0, self.pad_h, 0, self.pad_w, cv2.BORDER_CONSTANT, value=(matte, matte, matte)
                )
            else:
                bgr = cv2.copyMakeBorder(bgr, 0, self.pad_h, 0, self.pad_w, cv2.BORDER_REPLICATE)
        self.proc.stdin.write(bgr.tobytes())

    def close(self):
        """Finish encoding and raise if ffmpeg failed."""
        proc = self.proc
        try:
            if proc.stdin and not proc.stdin.closed:
                proc.stdin.close()
            stderr = proc.stderr.read().decode("utf-8", errors="replace")
            code = proc.wait()
            if code != 0:
                raise RuntimeError(f"preview encoding failed (exit {code}): {stderr.strip()}")
        finally:
            self.abort()

    def abort(self):
        proc = self.proc
        for pipe in (proc.stdin, proc.stderr):
            if pipe and not pipe.closed:
                try:
                    pipe.close()
                except OSError:
                    pass
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def interpolate(archive_path, settings, out_dir):
    """Generate 2D animation in-between frames, a diagnostic JSON report, and an MP4 preview."""
    inbetweens = int(settings.get("inbetweens", 3))
    easing = str(settings.get("easing", "linear"))
    custom_bezier = str(settings.get("custom_bezier", "0.42,0,0.58,1"))
    quality = str(settings.get("quality", "balanced"))
    include_keys = bool(settings.get("include_keys", True))
    loop = bool(settings.get("loop", False))
    fps = float(settings.get("fps", 12.0))

    if inbetweens < 1 or inbetweens > 32:
        raise ValueError("inbetweens must be an integer between 1 and 32")
    if quality not in ("fast", "balanced", "accurate"):
        raise ValueError(f"unsupported quality {quality!r}")
    if not math.isfinite(fps) or fps < 1.0 or fps > 60.0:
        raise ValueError("fps must be between 1.0 and 60.0")

    schedule = easing_values(inbetweens, easing, custom_bezier)
    with KeyframeArchive(archive_path) as keys:
        return _interpolate_stream(keys, schedule, inbetweens, easing, custom_bezier, quality,
                                   include_keys, loop, fps, out_dir)


def _interpolate_stream(keys, schedule, inbetweens, easing, custom_bezier, quality,
                        include_keys, loop, fps, out_dir):
    key_count = len(keys)
    names = keys.names
    pair_indices = [(i, i + 1) for i in range(key_count - 1)]
    if loop:
        pair_indices.append((key_count - 1, 0))

    total_frames = len(pair_indices) * inbetweens + (key_count if include_keys else 0)
    if total_frames > MAX_OUTPUT_FRAMES:
        raise Unsuitable(
            f"requested sequence would produce {total_frames} frames, exceeding the limit of {MAX_OUTPUT_FRAMES}",
            "reduce 'inbetweens' or split the keyframes into shorter batches",
        )

    # First pass: validate every key and learn the sequence-wide facts, decoding one key at a time.
    width, height, has_alpha, matte, warnings = keys.inspect()

    zip_path = os.path.join(out_dir, "frames.zip")
    preview_path = os.path.join(out_dir, "preview.mp4")
    frame_entries = []
    pair_reports = []
    written = 0

    zout = zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED)
    preview = None
    try:
        preview = _PreviewWriter(width, height, has_alpha, matte, fps, preview_path)

        def add_frame(bgra, kind, source_keys, u_val, t_val, confidence):
            """Hand one finished frame straight to the ZIP archive and the preview encoder."""
            nonlocal written
            frame_no = written + 1
            fname = f"frame_{frame_no:04d}.png"
            encode_img = bgra if has_alpha else bgra[:, :, :3]
            ok, encoded = cv2.imencode(".png", encode_img)
            if not ok:
                raise RuntimeError(f"failed to encode PNG {fname}")
            zinfo = zipfile.ZipInfo(fname, date_time=ZIP_FIXED_TIME)
            zinfo.compress_type = zipfile.ZIP_DEFLATED
            zout.writestr(zinfo, encoded.tobytes())
            preview.write(bgra)
            written = frame_no
            frame_entries.append({
                "index": frame_no,
                "filename": fname,
                "kind": kind,
                "time_sec": round((frame_no - 1) / fps, 4),
                "source_keys": source_keys,
                "u": round(float(u_val), 4),
                "t": round(float(t_val), 4),
                "confidence": round(float(confidence), 4),
            })

        # Second pass: one keyframe pair at a time, keeping only that pair's two keys.
        held = {}  # key index -> (bgra, gray, premultiplied), at most the current pair

        def key(index):
            if index not in held:
                bgra = keys.decode(index)
                held[index] = (bgra, _to_flow_gray(bgra, matte), _premultiply(bgra))
            return held[index]

        for pair_idx, (i0, i1) in enumerate(pair_indices):
            for stale in [k for k in held if k not in (i0, i1)]:
                del held[stale]
            bgra0, gray0, premul0 = key(i0)
            bgra1, gray1, premul1 = key(i1)

            if include_keys and pair_idx == 0:
                add_frame(bgra0, "key", [i0 + 1], 0.0, 0.0, 1.0)

            identical = np.array_equal(bgra0, bgra1)
            if identical:
                stats = {
                    "mean_motion_px": 0.0,
                    "p95_motion_px": 0.0,
                    "max_motion_px": 0.0,
                    "motion_ratio": 0.0,
                    "consistency_score": 1.0,
                    "photometric_score": 1.0,
                    "confidence": 1.0,
                }
                for u_val, t_val in schedule:
                    add_frame(bgra0.copy(), "inbetween", [i0 + 1, i1 + 1], u_val, t_val, 1.0)
            else:
                if has_alpha:
                    mask0 = bgra0[:, :, 3] > 16
                    mask1 = bgra1[:, :, 3] > 16
                else:
                    diff_mask = np.abs(gray0.astype(np.int16) - gray1.astype(np.int16)) > 4
                    mask0 = diff_mask
                    mask1 = diff_mask
                flow_fwd, flow_bwd, rel_fwd, rel_bwd, stats = _compute_bidirectional_flow(
                    gray0, gray1, bgra0, bgra1,
                    has_alpha, matte, quality, mask0, mask1,
                )
                for u_val, t_val in schedule:
                    synth = _synthesize_frame(
                        premul0, premul1, flow_fwd, flow_bwd, rel_fwd, rel_bwd, t_val, has_alpha=has_alpha
                    )
                    add_frame(synth, "inbetween", [i0 + 1, i1 + 1], u_val, t_val, stats["confidence"])
                del flow_fwd, flow_bwd, rel_fwd, rel_bwd

            pair_warnings = []
            if stats["motion_ratio"] > 0.18 or stats["p95_motion_px"] > 0.20 * min(width, height):
                msg = (
                    f"Large motion between key {i0 + 1} ({names[i0]}) and key {i1 + 1} ({names[i1]}): "
                    f"p95 displacement is {stats['p95_motion_px']:.1f}px ({stats['motion_ratio'] * 100:.1f}% of frame). "
                    "Add a breakdown key drawing between them for cleaner in-betweens."
                )
                pair_warnings.append(msg)
                warnings.append(msg)
            if stats["confidence"] < 0.55:
                msg = (
                    f"Low flow confidence ({stats['confidence']:.2f}) between key {i0 + 1} ({names[i0]}) "
                    f"and key {i1 + 1} ({names[i1]}). Consider adding an intermediate key drawing or using quality='accurate'."
                )
                pair_warnings.append(msg)
                warnings.append(msg)

            pair_reports.append({
                "from_key": i0 + 1,
                "to_key": i1 + 1,
                "from_file": names[i0],
                "to_file": names[i1],
                **stats,
                "warnings": pair_warnings,
            })

            if include_keys and not (loop and pair_idx == len(pair_indices) - 1):
                add_frame(bgra1, "key", [i1 + 1], 1.0, 1.0, 1.0)

        held.clear()
        preview.close()
        preview = None

        overall_conf = round(
            sum(p["confidence"] for p in pair_reports) / max(1, len(pair_reports)), 4
        )
        report = {
            "keyframe_count": key_count,
            "inbetweens_per_pair": inbetweens,
            "output_frame_count": written,
            "width": width,
            "height": height,
            "has_alpha": has_alpha,
            "easing": easing,
            "custom_bezier": custom_bezier if easing == "custom" else None,
            "quality": quality,
            "include_keys": include_keys,
            "loop": loop,
            "fps": fps,
            "overall_confidence": overall_conf,
            "pairs": pair_reports,
            "frames": frame_entries,
            "warnings": warnings,
        }

        report_json = json.dumps(report, indent=2) + "\n"
        report_path = os.path.join(out_dir, "report.json")
        with open(report_path, "w", encoding="utf-8") as handle:
            handle.write(report_json)

        rinfo = zipfile.ZipInfo("report.json", date_time=ZIP_FIXED_TIME)
        rinfo.compress_type = zipfile.ZIP_DEFLATED
        zout.writestr(rinfo, report_json.encode("utf-8"))
    except BaseException:
        if preview is not None:
            preview.abort()
        raise
    finally:
        zout.close()

    return {
        "frames": {"path": zip_path, "format": "zip"},
        "report": {"path": report_path, "format": "json"},
        "preview": {"path": preview_path, "format": "mp4"},
    }
