"""Brighten faces in a portrait photo with edge-aware fill light while keeping features and background natural."""
import math
import os

import cv2
import numpy as np

import photos

LOOK = 960              # detection runs at most at this long side: fast and accurate on high-resolution portraits
GUIDE_SIDE = 640        # guided filter runs on a compact copy of the face crop so high-res photos stay quick
SHADOW_GAMMA = 0.55     # fallback lift used only for detection when a backlit face hides in deep shadow


class Unsuitable(ValueError):
    """A readable picture whose sample format cannot be written back cleanly."""


def _channel_max(image):
    return float(np.iinfo(image.dtype).max)


def _to_uint8(bgr):
    if bgr.dtype == np.uint8:
        return bgr
    return np.rint(bgr.astype(np.float32) * (255.0 / _channel_max(bgr))).astype(np.uint8)


def _align_alpha(bgr, unchanged):
    """Match an IMREAD_UNCHANGED alpha channel to EXIF-oriented BGR without mixing orientations or bit depths."""
    if unchanged.dtype != bgr.dtype:
        raise Unsuitable(f"colour ({bgr.dtype}) and alpha ({unchanged.dtype}) channel depths do not match")
    if unchanged.shape[:2] == bgr.shape[:2] and np.array_equal(unchanged[..., :3], bgr):
        return unchanged[..., 3]
    for flip in (False, True):
        base = cv2.flip(unchanged, 1) if flip else unchanged
        for rot in (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE):
            candidate = base if rot is None else cv2.rotate(base, rot)
            if candidate.shape[:2] == bgr.shape[:2] and np.array_equal(candidate[..., :3], bgr):
                return candidate[..., 3]
    raise Unsuitable("the photo's alpha channel could not be aligned with its oriented colour channels")


def _read_photo(path):
    """(BGR image, optional alpha channel, optional ICC profile). Keeps 8/16-bit depth, orientation, and PNG alpha."""
    if not os.path.isfile(path):
        raise photos.Unreadable(f"photo not found: {path}")
    with open(path, "rb") as f:
        data = f.read()
    if not data:
        raise photos.Unreadable(f"{os.path.basename(path)} is empty")
    raw = np.frombuffer(data, np.uint8)
    bgr = cv2.imdecode(raw, cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if bgr is None:
        raise photos.Unreadable(f"{os.path.basename(path)} is not a picture that can be read. Save it as JPEG or PNG first")
    if bgr.dtype not in (np.uint8, np.uint16):
        raise Unsuitable(
            f"{os.path.basename(path)} uses unsupported {bgr.dtype} samples; "
            "save it as an 8-bit or 16-bit PNG, JPEG or TIFF first"
        )
    alpha = None
    if data[:2] != b"\xff\xd8":     # JPEG never carries alpha, and IMREAD_UNCHANGED ignores EXIF rotation
        unchanged = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        if unchanged is not None and unchanged.ndim == 3 and unchanged.shape[2] == 4:
            alpha = _align_alpha(bgr, unchanged)
    return bgr, alpha, photos.profile(data)


def _detect_faces(bgr, confidence, detector_factory):
    """Detect faces and 5 facial landmarks (eyes, nose, mouth corners) in full-resolution pixel coordinates."""
    bgr_8 = _to_uint8(bgr)
    height, width = bgr_8.shape[:2]
    scale = min(1.0, LOOK / max(width, height))
    small = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = bgr_8 if scale == 1.0 else cv2.resize(bgr_8, small, interpolation=cv2.INTER_AREA)
    detector = detector_factory(small, confidence)
    found = detector.detect(resized)[1]
    if (found is None or len(found) == 0) and float(cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).mean()) < 150.0:
        lifted = np.rint(np.clip(np.power(resized.astype(np.float32) / 255.0, SHADOW_GAMMA), 0.0, 1.0) * 255.0).astype(np.uint8)
        found = detector.detect(lifted)[1]
    if found is None or len(found) == 0:
        return []
    sx, sy = width / small[0], height / small[1]
    faces = []
    for row in found:
        x, y, w, h = float(row[0]) * sx, float(row[1]) * sy, float(row[2]) * sx, float(row[3]) * sy
        if w < 4.0 or h < 4.0:
            continue
        faces.append({
            "x": x, "y": y, "w": w, "h": h,
            "right_eye": (float(row[4]) * sx, float(row[5]) * sy),
            "left_eye": (float(row[6]) * sx, float(row[7]) * sy),
            "nose": (float(row[8]) * sx, float(row[9]) * sy),
            "right_mouth": (float(row[10]) * sx, float(row[11]) * sy),
            "left_mouth": (float(row[12]) * sx, float(row[13]) * sy),
            "score": float(row[14]),
        })
    faces.sort(key=lambda f: (round(f["x"] + f["w"] * 0.5, 1), round(f["y"] + f["h"] * 0.5, 1), -(f["w"] * f["h"])))
    return faces


def _select_faces(faces, selector):
    choice = str(selector if selector is not None else "all").strip().lower()
    if choice in ("", "all"):
        return faces
    if choice == "largest":
        return [max(faces, key=lambda f: f["w"] * f["h"])] if faces else []
    if choice.isdigit():
        index = int(choice)
        if index < 1:
            raise ValueError("face index starts at 1; use all, largest, or a positive integer like 1 or 2")
        if index > len(faces):
            raise ValueError(f"requested face {index}, but only {len(faces)} face(s) were found")
        return [faces[index - 1]]
    raise ValueError(f"unknown face selector {selector!r}; use all, largest, or a 1-based number like 1")


def _guided_filter(guide, src, radius, eps):
    """Edge-preserving guided filter (He et al.) using boxFilter, keeping mask transitions aligned to hair/skin edges."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_i = mean_ii - mean_i * mean_i
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return np.clip(mean_a * guide + mean_b, 0.0, 1.0)


def _draw_ellipse(canvas, center, axes, angle, value):
    ax = (max(1, int(round(axes[0]))), max(1, int(round(axes[1]))))
    pt = (int(round(center[0])), int(round(center[1])))
    cv2.ellipse(canvas, pt, ax, float(angle), 0.0, 360.0, float(value), -1, lineType=cv2.LINE_AA)


def _single_face_mask(gray_norm, face, feather, protect_features):
    """Soft, edge-respecting face mask in [0, 1], computed locally inside a padded face crop."""
    height, width = gray_norm.shape
    x, y, w, h = face["x"], face["y"], face["w"], face["h"]
    pad = max(12, int(math.ceil(max(w, h) * (0.45 + feather * 0.75))))
    x0, y0 = max(0, int(math.floor(x)) - pad), max(0, int(math.floor(y)) - pad)
    x1, y1 = min(width, int(math.ceil(x + w)) + pad), min(height, int(math.ceil(y + h)) + pad)
    crop_w, crop_h = x1 - x0, y1 - y0
    if crop_w < 2 or crop_h < 2:
        return (y0, y1, x0, x1), np.zeros((max(0, crop_h), max(0, crop_w)), np.float32)

    re, le = face["right_eye"], face["left_eye"]
    rm, lm = face["right_mouth"], face["left_mouth"]
    dx, dy = le[0] - re[0], le[1] - re[1]
    eye_dist = math.hypot(dx, dy)
    angle = math.degrees(math.atan2(dy, dx)) if eye_dist >= 0.15 * w else 0.0
    angle = max(-45.0, min(45.0, angle))
    eye_dist = max(eye_dist, 0.28 * w)
    mouth_dx, mouth_dy = lm[0] - rm[0], lm[1] - rm[1]
    mouth_w = max(math.hypot(mouth_dx, mouth_dy), 0.28 * w)

    raw = np.zeros((crop_h, crop_w), np.float32)
    cx, cy = (x + 0.50 * w) - x0, (y + 0.48 * h) - y0
    _draw_ellipse(raw, (cx, cy), (0.48 * w, 0.54 * h), angle, 1.0)

    sigma = max(1.0, feather * 0.28 * max(w, h))
    soft = cv2.GaussianBlur(raw, (0, 0), sigmaX=sigma, sigmaY=sigma)

    # Edge-aware guided refinement on a compact copy so hair and background edges stay clean.
    guide_crop = gray_norm[y0:y1, x0:x1]
    gscale = min(1.0, GUIDE_SIDE / max(crop_w, crop_h))
    if gscale < 1.0:
        gsize = (max(2, round(crop_w * gscale)), max(2, round(crop_h * gscale)))
        g_small = cv2.resize(guide_crop, gsize, interpolation=cv2.INTER_AREA)
        s_small = cv2.resize(soft, gsize, interpolation=cv2.INTER_AREA)
        radius = max(3, int(round(0.08 * min(w, h) * gscale)))
        guided = cv2.resize(_guided_filter(g_small, s_small, radius, 0.015), (crop_w, crop_h),
                            interpolation=cv2.INTER_LINEAR)
    else:
        radius = max(3, int(round(0.08 * min(w, h))))
        guided = _guided_filter(guide_crop, soft, radius, 0.015)

    mask = np.clip(0.65 * guided + 0.35 * soft, 0.0, 1.0)
    # Taper cleanly to zero near the crop edge so no rectangular seam can ever appear.
    window = np.clip(cv2.GaussianBlur((raw > 0).astype(np.float32), (0, 0), sigmaX=sigma * 1.6, sigmaY=sigma * 1.6) * 2.5,
                     0.0, 1.0)
    mask *= window

    if protect_features:
        dip = np.zeros((crop_h, crop_w), np.float32)
        rad = math.radians(angle)
        up_x, up_y = math.sin(rad), -math.cos(rad)
        for ex, ey in (re, le):
            _draw_ellipse(dip, (ex - x0, ey - y0), (0.26 * eye_dist, 0.14 * eye_dist), angle, 0.70)
            bx, by = ex + up_x * 0.24 * eye_dist - x0, ey + up_y * 0.24 * eye_dist - y0
            _draw_ellipse(dip, (bx, by), (0.30 * eye_dist, 0.08 * eye_dist), angle, 0.50)
        mx, my = (rm[0] + lm[0]) * 0.5 - x0, (rm[1] + lm[1]) * 0.5 - y0
        mouth_angle = math.degrees(math.atan2(mouth_dy, mouth_dx)) if math.hypot(mouth_dx, mouth_dy) >= 2.0 else angle
        mouth_angle = max(-45.0, min(45.0, mouth_angle))
        _draw_ellipse(dip, (mx, my), (0.56 * mouth_w, 0.24 * mouth_w), mouth_angle, 0.65)
        dip = cv2.GaussianBlur(dip, (0, 0), sigmaX=max(1.0, 0.06 * eye_dist), sigmaY=max(1.0, 0.06 * eye_dist))
        mask *= np.clip(1.0 - dip, 0.25, 1.0)

    mask[mask < 0.002] = 0.0
    return (y0, y1, x0, x1), mask


def _apply_fill_light(bgr, mask, amount, warmth):
    """Lift face luminance in CIELAB with highlight protection so speculars stay clean and background pixels stay exact."""
    if amount <= 0.0 and warmth == 0.0:
        return bgr.copy()
    active = mask > 0.0
    if not np.any(active):
        return bgr.copy()
    ys, xs = np.where(active)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    roi = bgr[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    scale = _channel_max(bgr)
    lab = cv2.cvtColor(roi.astype(np.float32) / scale, cv2.COLOR_BGR2LAB)
    l_norm = np.clip(lab[..., 0] / 100.0, 0.0, 1.0)

    # Smooth, strictly monotonic fill curve: lifts shadows and midtones while rolling off to zero at black and highlights.
    curve = np.power(l_norm, 0.75) * np.power(1.0 - l_norm, 1.15)
    delta_l = amount * 0.90 * curve * m
    lab[..., 0] = np.clip((l_norm + delta_l) * 100.0, 0.0, 100.0)

    # Tiny chroma preservation keeps lifted shadow skin natural instead of chalky.
    chroma_scale = 1.0 + 0.18 * delta_l
    lab[..., 1] = np.clip(lab[..., 1] * chroma_scale, -127.0, 127.0)
    lab[..., 2] = np.clip(lab[..., 2] * chroma_scale, -127.0, 127.0)

    if warmth != 0.0:
        mid_w = m * np.clip(4.0 * l_norm * (1.0 - l_norm), 0.0, 1.0)
        lab[..., 2] = np.clip(lab[..., 2] + warmth * 6.0 * mid_w, -127.0, 127.0)
        lab[..., 1] = np.clip(lab[..., 1] + warmth * 1.5 * mid_w, -127.0, 127.0)

    edited_roi = np.rint(np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR), 0.0, 1.0) * scale).astype(bgr.dtype)
    result = bgr.copy()
    result_roi = result[y0:y1, x0:x1]
    np.copyto(result_roi, edited_roi, where=(m > 0.0)[..., None])
    return result


def brighten(path, settings, out_dir, detector_factory):
    bgr, alpha, icc = _read_photo(path)
    amount = float(settings.get("amount", 0.45))
    warmth = float(settings.get("warmth", 0.0))
    feather = float(settings.get("feather", 0.35))
    protect_features = bool(settings.get("protect_features", True))
    confidence = float(settings.get("confidence", 0.65))
    face_selector = settings.get("face", "all")

    if not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be between 0 and 1")
    if not -1.0 <= warmth <= 1.0:
        raise ValueError("warmth must be between -1 and 1")
    if not 0.05 <= feather <= 1.0:
        raise ValueError("feather must be between 0.05 and 1")
    if not 0.1 <= confidence <= 0.99:
        raise ValueError("confidence must be between 0.1 and 0.99")

    # Single-threaded OpenCV keeps repeated runs byte-for-byte deterministic across CPUs.
    threads = cv2.getNumThreads()
    try:
        cv2.setNumThreads(1)
        all_faces = _detect_faces(bgr, confidence, detector_factory)
        selected = _select_faces(all_faces, face_selector)
        if selected and (amount > 0.0 or warmth != 0.0):
            scale = _channel_max(bgr)
            gray_norm = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / scale
            full_mask = np.zeros(bgr.shape[:2], np.float32)
            for face in selected:
                (y0, y1, x0, x1), face_mask = _single_face_mask(gray_norm, face, feather, protect_features)
                full_mask[y0:y1, x0:x1] = np.maximum(full_mask[y0:y1, x0:x1], face_mask)
            if alpha is not None:
                full_mask *= alpha.astype(np.float32) / scale
            result = _apply_fill_light(bgr, full_mask, amount, warmth)
        else:
            result = bgr
    finally:
        cv2.setNumThreads(threads)

    output_image = np.dstack([result, alpha]) if alpha is not None else result
    out = os.path.join(out_dir, "brightened.png")
    with open(path, "rb") as f:
        size = photos.print_size(f.read())
    photos.write(out, output_image, icc, size)
    return {"path": out, "format": "png", "props": {
        "width": int(output_image.shape[1]),
        "height": int(output_image.shape[0]),
        "faces": len(selected),
        "format": "png",
    }}
