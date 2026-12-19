"""scikit-image provider: speaks provider-protocol@1 for classical vision filters & metrics."""
import json
import os
import sys

import numpy as np
import skimage
from skimage import color, feature, filters, io, measure, restoration, transform, util

PROVIDER = "scikit-image"


def _load_rgb(path):
    arr = io.imread(path)
    alpha = None
    if arr.ndim == 2:
        rgb = color.gray2rgb(arr)
    elif arr.shape[2] == 2:
        rgb = color.gray2rgb(arr[:, :, 0])
        alpha = arr[:, :, 1]
    elif arr.shape[2] == 4:
        alpha = arr[:, :, 3]
        rgb = arr[:, :, :3]
    else:
        rgb = arr[:, :, :3]
    return util.img_as_float(rgb), None if alpha is None else util.img_as_float(alpha)


def _save_png(arr, alpha, out_dir, name="image"):
    if alpha is not None:
        arr = np.dstack([arr, alpha])
    u8 = util.img_as_ubyte(np.clip(arr, 0.0, 1.0))
    out = os.path.join(out_dir, f"{name}.png")
    io.imsave(out, u8, check_contrast=False)
    h, w = u8.shape[:2]
    return {"image": {"path": out, "format": "png", "props": {"width": int(w), "height": int(h), "format": "png"}}}


def analyze_sharpness(inp, s, out_dir):
    rgb, _ = _load_rgb(inp)
    gray = color.rgb2gray(rgb)
    with np.errstate(invalid="ignore"):
        blur_score = float(measure.blur_effect(gray))
    if not np.isfinite(blur_score):
        blur_score = 1.0
    sharpness = round(max(0.0, min(1.0, 1.0 - blur_score)), 4)
    label = "sharp" if sharpness >= 0.7 else ("moderate" if sharpness >= 0.4 else "blurry")
    report = {
        "blur_score": round(blur_score, 4),
        "sharpness_score": sharpness,
        "assessment": label,
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
    }
    out = os.path.join(out_dir, "sharpness.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return {"report": {"path": out, "format": "json",
                       "props": {"sharpness_score": sharpness, "blur_score": report["blur_score"], "assessment": label}}}


def filter_denoise(inp, s, out_dir):
    rgb, alpha = _load_rgb(inp)
    method = s.get("method", "tv")
    strength = float(s.get("strength", 0.1))
    if method == "bilateral":
        res = restoration.denoise_bilateral(rgb, sigma_color=max(0.02, strength * 0.5),
                                            sigma_spatial=max(1.0, strength * 8.0), channel_axis=-1)
    elif method == "wavelet":
        res = restoration.denoise_wavelet(rgb, sigma=strength * 0.25, channel_axis=-1, rescale_sigma=True)
    elif method == "nl-means":
        sigma_est = float(np.mean(restoration.estimate_sigma(rgb, channel_axis=-1)))
        res = restoration.denoise_nl_means(rgb, h=max(0.01, strength * max(0.05, sigma_est)),
                                           fast_mode=True, patch_size=5, patch_distance=6, channel_axis=-1)
    else:
        res = restoration.denoise_tv_chambolle(rgb, weight=max(0.01, strength), channel_axis=-1)
    return _save_png(res, alpha, out_dir)


def filter_edge_detect(inp, s, out_dir):
    rgb, _ = _load_rgb(inp)
    gray = color.rgb2gray(rgb)
    method = s.get("method", "canny")
    if method == "sobel":
        edges = filters.sobel(gray)
        mx = float(edges.max())
        if mx > 0:
            edges = edges / mx
    else:
        sigma = float(s.get("sigma", 1.5))
        edges = feature.canny(gray, sigma=sigma).astype(np.float64)
    return _save_png(edges, None, out_dir, name="edges")


def geometry_perspective(inp, s, out_dir):
    rgb, alpha = _load_rgb(inp)
    h, w = rgb.shape[:2]
    out_w = int(s.get("width") or 0) or w
    out_h = int(s.get("height") or 0) or h
    raw = str(s.get("corners", "")).strip()
    if raw:
        pts = []
        for pair in raw.split(";"):
            x_s, y_s = pair.strip().split(",", 1)
            pts.append([float(x_s), float(y_s)])
        if len(pts) != 4:
            raise ValueError("corners must specify exactly 4 points: x1,y1;x2,y2;x3,y3;x4,y4")
        src = np.array(pts, dtype=np.float64)
    else:
        dx, dy = w * 0.05, h * 0.05
        src = np.array([[dx, dy], [w - dx, dy], [w - dx, h - dy], [dx, h - dy]], dtype=np.float64)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float64)
    tform = transform.ProjectiveTransform()
    if not tform.estimate(dst, src):
        raise ValueError("could not estimate perspective transform from corners")
    if alpha is not None:
        rgb = np.dstack([rgb, alpha])
    warped = transform.warp(rgb, tform, output_shape=(out_h, out_w), preserve_range=True)
    return _save_png(warped, None, out_dir)


HANDLERS = {
    "image.analyze.sharpness": analyze_sharpness,
    "image.filter.denoise": filter_denoise,
    "image.filter.edge-detect": filter_edge_detect,
    "image.geometry.perspective": geometry_perspective,
}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap not in HANDLERS:
        raise LookupError(cap)
    return {"outputs": HANDLERS[cap](params["inputs"]["image"]["path"],
                                     params.get("settings") or {}, params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": skimage.__version__,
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
            resp = _error(rid, "provider.unsupported", f"scikit-image does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid image")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
