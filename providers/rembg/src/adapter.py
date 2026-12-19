"""rembg provider: offline AI background removal, subject mask, and crop-to-subject via u2netp ONNX."""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter

_SESSION = None
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _model_path():
    candidates = []
    if os.environ.get("CW_BIN_DIR"):
        candidates.append(os.path.join(os.environ["CW_BIN_DIR"], "u2netp.onnx"))
    env_root = os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))
    candidates.append(os.path.join(env_root, "bin", "u2netp.onnx"))
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise RuntimeError(f"u2netp.onnx not found in {candidates}")


def _session():
    global _SESSION
    if _SESSION is None:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        _SESSION = ort.InferenceSession(_model_path(), sess_options=opts, providers=["CPUExecutionProvider"])
    return _SESSION


def _predict_mask(img):
    rgb = img.convert("RGB")
    resized = rgb.resize((320, 320), Image.Resampling.LANCZOS)
    arr = np.asarray(resized, dtype=np.float32)
    peak = float(arr.max())
    if peak > 0:
        arr = arr / peak
    arr = (arr - _MEAN) / _STD
    tensor = np.transpose(arr, (2, 0, 1))[np.newaxis, ...].astype(np.float32)

    sess = _session()
    inp_name = sess.get_inputs()[0].name
    pred = sess.run(None, {inp_name: tensor})[0][:, 0, :, :]
    lo, hi = float(pred.min()), float(pred.max())
    if hi - lo > 1e-8:
        pred = (pred - lo) / (hi - lo)
    else:
        pred = np.zeros_like(pred)
    mask_arr = (np.clip(pred[0], 0.0, 1.0) * 255.0).astype(np.uint8)
    return Image.fromarray(mask_arr, mode="L").resize(img.size, Image.Resampling.LANCZOS)


def _parse_hex(color):
    s = color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"invalid hex color {color!r}")
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def _parse_aspect(text):
    parts = text.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"invalid aspect_ratio {text!r}, use W:H such as 1:1 or 16:9")
    w, h = float(parts[0]), float(parts[1])
    if w <= 0 or h <= 0:
        raise ValueError("aspect ratio components must be positive")
    return w / h


def invoke(params):
    cap = params["capability"]
    src = params["inputs"]["image"]["path"]
    s = params.get("settings") or {}
    out_dir = params["output_dir"]

    with Image.open(src) as im:
        im.load()
        mask = _predict_mask(im)

        if cap == "image.background.remove@1":
            threshold = float(s.get("threshold", 0.0))
            feather = float(s.get("feather", 0.5))
            bgcolor = str(s.get("bgcolor", "")).strip()
            if threshold > 0.0:
                cutoff = int(threshold * 255)
                mask = mask.point(lambda v: 255 if v >= cutoff else 0)
            if feather > 0.0:
                mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
            rgba = im.convert("RGBA")
            rgba.putalpha(mask)
            if bgcolor:
                bg = Image.new("RGBA", rgba.size, _parse_hex(bgcolor) + (255,))
                out_img = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                out_img = rgba
            out = os.path.join(out_dir, "cutout.png")
            out_img.save(out, format="PNG")
            return {"outputs": {"image": {"path": out, "format": "png",
                                          "props": {"width": out_img.width, "height": out_img.height, "mode": out_img.mode}}}}

        if cap == "image.segment.subject@1":
            threshold = float(s.get("threshold", 0.0))
            invert = bool(s.get("invert", False))
            if threshold > 0.0:
                cutoff = int(threshold * 255)
                mask = mask.point(lambda v: 255 if v >= cutoff else 0)
            if invert:
                mask = mask.point(lambda v: 255 - v)
            out = os.path.join(out_dir, "mask.png")
            mask.save(out, format="PNG")
            return {"outputs": {"mask": {"path": out, "format": "png",
                                         "props": {"width": mask.width, "height": mask.height, "mode": mask.mode}}}}

        if cap == "image.geometry.crop-to-subject@1":
            padding = float(s.get("padding", 0.08))
            aspect = str(s.get("aspect_ratio", "")).strip()
            arr = np.asarray(mask)
            ys, xs = np.where(arr >= 25)
            w, h = im.size
            if len(xs) == 0 or len(ys) == 0:
                x0, y0, x1, y1 = 0, 0, w, h
            else:
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                pad_x = int(round((x1 - x0) * padding))
                pad_y = int(round((y1 - y0) * padding))
                x0 = max(0, x0 - pad_x)
                y0 = max(0, y0 - pad_y)
                x1 = min(w, x1 + pad_x)
                y1 = min(h, y1 + pad_y)

            if aspect:
                target = _parse_aspect(aspect)
                bw, bh = max(1, x1 - x0), max(1, y1 - y0)
                cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
                if bw / bh < target:
                    nw = min(w, int(round(bh * target)))
                    nh = min(h, int(round(nw / target)))
                else:
                    nh = min(h, int(round(bw / target)))
                    nw = min(w, int(round(nh * target)))
                nw, nh = max(1, nw), max(1, nh)
                x0 = int(round(max(0, min(w - nw, cx - nw / 2.0))))
                y0 = int(round(max(0, min(h - nh, cy - nh / 2.0))))
                x1, y1 = min(w, x0 + nw), min(h, y0 + nh)

            cropped = im.crop((x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)))
            out = os.path.join(out_dir, "subject.png")
            cropped.save(out, format="PNG")
            return {"outputs": {"image": {"path": out, "format": "png",
                                          "props": {"width": cropped.width, "height": cropped.height, "mode": cropped.mode}}}}

    raise ValueError(f"unsupported capability: {cap}")


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        try:
            method = req.get("method")
            if method == "describe":
                res = {"provider": 'rembg', "upstream_version": 'u2netp-v0.0.0', "bindings": ['image.background.remove@1', 'image.segment.subject@1', 'image.geometry.crop-to-subject@1']}
            elif method == "invoke":
                res = invoke(req.get("params") or {})
            elif method == "shutdown":
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"ok": True}}) + "\n")
                sys.stdout.flush()
                return
            else:
                raise ValueError(f"unknown method: {method}")
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": res}) + "\n")
        except Exception as exc:
            err = {"code": -32000, "message": str(exc),
                   "data": {"code": "rembg.failed", "message": str(exc), "fix": ""}}
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": err}) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
