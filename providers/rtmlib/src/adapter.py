"""rtmlib provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

Looks at the drawn character with RTMW (OpenMMLab's whole-body pose model, 133 points) through rtmlib's
RTMPose, unchanged. No person detector: the box is where the art is opaque. This file only translates
the model's points into the tool-neutral Rig's joints. Joints the rig already took from the art itself
(where two pieces of a limb touch, tails, hair) are left alone: the artist drew those pivots.
"""
import io
import json
import os
import sys
import zipfile

PROVIDER = "rtmlib"
RIG_FORMAT = "cw-rig-2d@1"
MODEL_FILE = "rtmw-x-l.onnx"
MODEL = {"name": "RTMW-x-l 384x288", "by": "OpenMMLab",
         "repo": "https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose",
         "runner": "https://github.com/Tau-J/rtmlib", "license": "Apache-2.0 (code)",
         "terms": "weights trained on COCO-WholeBody and Human-Art: non-commercial research use"}

# COCO-WholeBody order: 17 body points, 6 feet, 68 face, 21 per hand.
BODY = ["nose", "l_eye", "r_eye", "l_ear", "r_ear", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow",
        "l_wrist", "r_wrist", "l_hip", "r_hip", "l_knee", "r_knee", "l_ankle", "r_ankle",
        "l_big_toe", "l_small_toe", "l_heel", "r_big_toe", "r_small_toe", "r_heel"]
CHIN = 23 + 8
HAND = {"l": 91, "r": 112}
MIDDLE_TIP = 12

# Rig joint ← model point, per side ("l" is the character's own left, as in the rig).
LIMB = {"arm": "shoulder", "forearm": "elbow", "hand": "wrist",
        "thigh": "hip", "calf": "knee", "foot": "ankle", "foot_tip": "big_toe"}
SPINE = (("spine", 0.1), ("spine2", 0.32), ("torso", 0.55))   # Duik's human proportions, as the rig uses

_POSE = None


def _model_path():
    places = []
    if os.environ.get("CW_BIN_DIR"):
        places.append(os.path.join(os.environ["CW_BIN_DIR"], MODEL_FILE))
    env = os.path.dirname(os.path.dirname(os.path.abspath(sys.executable)))
    places += [os.path.join(env, "bin", MODEL_FILE), os.path.join(env, "Scripts", MODEL_FILE)]
    for p in places:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(f"the pose model is missing (looked in {places})")


def _pose():
    global _POSE
    if _POSE is None:
        import contextlib
        import onnxruntime
        from rtmlib import RTMPose
        onnxruntime.set_default_logger_severity(3)
        with contextlib.redirect_stdout(sys.stderr):       # stdout is the protocol channel: keep it clean
            _POSE = RTMPose(_model_path(), model_input_size=(288, 384), backend="onnxruntime", device="cpu")
    return _POSE


def _composite(z, doc):
    """The character as drawn: every layer at its place, bottom layer first, on white."""
    from PIL import Image
    W, H = doc["canvas"]["width"], doc["canvas"]["height"]
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    for layer in reversed(doc["layers"]):
        with z.open(layer["file"]) as f:
            im = Image.open(io.BytesIO(f.read())).convert("RGBA")
        canvas.alpha_composite(im, (int(layer["x"]), int(layer["y"])))
    return canvas


def find_points(canvas):
    """Model points in canvas pixels with their scores (raw SimCC peaks: about 2 to 8 when sure)."""
    import numpy as np
    alpha = canvas.getchannel("A")
    box = alpha.getbbox()
    if not box:
        raise ValueError("the rig's layers are empty, so there is no character to look at")
    from PIL import Image
    white = Image.new("RGBA", canvas.size, (255, 255, 255, 255))
    white.alpha_composite(canvas)
    bgr = np.ascontiguousarray(np.asarray(white.convert("RGB"))[:, :, ::-1])
    pose = _pose()
    import contextlib
    with contextlib.redirect_stdout(sys.stderr):
        keypoints, scores = pose(bgr, bboxes=[list(box)])
    return keypoints[0], scores[0], np.asarray(alpha) > 16, box


def _on_art(mask, p, reach):
    """True when the point sits on the drawing or within `reach` pixels of it."""
    H, W = mask.shape
    x, y, r = int(round(p[0])), int(round(p[1])), int(reach)
    if not (-r <= x < W + r and -r <= y < H + r):
        return False
    return bool(mask[max(0, y - r):min(H, y + r + 1), max(0, x - r):min(W, x + r + 1)].any())


def fit(doc, kp, sc, mask, box, confidence):
    bones = {b["name"]: b for b in doc["bones"]}
    reach = 0.03 * (box[3] - box[1])
    named = {n: i for i, n in enumerate(BODY)}

    def point(name, side=None):
        i = named[f"{side}_{name}"] if side else name
        return (float(kp[i][0]), float(kp[i][1])), float(sc[i])

    # Which of the model's sides is the rig's left? Usually the same; a character seen from behind flips it.
    def cost(flip):
        total = 0.0
        for s in ("l", "r"):
            m = ("r" if s == "l" else "l") if flip else s
            for joint, src in (("arm", "shoulder"), ("hand", "wrist"), ("thigh", "hip"), ("foot", "ankle")):
                b = bones.get(f"{joint}_{s}")
                if b:
                    total += abs(point(src, m)[0][0] - b["x"])
        return total
    flip = cost(True) < cost(False)
    side_of = {"l": "r", "r": "l"} if flip else {"l": "l", "r": "r"}

    moved, kept, unsure = [], [], []

    def place(bone_name, p, score):
        b = bones.get(bone_name)
        if b is None:
            return
        if b.get("from") == "art":
            kept.append(bone_name)
        elif score < confidence or not _on_art(mask, p, reach):
            unsure.append(bone_name)
        else:
            b["x"], b["y"], b["from"] = round(p[0], 2), round(p[1], 2), "pose"
            moved.append(bone_name)

    for s in ("l", "r"):
        m = side_of[s]
        for joint, src in LIMB.items():
            p, score = point(src, m)
            place(f"{joint}_{s}", p, score)
        i = HAND[m] + MIDDLE_TIP
        place(f"hand_tip_{s}", (float(kp[i][0]), float(kp[i][1])), float(sc[i]))

    def mid(a, b):
        (pa, sa), (pb, sb) = point(a, "l"), point(b, "r")
        return ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2), min(sa, sb)
    place("hips", *mid("hip", "hip"))
    place("neck", *mid("shoulder", "shoulder"))
    place("head", (float(kp[CHIN][0]), float(kp[CHIN][1])), float(sc[CHIN]))
    if "hips" in moved or "neck" in moved:                 # the spine follows its ends
        h, n = bones["hips"], bones["neck"]
        for name, f in SPINE:
            b = bones.get(name)
            if b and b.get("from") != "art":
                b["x"] = round(h["x"] + (n["x"] - h["x"]) * f, 2)
                b["y"] = round(h["y"] + (n["y"] - h["y"]) * f, 2)
                b["from"] = "pose"
                moved.append(name)
    head, tip = bones.get("head"), bones.get("head_tip")
    if head and tip and tip["y"] >= head["y"] - 1:         # keep the head bone pointing up out of the chin
        tip["y"] = head["y"] - max(2.0, 0.1 * (box[3] - box[1]))

    words = {"l": "left", "r": "right"}
    nice = lambda n: " ".join(words.get(w, w) for w in n.replace("_tip", " tip").split("_"))
    warnings = [f"The AI could not see the {', '.join(nice(n) for n in unsure)} clearly, so "
                f"{'it keeps' if len(unsure) == 1 else 'they keep'} the first guess."] if unsure else []
    if flip:
        warnings.append("The character looks seen from behind, so its left and right were read that way.")
    return moved, kept, warnings


def find_joints(inp, settings, out_dir):
    confidence = float(settings.get("confidence", 2.0))
    with zipfile.ZipFile(inp) as z:
        doc = json.loads(z.read("rig.json"))
        if doc.get("format") != RIG_FORMAT:
            raise ValueError(f"expected a {RIG_FORMAT} rig, got {doc.get('format')!r}")
        canvas = _composite(z, doc)
        kp, sc, mask, box = find_points(canvas)
        moved, kept, warnings = fit(doc, kp, sc, mask, box, confidence)
        doc["pose"] = {"model": MODEL["name"],
                       "points": {n: {"x": round(float(kp[i][0]), 2), "y": round(float(kp[i][1]), 2),
                                      "score": round(float(sc[i]), 2)} for i, n in enumerate(BODY)}}
        doc["warnings"] = list(doc.get("warnings") or []) + warnings
        doc["joints_found_with"] = MODEL
        os.makedirs(out_dir, exist_ok=True)
        out = os.path.join(out_dir, os.path.basename(inp) if inp.endswith(".rig") else "character.rig")
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as o:
            for item in z.infolist():
                if item.filename != "rig.json":
                    o.writestr(item, z.read(item.filename))
            with o.open("rig.json", "w") as f:          # writestr would put in the time of the run
                f.write(json.dumps(doc, indent=2).encode())
    return {"rig": {"path": out, "format": "rig",
                    "props": {"name": doc.get("name"), "width": doc["canvas"]["width"],
                              "height": doc["canvas"]["height"], "layers": len(doc["layers"]),
                              "bones": len(doc["bones"]), "moved": len(moved), "kept_from_art": len(kept),
                              "warnings": doc["warnings"]}}}


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "animation.rig-2d.find-joints":
        raise LookupError(cap)
    return {"outputs": find_joints(params["inputs"]["rig"]["path"], params.get("settings") or {},
                                   params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": "0.0.16", "bindings": ["animation.rig-2d.find-joints@1"]}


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
            resp = _error(rid, "provider.unsupported", f"rtmlib does not implement {exc}", "check machine.yaml bindings")
        except FileNotFoundError as exc:
            resp = _error(rid, "provider.missing-model", str(exc), "run: bin/cw add rtmlib (downloads the model once)")
        except ValueError as exc:
            resp = _error(rid, "input.invalid", str(exc), "rig the layered character first, then find its joints")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a .rig file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
