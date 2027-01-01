"""duik provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

Turns a Rig into an After Effects host bundle (ADR 0001). Nothing runs After Effects here and
nothing gets installed there: the bundle holds one script, the art, Duik's own human armature
moved onto the character's joints (.oco), and Duik's API files fetched at a pinned tag.
"""
import copy
import json
import os
import re
import shutil
import sys
import zipfile

PROVIDER = "duik"
HERE = os.path.dirname(os.path.abspath(__file__))
OCO_TEMPLATE = "src/Scripts/ScriptUI Panels/inc/oco/human_advanced.oco"

# Duik's advanced human armature (collarbones, two-part spine, toes, heels) → tool-neutral Rig bone
SPINE = {"Hips": "hips", "Spine": "spine", "Spine 2": "spine2", "Torso": "torso", "Neck": "neck",
         "Head": "head", "Spine_Tip": "head_tip"}
ARM = {"Shoulder": "clavicle", "Arm": "arm", "Forearm": "forearm", "Hand": "hand", "Arm_Tip": "hand_tip"}
LEG = {"Thigh": "thigh", "Calf": "calf", "Foot": "foot", "Toes": "toes", "Leg_Tip": "foot_tip", "Heel": "heel"}
CHAIN_TYPES = {"tail": ("tail1", "tail2", "tail3"), "hair": ("hair1", "hair2", "hair3")}

README = """{name}: an After Effects rig, made with Duik Angela

1. Unzip this folder anywhere.
2. In After Effects: File > Scripts > Run Script File, pick {script}.

You get a comp named "{name}" with every body part on its own layer, Duik bones on the joints,
and{controls}. Undo removes it all in one step.

Nothing to install: Duik's API is in duik/ (GPL-3.0, https://github.com/RxLaboratory/Duik).
Want the full Duik panel for tweaking? Get it free from https://rxlaboratory.org/tools/duik-angela/
{warnings}"""


def _source_dir():
    src = os.environ.get("CW_SOURCE_DIR") or os.path.join(os.path.dirname(os.path.dirname(sys.executable)), "source")
    if not os.path.isfile(os.path.join(src, "dist", "Duik_api.jsxinc")):
        raise FileNotFoundError(f"Duik's API files are not at {src}; run `cw add duik`")
    return src


def _lerp(a, b, f):
    return {"x": a["x"] + (b["x"] - a["x"]) * f, "y": a["y"] + (b["y"] - a["y"]) * f}


def _complete(bones):
    """Older or simpler rigs may lack Duik's extra joints: place them the way Duik's own template does."""
    b = dict(bones)
    if "neck" in b and "hips" in b:
        b.setdefault("spine", _lerp(b["hips"], b["neck"], 0.25))
        b.setdefault("spine2", _lerp(b["hips"], b["neck"], 0.5))
    for s in ("l", "r"):
        if f"arm_{s}" in b and "neck" in b:
            b.setdefault(f"clavicle_{s}", {"x": b["neck"]["x"] + (b[f"arm_{s}"]["x"] - b["neck"]["x"]) * 0.3,
                                           "y": b[f"arm_{s}"]["y"]})
        if f"foot_{s}" in b and f"foot_tip_{s}" in b:
            b.setdefault(f"toes_{s}", _lerp(b[f"foot_{s}"], b[f"foot_tip_{s}"], 0.6))
            b.setdefault(f"heel_{s}", {"x": b[f"foot_{s}"]["x"], "y": b[f"foot_tip_{s}"]["y"]})
    return b


def _armature(rig, template):
    """Duik's advanced human armature with every joint moved onto the rig's bones, plus tail and hair chains.
    Coordinates follow Duik's OCO: centimetres, y up from the ground; the character keeps Duik's proportions."""
    W, H = rig["canvas"]["width"], rig["canvas"]["height"]
    raw = {b["name"]: b for b in rig["bones"]}
    for core in ("hips", "torso", "neck", "head", "head_tip"):
        if core not in raw:
            raise ValueError(f"the rig has no {core} bone; rig the character again with a torso and a head")
    bones = _complete(raw)
    top = min(b["y"] for b in bones.values())
    bottom = max(b["y"] for b in bones.values())
    ppcm = max(bottom - top, 1.0) / float(template.get("height") or 185)
    to_oco = lambda p: (round(p["x"] / ppcm, 4), round((H - p["y"]) / ppcm, 4))
    doc = copy.deepcopy(template)
    doc.update({"name": rig["name"], "resolution": [W, H], "world": [0, H], "pixelsPerCm": ppcm,
                "width": W / ppcm, "centerOfMass": list(to_oco(bones["hips"]))})

    def place(node, names, suffix):
        key = names.get(node["name"])
        bone = bones.get(f"{key}{suffix}") if key else None
        if bone is None:
            return False
        node["x"], node["y"] = to_oco(bone)
        return all(place(child, names, suffix) for child in node.get("children", []))

    def limbs(node):
        keep = []
        for limb in node.get("limbs", []):
            names = ARM if limb["limb"] == "arm" else LEG if limb["limb"] == "leg" else SPINE
            suffix = "_" + limb["side"].lower() if limb.get("side") else ""
            if all(place(root, names, suffix) for root in limb["armature"]):
                keep.append(limb)
                for root in limb["armature"]:
                    walk(root)
        node["limbs"] = keep

    def walk(node):
        limbs(node)
        for child in node.get("children", []):
            walk(child)

    limbs(doc)
    if not doc["limbs"]:
        raise ValueError("the rig has no spine (hips, torso, neck, head); rig the character again with a torso and head")

    # Tail and hair chains: Duik's own limb and bone types, hung on the bone they grow from
    nodes = {}

    def index(node):
        for limb in node.get("limbs", []):
            for root in limb["armature"]:
                index(root)
        for child in node.get("children", []):
            index(child)
        if "name" in node:
            nodes.setdefault(node["name"], node)
    index(doc)
    by_parent = {}
    for b in rig["bones"]:
        by_parent.setdefault(b.get("parent"), []).append(b)
    duik_name = {v: k for k, v in SPINE.items()}
    for b in rig["bones"]:
        kind = b.get("limb")
        if kind not in CHAIN_TYPES or raw.get(b.get("parent"), {}).get("limb") == kind:
            continue                                          # only chain roots start a limb
        chain, cur = [], b
        while cur:
            chain.append(cur)
            nxt = [c for c in by_parent.get(cur["name"], []) if c.get("limb") == kind]
            cur = nxt[0] if nxt else None
        if len(chain) < 2:
            continue
        root_type, mid_type, end_type = CHAIN_TYPES[kind]
        built = None
        for i, cb in reversed(list(enumerate(chain))):
            last = i == len(chain) - 1
            x, y = to_oco(cb)
            node = {"name": cb["name"].replace("_", " ").title(), "x": x, "y": y, "zIndex": 0,
                    "attached": i > 0, "children": [built] if built else [], "limbs": [],
                    "type": "tip" if last else root_type if i == 0 else end_type if i == len(chain) - 2 else mid_type,
                    "envelop": {"width": 0, "offset": 0}}
            built = node
        host = nodes.get(duik_name.get(b.get("parent"), ""), nodes.get("Hips"))
        host.setdefault("limbs", []).append({"limb": kind, "type": "custom", "side": "", "location": "",
                                              "armature": [built]})
    return doc


def after_effects(inp, settings, out_dir):
    src = _source_dir()
    with zipfile.ZipFile(inp) as z:
        rig = json.loads(z.read("rig.json"))
        if not str(rig.get("format", "")).startswith("cw-rig-2d@"):
            raise ValueError("not a CreativeWorkshop 2D rig (rig.json format cw-rig-2d@1)")
        safe = re.sub(r"[^A-Za-z0-9._-]+", "-", rig["name"]).strip("-") or "character"
        root = os.path.join(out_dir, f"{safe}-after-effects")
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(os.path.join(root, "layers"))
        for layer in rig["layers"]:
            name = layer["file"]
            if not name.startswith("layers/") or ".." in name:
                raise ValueError(f"unsafe layer path {name!r} in rig.json")
            with z.open(name) as f, open(os.path.join(root, *name.split("/")), "wb") as out:
                shutil.copyfileobj(f, out)

    with open(os.path.join(src, *OCO_TEMPLATE.split("/")), encoding="utf-8") as f:
        armature = _armature(rig, json.load(f))
    with open(os.path.join(root, f"{safe}.oco"), "w", encoding="utf-8") as f:
        json.dump(armature, f, indent=1)

    character = {"name": rig["name"], "width": rig["canvas"]["width"], "height": rig["canvas"]["height"],
                 "fps": float(settings.get("fps", 24.0)), "duration": float(settings.get("duration", 10.0)),
                 "controllers": bool(settings.get("controllers", True)), "armature": f"{safe}.oco",
                 "limbs": settings.get("limbs", "straight"), "chains": settings.get("chains", "overlap"),
                 "walk": bool(settings.get("walk", False)),
                 "layers": [{k: l[k] for k in ("name", "file", "x", "y", "width", "height")} for l in rig["layers"]]}
    with open(os.path.join(HERE, "rig.jsx"), encoding="utf-8") as f:
        script = f.read().replace("\r\n", "\n").replace("/*CHARACTER*/null", json.dumps(character, indent=1))
    script_name = f"rig-{safe}.jsx"
    with open(os.path.join(root, script_name), "w", encoding="utf-8", newline="\n") as f:
        f.write(script)

    shutil.copytree(os.path.join(src, "dist"), os.path.join(root, "duik"))
    shutil.copy(os.path.join(src, "LICENSE.md"), os.path.join(root, "duik", "LICENSE.md"))
    missing = [w for w in rig.get("warnings", [])]
    with open(os.path.join(root, "README.txt"), "w", encoding="utf-8") as f:
        f.write(README.format(name=rig["name"], script=script_name,
                              controls=(" IK/FK controllers for arms, legs, spine and any tail or hair"
                                        + (", bendy limbs" if character["limbs"] == "bendy" else "")
                                        + (", and a walk cycle" if character["walk"] else ""))
                              if character["controllers"] else " no controllers (bones only)",
                              warnings=("\nNotes:\n" + "\n".join(f"- {w}" for w in missing) + "\n") if missing else ""))

    out = root + ".zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for folder, _, files in os.walk(root):
            for name in sorted(files):
                path = os.path.join(folder, name)
                with open(path, "rb") as f, z.open(os.path.relpath(path, out_dir), "w") as entry:
                    shutil.copyfileobj(f, entry)            # write would put in the time of the run
    shutil.rmtree(root, ignore_errors=True)
    limbs = sum(1 for _ in _iter_limbs(armature))
    return {"bundle": {"path": out, "format": "zip",
                       "props": {"host": "after-effects", "run": f"File > Scripts > Run Script File > {script_name}",
                                 "script": script_name, "limbs": limbs, "layers": len(rig["layers"]),
                                 "controllers": character["controllers"], "warnings": missing}}}


def _iter_limbs(node):
    for limb in node.get("limbs", []):
        yield limb
        for root in limb["armature"]:
            yield from _iter_bones(root)


def _iter_bones(bone):
    yield from _iter_limbs(bone)
    for child in bone.get("children", []):
        yield from _iter_bones(child)


def invoke(params):
    cap = params["capability"].split("@")[0]
    if cap != "animation.rig-2d.after-effects":
        raise LookupError(cap)
    return {"outputs": after_effects(params["inputs"]["rig"]["path"], params.get("settings") or {},
                                     params["output_dir"])}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": "17.1.21", "bindings": ["animation.rig-2d.after-effects@1"]}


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
            resp = _error(rid, "provider.unsupported", f"duik does not implement {exc}", "check machine.yaml bindings")
        except ValueError as exc:
            resp = _error(rid, "input.invalid", str(exc), "make the rig with animation.rig-2d.from-layers first")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a .rig file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
