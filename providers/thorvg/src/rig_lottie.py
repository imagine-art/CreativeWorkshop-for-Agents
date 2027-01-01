"""Animate a cw-rig-2d@1 character rig and export an editable Lottie JSON or .lottie package.

Builds a parented Lottie null-bone hierarchy (ty=3) with art layers (ty=2) attached at exact
joint-relative offsets so the exported animation remains cleanly editable in Lottie editors,
supports built-in character presets as well as custom JSON keyframe schedules, and verifies
the exported animation by rendering sampled frames through ThorVG.
"""
import base64
import io
import json
import math
import os
import posixpath
import re
import tempfile
import zipfile

import thorvg_python as tvg
from PIL import Image, UnidentifiedImageError

from lottie_file import Stop

LOTTIE_VERSION = "5.7.4"
MAX_CANVAS_DIM = 8192
MAX_TOTAL_PIXELS = 8192 * 8192
MAX_LAYERS = 256
MAX_BONES = 256
MAX_LAYER_BYTES = 32 * 1024 * 1024
MAX_KEYFRAMES_PER_TRACK = 1000
VERIFY_MAX_WIDTH = 256

EASINGS = {
    "linear": (0.0, 0.0, 1.0, 1.0),
    "ease-in": (0.42, 0.0, 1.0, 1.0),
    "ease-out": (0.0, 0.0, 0.58, 1.0),
    "ease-in-out": (0.42, 0.0, 0.58, 1.0),
    "bounce": (0.34, 1.56, 0.64, 1.0),
}

CHAIN_LIMBS = {"tail", "hair", "ponytail", "cape", "ribbon", "ear", "wing"}


def export_lottie(rig_path, settings, out_dir, motion_path=None):
    """Export a rigged 2D character (.rig) to an animated Lottie JSON or .lottie package."""
    rig, layer_images = _load_rig(rig_path)

    fps = float(settings.get("fps", 24.0))
    duration = float(settings.get("duration", 2.0))
    preset = str(settings.get("preset", "idle"))
    fmt = str(settings.get("format", "json"))
    amplitude = float(settings.get("amplitude", 1.0))
    default_easing = str(settings.get("easing", "ease-in-out"))
    loop = bool(settings.get("loop", True))
    padding = int(settings.get("padding", 0))
    verify = bool(settings.get("verify", True))

    warnings = []
    custom_motion = None
    if motion_path:
        custom_motion = _load_motion(motion_path)
        if "fps" in custom_motion:
            fps = _require_finite_range(custom_motion["fps"], 1.0, 60.0, "motion.fps")
        if "duration" in custom_motion:
            duration = _require_finite_range(custom_motion["duration"], 0.25, 60.0, "motion.duration")
        if "loop" in custom_motion:
            if not isinstance(custom_motion["loop"], bool):
                raise Stop("motion.invalid", "motion.loop must be true or false", "set loop to true or false in motion JSON")
            loop = custom_motion["loop"]
        if "easing" in custom_motion:
            default_easing = _validate_easing_name(custom_motion["easing"])

    total_frames = max(2, round(fps * duration))
    canvas_w = int(round(rig["canvas"]["width"])) + 2 * padding
    canvas_h = int(round(rig["canvas"]["height"])) + 2 * padding
    if canvas_w > MAX_CANVAS_DIM or canvas_h > MAX_CANVAS_DIM or canvas_w * canvas_h > MAX_TOTAL_PIXELS:
        raise Stop(
            "rig.too-large",
            f"canvas {canvas_w}x{canvas_h} (including padding {padding}px) exceeds maximum supported size",
            "use a smaller rig canvas or reduce padding",
        )

    bones = rig["bones"]
    bone_map = {b["name"]: b for b in bones}

    if custom_motion is not None:
        tracks, motion_warnings = _build_custom_tracks(
            custom_motion, bone_map, fps, duration, total_frames, default_easing, loop
        )
        warnings.extend(motion_warnings)
        applied_preset = "custom"
    else:
        tracks, preset_warnings = _build_preset_tracks(
            preset, bones, bone_map, total_frames, amplitude, default_easing, loop
        )
        warnings.extend(preset_warnings)
        applied_preset = preset

    lottie_doc, raw_images, build_warnings = _assemble_lottie(
        rig=rig,
        layer_images=layer_images,
        bones=bones,
        bone_map=bone_map,
        tracks=tracks,
        canvas_w=canvas_w,
        canvas_h=canvas_h,
        fps=fps,
        total_frames=total_frames,
        padding=padding,
        embed_images=(fmt == "json"),
    )
    warnings.extend(build_warnings)

    verified = False
    frames_changed = False
    if verify:
        verify_doc = lottie_doc
        if fmt == "lottie":
            # Verify with embedded base64 images so ThorVG can load the JSON directly in memory
            verify_doc = _with_embedded_assets(lottie_doc, raw_images)
        verified, frames_changed, verify_warnings = _verify_with_thorvg(
            verify_doc, raw_images, total_frames, expect_motion=bool(tracks) and (applied_preset != "none"),
            artwork=rig["layers"]
        )
        warnings.extend(verify_warnings)

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", str(rig.get("name", "character"))).strip("-") or "character"
    if fmt == "lottie":
        out_path = os.path.join(out_dir, f"{safe_name}.lottie")
        _write_dotlottie(out_path, lottie_doc, raw_images, out_dir)
    else:
        out_path = os.path.join(out_dir, f"{safe_name}.json")
        _write_json_atomic(out_path, lottie_doc, out_dir)

    return {
        "animation": {
            "path": out_path,
            "format": fmt,
            "props": {
                "width": canvas_w,
                "height": canvas_h,
                "fps": fps,
                "duration_sec": round(total_frames / fps, 3),
                "frames": total_frames,
                "preset": applied_preset,
                "bones": len(bones),
                "layers": len(rig["layers"]),
                "animated_bones": len(tracks),
                "loop": loop,
                "verified": verified,
                "frames_changed": frames_changed,
                "warnings": warnings,
            },
        }
    }


def _load_rig(path):
    """Read and validate a cw-rig-2d@1 ZIP archive and its layer PNGs."""
    if not os.path.isfile(path) or not zipfile.is_zipfile(path):
        raise Stop(
            "rig.unreadable",
            "input is not a valid .rig archive",
            "create a 2D character rig with animation.rig-2d.from-layers first, or pass a valid .rig ZIP",
        )

    try:
        with zipfile.ZipFile(path, "r") as archive:
            names = set(archive.namelist())
            if "rig.json" not in names:
                raise Stop(
                    "rig.missing-manifest",
                    "the .rig archive does not contain rig.json",
                    "export a valid cw-rig-2d@1 archive containing rig.json and layer PNGs",
                )
            try:
                rig = json.loads(archive.read("rig.json").decode("utf-8-sig"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise Stop("rig.invalid-json", f"rig.json is not valid JSON: {exc}", "fix or regenerate rig.json") from None

            _validate_rig_schema(rig)

            layer_images = {}
            for layer in rig["layers"]:
                rel = layer["file"]
                norm = posixpath.normpath(rel)
                if rel.startswith("/") or norm.startswith("..") or "\\" in rel:
                    raise Stop(
                        "rig.unsafe-path",
                        f"layer file path {rel!r} is not a safe relative path",
                        "store layer PNGs under a relative folder such as layers/ inside the .rig archive",
                    )
                if rel not in names:
                    raise Stop(
                        "rig.missing-layer",
                        f"layer {layer['name']!r} references missing file {rel!r}",
                        "include every PNG listed in rig.json inside the .rig archive",
                    )
                info = archive.getinfo(rel)
                if info.file_size > MAX_LAYER_BYTES:
                    raise Stop(
                        "rig.layer-too-large",
                        f"layer file {rel!r} is larger than {MAX_LAYER_BYTES // (1024 * 1024)} MB",
                        "resize or compress oversized layer images before rigging",
                    )
                raw = archive.read(rel)
                try:
                    with Image.open(io.BytesIO(raw)) as img:
                        img.load()
                        w, h = img.size
                        if w <= 0 or h <= 0:
                            raise ValueError("image has zero dimensions")
                        # Normalize to RGBA PNG bytes so ThorVG and all Lottie players decode reliably
                        if img.format != "PNG" or img.mode not in ("RGBA", "RGB"):
                            buf = io.BytesIO()
                            img.convert("RGBA").save(buf, "PNG", compress_level=6)
                            raw = buf.getvalue()
                except (UnidentifiedImageError, OSError, ValueError) as exc:
                    raise Stop(
                        "rig.corrupt-layer",
                        f"layer image {rel!r} could not be read: {exc}",
                        "replace the damaged layer image with a valid PNG",
                    ) from None
                layer_images[rel] = (raw, w, h)
    except Stop:
        raise
    except (zipfile.BadZipFile, OSError, KeyError) as exc:
        raise Stop("rig.unreadable", f"could not read .rig archive: {exc}", "regenerate the .rig file") from None

    return rig, layer_images


def _validate_rig_schema(rig):
    """Validate rig.json structure, canvas, bones hierarchy, and layer metadata."""
    if not isinstance(rig, dict):
        raise Stop("rig.invalid-schema", "rig.json must be a JSON object", "regenerate rig.json")
    fmt = str(rig.get("format", ""))
    if not fmt.startswith("cw-rig-2d@"):
        raise Stop(
            "rig.unsupported-format",
            f"unsupported rig format {fmt!r} (expected cw-rig-2d@1)",
            "create the rig with animation.rig-2d.from-layers or set format to cw-rig-2d@1",
        )

    canvas = rig.get("canvas")
    if not isinstance(canvas, dict):
        raise Stop("rig.invalid-canvas", "rig.json is missing a canvas object with width and height", "add canvas width and height")
    cw, ch = canvas.get("width"), canvas.get("height")
    if not _is_finite_num(cw) or not _is_finite_num(ch) or cw <= 0 or ch <= 0:
        raise Stop("rig.invalid-canvas", "canvas width and height must be positive finite numbers", "fix canvas dimensions in rig.json")
    if cw > MAX_CANVAS_DIM or ch > MAX_CANVAS_DIM:
        raise Stop("rig.too-large", f"canvas {cw}x{ch} exceeds maximum size {MAX_CANVAS_DIM}", "resize the character art before rigging")

    bones = rig.get("bones")
    if not isinstance(bones, list) or len(bones) > MAX_BONES:
        raise Stop("rig.invalid-bones", f"bones must be a list of at most {MAX_BONES} entries", "check bones in rig.json")

    seen_bones = set()
    parents = {}
    for idx, bone in enumerate(bones):
        if not isinstance(bone, dict):
            raise Stop("rig.invalid-bones", f"bone at index {idx} must be an object", "fix bone entries in rig.json")
        name = bone.get("name")
        if not isinstance(name, str) or not name.strip():
            raise Stop("rig.invalid-bones", f"bone at index {idx} is missing a valid name", "give every bone a non-empty string name")
        if name in seen_bones:
            raise Stop("rig.duplicate-bone", f"duplicate bone name {name!r}", "ensure every bone in rig.json has a unique name")
        if not _is_finite_num(bone.get("x")) or not _is_finite_num(bone.get("y")):
            raise Stop("rig.invalid-bones", f"bone {name!r} has non-finite x/y coordinates", "set numeric x and y pivot coordinates")
        parent = bone.get("parent")
        if parent is not None and not isinstance(parent, str):
            raise Stop("rig.invalid-bones", f"bone {name!r} parent must be a bone name or null", "fix bone parent in rig.json")
        seen_bones.add(name)
        parents[name] = parent

    # Validate parent references and detect cycles
    for name, parent in parents.items():
        if parent is not None and parent not in seen_bones:
            raise Stop(
                "rig.unknown-parent",
                f"bone {name!r} references unknown parent bone {parent!r}",
                f"use null or one of the defined bones: {', '.join(sorted(seen_bones)[:10])}",
            )
    for name in parents:
        visited = set()
        cur = name
        while cur is not None:
            if cur in visited:
                raise Stop(
                    "rig.cycle",
                    f"bone hierarchy contains a cycle involving {cur!r}",
                    "break the parent cycle so the skeleton forms a tree",
                )
            visited.add(cur)
            cur = parents.get(cur)

    layers = rig.get("layers")
    if not isinstance(layers, list) or not layers or len(layers) > MAX_LAYERS:
        raise Stop("rig.invalid-layers", f"layers must be a non-empty list of at most {MAX_LAYERS} entries", "include at least one layer in rig.json")
    for idx, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise Stop("rig.invalid-layers", f"layer at index {idx} must be an object", "fix layer entries in rig.json")
        if not isinstance(layer.get("name"), str) or not layer["name"].strip():
            raise Stop("rig.invalid-layers", f"layer at index {idx} is missing a name", "give each layer a name")
        if not isinstance(layer.get("file"), str) or not layer["file"].strip():
            raise Stop("rig.invalid-layers", f"layer {layer['name']!r} is missing a file path", "specify the layer PNG file path")
        if not _is_finite_num(layer.get("x")) or not _is_finite_num(layer.get("y")):
            raise Stop("rig.invalid-layers", f"layer {layer['name']!r} has invalid x/y coordinates", "set numeric x and y on each layer")
        if "opacity" in layer and layer["opacity"] is not None:
            if not _is_finite_num(layer["opacity"]) or not (0.0 <= float(layer["opacity"]) <= 100.0):
                raise Stop("rig.invalid-layers", f"layer {layer['name']!r} opacity must be between 0 and 100", "set opacity in [0, 100]")


def _load_motion(path):
    """Read and validate an optional custom motion JSON file."""
    try:
        with open(path, "rb") as f:
            data = json.loads(f.read().decode("utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise Stop("motion.unreadable", f"motion file is not valid JSON: {exc}", "supply a valid UTF-8 JSON motion file") from None
    if not isinstance(data, dict):
        raise Stop("motion.invalid", "motion JSON must be an object with a 'bones' mapping", 'wrap bone tracks inside {"bones": {...}}')
    bones_obj = data.get("bones")
    if not isinstance(bones_obj, dict):
        raise Stop("motion.invalid", "motion JSON must include a 'bones' object mapping bone names to tracks", "add a 'bones' object to motion JSON")
    return data


def _build_custom_tracks(motion, bone_map, fps, duration, total_frames, default_easing, loop):
    """Parse custom JSON keyframe tracks into normalized per-bone Lottie keyframe lists."""
    tracks = {}
    warnings = []
    valid_props = {"rotation", "position", "scale", "opacity"}

    for bone_name, prop_map in motion["bones"].items():
        if bone_name not in bone_map:
            warnings.append(f"motion references unknown bone {bone_name!r}; skipped")
            continue
        if not isinstance(prop_map, dict):
            raise Stop("motion.invalid", f"tracks for bone {bone_name!r} must be an object", "map rotation/position/scale/opacity to keyframe lists")
        bone_tracks = {}
        for prop, kfs in prop_map.items():
            if prop not in valid_props:
                warnings.append(f"bone {bone_name!r} has unsupported track {prop!r}; skipped")
                continue
            if not isinstance(kfs, list) or not kfs:
                raise Stop("motion.invalid", f"track {bone_name}.{prop} must be a non-empty list of keyframes", "provide at least one keyframe")
            if len(kfs) > MAX_KEYFRAMES_PER_TRACK:
                raise Stop("motion.too-many-keyframes", f"track {bone_name}.{prop} exceeds {MAX_KEYFRAMES_PER_TRACK} keyframes", "reduce keyframe count")
            parsed = []
            for idx, kf in enumerate(kfs):
                if not isinstance(kf, dict):
                    raise Stop("motion.invalid", f"keyframe {idx} on {bone_name}.{prop} must be an object", 'use {"t": seconds, "v": value}')
                if "frame" in kf:
                    frame_num = _require_finite_range(kf["frame"], 0.0, float(total_frames * 2), f"{bone_name}.{prop}[{idx}].frame")
                elif "t" in kf:
                    t_sec = _require_finite_range(kf["t"], 0.0, duration * 2.0, f"{bone_name}.{prop}[{idx}].t")
                    frame_num = t_sec * fps
                else:
                    raise Stop("motion.invalid", f"keyframe {idx} on {bone_name}.{prop} needs 't' (seconds) or 'frame'", "specify 't' or 'frame'")
                if "v" not in kf:
                    raise Stop("motion.invalid", f"keyframe {idx} on {bone_name}.{prop} is missing 'v'", "specify keyframe value 'v'")
                val = _parse_track_value(prop, kf["v"], f"{bone_name}.{prop}[{idx}].v")
                easing = _parse_easing(kf.get("easing", default_easing))
                parsed.append((round(frame_num, 4), val, easing))

            parsed.sort(key=lambda item: item[0])
            # Deduplicate identical timestamps by keeping the latest entry
            deduped = []
            for item in parsed:
                if deduped and abs(deduped[-1][0] - item[0]) < 1e-4:
                    deduped[-1] = item
                else:
                    deduped.append(item)
            if loop and len(deduped) >= 2 and deduped[-1][0] < total_frames - 0.5:
                deduped.append((float(total_frames), deduped[0][1], deduped[-1][2]))
            bone_tracks[prop] = deduped
        if bone_tracks:
            tracks[bone_name] = bone_tracks

    return tracks, warnings


def _build_preset_tracks(preset, bones, bone_map, total_frames, amplitude, default_easing, loop):
    """Generate procedural skeletal keyframes for a named character motion preset."""
    if preset == "none" or not bones or amplitude == 0.0:
        return {}, []

    easing = _parse_easing(default_easing)
    tracks = {}
    warnings = []
    f = float(total_frames)

    def add_rot(name, stops):
        if name in bone_map:
            tracks.setdefault(name, {})["rotation"] = [(round(frac * f, 3), val * amplitude, easing) for frac, val in stops]

    def add_pos(name, stops):
        if name in bone_map:
            tracks.setdefault(name, {})["position"] = [
                (round(frac * f, 3), [dx * amplitude, dy * amplitude], easing) for frac, (dx, dy) in stops
            ]

    def add_scale(name, stops):
        if name in bone_map:
            tracks.setdefault(name, {})["scale"] = [
                (round(frac * f, 3), [100.0 + (sx - 100.0) * amplitude, 100.0 + (sy - 100.0) * amplitude], easing)
                for frac, (sx, sy) in stops
            ]

    def add_chains(angle, cycles=1):
        """Apply overlapping follow-through wave to tail/hair/ponytail chains."""
        by_parent = {}
        for b in bones:
            by_parent.setdefault(b.get("parent"), []).append(b)
        for b in bones:
            limb = str(b.get("limb", "")).lower()
            bname = b["name"].lower()
            is_chain = limb in CHAIN_LIMBS or any(bname.startswith(p) for p in ("tail", "ponytail", "hair", "cape"))
            if not is_chain:
                continue
            parent = bone_map.get(b.get("parent"))
            if parent and str(parent.get("limb", "")).lower() == limb and limb in CHAIN_LIMBS:
                continue
            # Walk down the chain
            chain, cur = [], b
            while cur is not None:
                chain.append(cur)
                kids = [c for c in by_parent.get(cur["name"], [])
                        if str(c.get("limb", "")).lower() == limb or c["name"].lower().startswith(bname.split("_")[0])]
                cur = kids[0] if kids else None
            for depth, cb in enumerate(chain):
                phase = depth * 0.12
                mag = angle * (1.0 + 0.15 * depth)
                stops = []
                steps = 4 * cycles
                for i in range(steps + 1):
                    frac = i / steps
                    val = math.sin(2.0 * math.pi * (cycles * frac - phase)) * mag
                    stops.append((frac, round(val, 2)))
                if loop and stops:
                    stops[-1] = (1.0, stops[0][1])
                add_rot(cb["name"], stops)

    if preset == "idle":
        add_pos("hips", [(0.0, (0, 0)), (0.5, (0, -4.5)), (1.0, (0, 0))])
        add_rot("spine", [(0.0, 0), (0.5, 1.5), (1.0, 0)])
        add_rot("torso", [(0.0, 0), (0.5, -1.5), (1.0, 0)])
        add_rot("neck", [(0.0, 0), (0.5, 1.5), (1.0, 0)])
        add_rot("head", [(0.0, 0), (0.25, 2.5), (0.75, -2.5), (1.0, 0)])
        add_rot("arm_l", [(0.0, 2), (0.5, -4), (1.0, 2)])
        add_rot("forearm_l", [(0.0, 3), (0.25, 6), (0.75, 0), (1.0, 3)])
        add_rot("arm_r", [(0.0, -2), (0.5, 4), (1.0, -2)])
        add_rot("forearm_r", [(0.0, -3), (0.25, -6), (0.75, 0), (1.0, -3)])
        add_chains(7.0, cycles=1)

    elif preset == "walk":
        add_pos("hips", [(0.0, (0, 4)), (0.25, (0, -6)), (0.5, (0, 4)), (0.75, (0, -6)), (1.0, (0, 4))])
        add_rot("hips", [(0.0, -2), (0.25, 0), (0.5, 2), (0.75, 0), (1.0, -2)])
        add_rot("torso", [(0.0, 3), (0.25, 0), (0.5, -3), (0.75, 0), (1.0, 3)])
        add_rot("head", [(0.0, -2), (0.25, 1), (0.5, -2), (0.75, 1), (1.0, -2)])
        add_rot("thigh_l", [(0.0, 26), (0.25, 0), (0.5, -26), (0.75, 0), (1.0, 26)])
        add_rot("calf_l", [(0.0, 6), (0.25, 32), (0.5, 8), (0.75, 4), (1.0, 6)])
        add_rot("foot_l", [(0.0, -8), (0.25, 10), (0.5, 4), (0.75, -4), (1.0, -8)])
        add_rot("thigh_r", [(0.0, -26), (0.25, 0), (0.5, 26), (0.75, 0), (1.0, -26)])
        add_rot("calf_r", [(0.0, 8), (0.25, 4), (0.5, 6), (0.75, 32), (1.0, 8)])
        add_rot("foot_r", [(0.0, 4), (0.25, -4), (0.5, -8), (0.75, 10), (1.0, 4)])
        add_rot("arm_l", [(0.0, -22), (0.25, 0), (0.5, 22), (0.75, 0), (1.0, -22)])
        add_rot("forearm_l", [(0.0, -14), (0.25, -6), (0.5, -20), (0.75, -8), (1.0, -14)])
        add_rot("arm_r", [(0.0, 22), (0.25, 0), (0.5, -22), (0.75, 0), (1.0, 22)])
        add_rot("forearm_r", [(0.0, 20), (0.25, 8), (0.5, 14), (0.75, 6), (1.0, 20)])
        add_chains(11.0, cycles=2)

    elif preset == "wave":
        add_pos("hips", [(0.0, (0, 0)), (0.5, (0, -3)), (1.0, (0, 0))])
        add_rot("torso", [(0.0, 0), (0.2, 4), (0.8, 4), (1.0, 0)])
        add_rot("head", [(0.0, 0), (0.2, -6), (0.5, -3), (0.8, -6), (1.0, 0)])
        if "arm_r" in bone_map:
            add_rot("arm_r", [(0.0, 0), (0.2, 125), (0.8, 125), (1.0, 0)])
            add_rot("forearm_r", [(0.0, 0), (0.2, 20), (0.35, -18), (0.5, 22), (0.65, -18), (0.8, 20), (1.0, 0)])
            add_rot("hand_r", [(0.0, 0), (0.2, 12), (0.35, -14), (0.5, 14), (0.65, -14), (0.8, 12), (1.0, 0)])
        elif "arm_l" in bone_map:
            add_rot("arm_l", [(0.0, 0), (0.2, -125), (0.8, -125), (1.0, 0)])
            add_rot("forearm_l", [(0.0, 0), (0.2, -20), (0.35, 18), (0.5, -22), (0.65, 18), (0.8, -20), (1.0, 0)])
            add_rot("hand_l", [(0.0, 0), (0.2, -12), (0.35, 14), (0.5, -14), (0.65, 14), (0.8, -12), (1.0, 0)])
        if "arm_l" in bone_map and "arm_r" in bone_map:
            add_rot("arm_l", [(0.0, 0), (0.5, -5), (1.0, 0)])
        add_chains(8.0, cycles=1)

    elif preset == "jump":
        add_pos("hips", [(0.0, (0, 0)), (0.2, (0, 26)), (0.5, (0, -72)), (0.82, (0, 18)), (1.0, (0, 0))])
        add_scale("hips", [(0.0, (100, 100)), (0.2, (106, 94)), (0.4, (95, 106)), (0.82, (107, 93)), (1.0, (100, 100))])
        add_rot("torso", [(0.0, 0), (0.2, 8), (0.5, -6), (0.82, 6), (1.0, 0)])
        add_rot("head", [(0.0, 0), (0.2, -6), (0.5, 5), (0.82, -4), (1.0, 0)])
        add_rot("thigh_l", [(0.0, 0), (0.2, -26), (0.5, 14), (0.82, -20), (1.0, 0)])
        add_rot("calf_l", [(0.0, 0), (0.2, 42), (0.5, 12), (0.82, 34), (1.0, 0)])
        add_rot("thigh_r", [(0.0, 0), (0.2, 26), (0.5, -14), (0.82, 20), (1.0, 0)])
        add_rot("calf_r", [(0.0, 0), (0.2, -42), (0.5, -12), (0.82, -34), (1.0, 0)])
        add_rot("arm_l", [(0.0, 0), (0.2, 28), (0.5, -125), (0.82, 16), (1.0, 0)])
        add_rot("arm_r", [(0.0, 0), (0.2, -28), (0.5, 125), (0.82, -16), (1.0, 0)])
        add_chains(16.0, cycles=1)

    elif preset == "bounce":
        add_pos("hips", [(0.0, (0, 0)), (0.25, (0, 14)), (0.5, (0, -28)), (0.75, (0, 10)), (1.0, (0, 0))])
        add_scale("hips", [(0.0, (100, 100)), (0.25, (108, 92)), (0.5, (94, 107)), (0.75, (105, 95)), (1.0, (100, 100))])
        add_rot("head", [(0.0, 0), (0.25, 4), (0.5, -5), (0.75, 3), (1.0, 0)])
        add_rot("arm_l", [(0.0, 0), (0.25, 10), (0.5, -18), (0.75, 8), (1.0, 0)])
        add_rot("arm_r", [(0.0, 0), (0.25, -10), (0.5, 18), (0.75, -8), (1.0, 0)])
        add_chains(12.0, cycles=1)

    # Generic fallback for non-humanoid / custom bone names
    if not tracks and bones:
        warnings.append(f"rig has no standard humanoid bone names; applied generic {preset} motion to skeleton")
        roots = [b for b in bones if not b.get("parent")]
        children = [b for b in bones if b.get("parent")]
        for root in roots:
            dy = -16.0 if preset in ("jump", "bounce") else -6.0
            add_pos(root["name"], [(0.0, (0, 0)), (0.5, (0, dy)), (1.0, (0, 0))])
            if preset == "bounce":
                add_scale(root["name"], [(0.0, (100, 100)), (0.25, (106, 94)), (0.5, (95, 106)), (1.0, (100, 100))])
        swing = 20.0 if preset in ("walk", "wave", "jump") else 8.0
        for idx, child in enumerate(children):
            sign = 1.0 if idx % 2 == 0 else -1.0
            add_rot(child["name"], [(0.0, 0), (0.25, sign * swing), (0.75, -sign * swing), (1.0, 0)])

    return tracks, warnings


def _assemble_lottie(rig, layer_images, bones, bone_map, tracks, canvas_w, canvas_h, fps, total_frames, padding, embed_images):
    """Build the Lottie JSON dictionary with parented null bone layers and attached image layers."""
    warnings = []
    assets = []
    raw_images = {}
    lottie_layers = []

    # Assign unique integer layer indices: bones first (1..N), then art layers (N+1..)
    bone_ind = {b["name"]: idx + 1 for idx, b in enumerate(bones)}
    next_ind = len(bones) + 1

    # Art layers go first in Lottie's layers array (index 0 = drawn on top, matching PSD/rig order)
    for idx, layer in enumerate(rig["layers"]):
        rel = layer["file"]
        raw, img_w, img_h = layer_images[rel]
        asset_id = f"img_{idx:03d}"
        raw_images[asset_id] = raw

        if embed_images:
            b64 = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
            assets.append({"id": asset_id, "w": img_w, "h": img_h, "u": "", "p": b64, "e": 1})
        else:
            assets.append({"id": asset_id, "w": img_w, "h": img_h, "u": "images/", "p": f"{asset_id}.png", "e": 0})

        bone_name = layer.get("bone")
        layer_opacity = float(layer.get("opacity", 100.0)) if layer.get("opacity") is not None else 100.0
        entry = {
            "ddd": 0,
            "ind": next_ind,
            "ty": 2,
            "nm": layer["name"],
            "refId": asset_id,
            "sr": 1,
            "ks": {
                # Lottie parenting carries transforms, but the image must carry its own fade.
                "o": _encode_scalar_track(
                    [(frame, value * layer_opacity / 100, easing)
                     for frame, value, easing in tracks.get(bone_name, {}).get("opacity", [])], layer_opacity),
                "r": {"a": 0, "k": 0},
                "a": {"a": 0, "k": [0, 0, 0]},
                "s": {"a": 0, "k": [100, 100, 100]},
            },
            "ao": 0,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        }
        next_ind += 1

        if bone_name and bone_name in bone_map:
            bone = bone_map[bone_name]
            entry["parent"] = bone_ind[bone_name]
            lx = round(float(layer["x"]) - float(bone["x"]), 3)
            ly = round(float(layer["y"]) - float(bone["y"]), 3)
            entry["ks"]["p"] = {"a": 0, "k": [lx, ly, 0]}
        else:
            if bone_name:
                warnings.append(f"layer {layer['name']!r} references unknown bone {bone_name!r}; placed unparented")
            lx = round(float(layer["x"]) + padding, 3)
            ly = round(float(layer["y"]) + padding, 3)
            entry["ks"]["p"] = {"a": 0, "k": [lx, ly, 0]}

        lottie_layers.append(entry)

    # Null bone layers (ty=3) establish the editable skeletal hierarchy
    for bone in bones:
        name = bone["name"]
        parent_name = bone.get("parent")
        if parent_name and parent_name in bone_map:
            parent = bone_map[parent_name]
            base_x = float(bone["x"]) - float(parent["x"])
            base_y = float(bone["y"]) - float(parent["y"])
        else:
            base_x = float(bone["x"]) + padding
            base_y = float(bone["y"]) + padding

        bone_tracks = tracks.get(name, {})
        ks = {
            "o": {"a": 0, "k": 100},
            "r": _encode_scalar_track(bone_tracks.get("rotation"), default=0.0),
            "p": _encode_position_track(bone_tracks.get("position"), base_x, base_y),
            "a": {"a": 0, "k": [0, 0, 0]},
            "s": _encode_scale_track(bone_tracks.get("scale")),
        }

        null_layer = {
            "ddd": 0,
            "ind": bone_ind[name],
            "ty": 3,
            "nm": f"bone:{name}",
            "sr": 1,
            "ks": ks,
            "ao": 0,
            "ip": 0,
            "op": total_frames,
            "st": 0,
            "bm": 0,
        }
        if parent_name and parent_name in bone_ind:
            null_layer["parent"] = bone_ind[parent_name]
        lottie_layers.append(null_layer)

    lottie_doc = {
        "v": LOTTIE_VERSION,
        "fr": fps,
        "ip": 0,
        "op": total_frames,
        "w": canvas_w,
        "h": canvas_h,
        "nm": str(rig.get("name", "Character")),
        "ddd": 0,
        "assets": assets,
        "layers": lottie_layers,
    }
    return lottie_doc, raw_images, warnings


def _encode_scalar_track(keyframes, default):
    if not keyframes:
        return {"a": 0, "k": round(default, 3)}
    if len(keyframes) == 1:
        return {"a": 0, "k": round(float(keyframes[0][1]), 3)}
    encoded = []
    for idx, (frame, val, easing) in enumerate(keyframes):
        item = {"t": frame, "s": [round(float(val), 3)]}
        if idx < len(keyframes) - 1:
            if easing == "hold":
                item["h"] = 1
            else:
                ox, oy, ix, iy = easing
                item["o"] = {"x": [ox], "y": [oy]}
                item["i"] = {"x": [ix], "y": [iy]}
        encoded.append(item)
    return {"a": 1, "k": encoded}


def _encode_position_track(keyframes, base_x, base_y):
    if not keyframes:
        return {"a": 0, "k": [round(base_x, 3), round(base_y, 3), 0]}
    if len(keyframes) == 1:
        dx, dy = keyframes[0][1]
        return {"a": 0, "k": [round(base_x + dx, 3), round(base_y + dy, 3), 0]}
    encoded = []
    for idx, (frame, (dx, dy), easing) in enumerate(keyframes):
        item = {"t": frame, "s": [round(base_x + dx, 3), round(base_y + dy, 3), 0]}
        if idx < len(keyframes) - 1:
            if easing == "hold":
                item["h"] = 1
            else:
                ox, oy, ix, iy = easing
                item["o"] = {"x": ox, "y": oy}
                item["i"] = {"x": ix, "y": iy}
        encoded.append(item)
    return {"a": 1, "k": encoded}


def _encode_scale_track(keyframes):
    if not keyframes:
        return {"a": 0, "k": [100, 100, 100]}
    if len(keyframes) == 1:
        sx, sy = keyframes[0][1]
        return {"a": 0, "k": [round(sx, 3), round(sy, 3), 100]}
    encoded = []
    for idx, (frame, (sx, sy), easing) in enumerate(keyframes):
        item = {"t": frame, "s": [round(sx, 3), round(sy, 3), 100]}
        if idx < len(keyframes) - 1:
            if easing == "hold":
                item["h"] = 1
            else:
                ox, oy, ix, iy = easing
                item["o"] = {"x": [ox, ox, ox], "y": [oy, oy, oy]}
                item["i"] = {"x": [ix, ix, ix], "y": [iy, iy, iy]}
        encoded.append(item)
    return {"a": 1, "k": encoded}


def _verify_with_thorvg(lottie_doc, raw_images, total_frames, expect_motion, artwork=None):
    """Render sampled frames through ThorVG to verify assets decode and motion renders cleanly."""
    warnings = []
    engine = tvg.Engine()
    if engine.init(threads=0) != tvg.Result.SUCCESS:
        raise RuntimeError("ThorVG engine failed to initialize")

    for asset_id, raw in raw_images.items():
        if tvg.Picture(engine).load_data(raw, "", None, copy=True) != tvg.Result.SUCCESS:
            raise Stop(
                "rig.unreadable-layer",
                f"ThorVG could not decode layer image {asset_id}",
                "re-export the rig with standard RGBA PNG layer images",
            )

    w = int(lottie_doc["w"])
    h = int(lottie_doc["h"])
    scale = min(1.0, VERIFY_MAX_WIDTH / max(1, w))
    vw = max(1, round(w * scale))
    vh = max(1, round(h * scale))

    anim = tvg.LottieAnimation(engine)
    canvas = tvg.SwCanvas(engine)
    pic = anim.get_picture()
    probe = {**lottie_doc, "op": lottie_doc["op"] + 1}
    if pic.load_data(json.dumps(probe).encode("utf-8"), "lottie", None, copy=True) != tvg.Result.SUCCESS:
        raise Stop("animation.verify-failed", "ThorVG rejected the generated Lottie JSON", "check rig coordinates and motion values")
    if pic.set_size(vw, vh) != tvg.Result.SUCCESS:
        raise RuntimeError("ThorVG failed to set preview size")
    if canvas.set_target(vw, vh, cs=tvg.Colorspace.ABGR8888S) != tvg.Result.SUCCESS:
        raise RuntimeError("ThorVG failed to set canvas target")
    if canvas.add(pic) != tvg.Result.SUCCESS:
        raise RuntimeError("ThorVG failed to add animation to canvas")

    sample_frames = sorted({0, max(1, total_frames // 4), max(1, total_frames // 2)})
    rendered, clear = [], []
    for fnum in sample_frames:
        anim.set_frame(min(fnum, total_frames - 1))
        if canvas.update() != tvg.Result.SUCCESS or canvas.draw(True) != tvg.Result.SUCCESS or canvas.sync() != tvg.Result.SUCCESS:
            raise RuntimeError(f"ThorVG failed to draw verification frame {fnum}")
        img = canvas.get_pillow()
        if img.getbbox() is None:
            clear.append(fnum)
        rendered.append(img.tobytes())

    if clear:
        if not artwork or len(clear) == len(rendered) or not any(layer["ks"]["o"]["a"] for layer in lottie_doc["layers"]):
            raise Stop(
                "animation.nothing-drawn",
                f"verification frame {clear[0]} rendered completely empty",
                "check that layer PNGs have visible pixels inside the rig canvas",
            )
        # A fade can intentionally leave a frame clear. Still check every sampled pose
        # with the original artwork opacity, so missing art and off-canvas poses fail.
        layers = list(lottie_doc["layers"])
        for i, layer in enumerate(artwork):
            opacity = layer.get("opacity")
            original = _encode_scalar_track(None, 100 if opacity is None else float(opacity))
            layers[i] = {**layers[i], "ks": {**layers[i]["ks"], "o": original}}
        _verify_with_thorvg({**lottie_doc, "layers": layers}, raw_images, total_frames, False)

    frames_changed = any(buf != rendered[0] for buf in rendered[1:])
    if expect_motion and not frames_changed:
        warnings.append("sampled frames looked identical; keyframes may only target bones with no attached layers")

    return True, frames_changed, warnings


def _with_embedded_assets(lottie_doc, raw_images):
    assets = []
    for asset in lottie_doc["assets"]:
        aid = asset["id"]
        if aid in raw_images:
            b64 = "data:image/png;base64," + base64.b64encode(raw_images[aid]).decode("ascii")
            assets.append({**asset, "u": "", "p": b64, "e": 1})
        else:
            assets.append(asset)
    return {**lottie_doc, "assets": assets}


def _write_json_atomic(out_path, doc, out_dir):
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        staged = os.path.join(work, "animation.json")
        with open(staged, "w", encoding="utf-8") as f:
            json.dump(doc, f, separators=(",", ":"), ensure_ascii=False)
        os.replace(staged, out_path)


def _write_dotlottie(out_path, doc, raw_images, out_dir):
    manifest = {
        "version": "1.0",
        "generator": "CreativeWorkshop animation.rig-2d.lottie",
        "activeAnimationId": "main",
        "animations": [{"id": "main", "loop": True, "speed": 1.0, "direction": 1}],
    }
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        staged = os.path.join(work, "animation.lottie")
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr(zipfile.ZipInfo("manifest.json"), json.dumps(manifest, separators=(",", ":")).encode("utf-8"))
            z.writestr(zipfile.ZipInfo("animations/main.json"), json.dumps(doc, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
            for asset_id in sorted(raw_images):
                z.writestr(zipfile.ZipInfo(f"images/{asset_id}.png"), raw_images[asset_id])
        os.replace(staged, out_path)


def _parse_track_value(prop, val, label):
    if prop == "rotation":
        if not _is_finite_num(val):
            raise Stop("motion.invalid", f"{label} must be a finite number of degrees", "set rotation value to a number")
        return float(val)
    if prop == "opacity":
        return _require_finite_range(val, 0.0, 100.0, label)
    if prop in ("position", "scale"):
        if not isinstance(val, (list, tuple)) or len(val) < 2 or not _is_finite_num(val[0]) or not _is_finite_num(val[1]):
            raise Stop("motion.invalid", f"{label} must be a 2-element numeric list [x, y]", "use [x, y] numbers")
        return [float(val[0]), float(val[1])]
    raise Stop("motion.invalid", f"unsupported property {prop!r}", "use rotation, position, scale, or opacity")


def _parse_easing(value):
    if isinstance(value, str):
        key = value.strip().lower()
        if key == "hold":
            return "hold"
        if key in EASINGS:
            return EASINGS[key]
        raise Stop(
            "motion.invalid-easing",
            f"unknown easing {value!r}",
            f"use one of {', '.join(sorted(EASINGS))}, hold, or a 4-number cubic bezier [ox, oy, ix, iy]",
        )
    if isinstance(value, (list, tuple)) and len(value) == 4 and all(_is_finite_num(x) for x in value):
        ox, oy, ix, iy = [float(x) for x in value]
        if not (0.0 <= ox <= 1.0 and 0.0 <= ix <= 1.0):
            raise Stop("motion.invalid-easing", "cubic bezier x handles must be between 0 and 1", "clamp ox and ix to [0, 1]")
        return (ox, oy, ix, iy)
    raise Stop("motion.invalid-easing", f"invalid easing {value!r}", "use a named easing or [ox, oy, ix, iy]")


def _validate_easing_name(value):
    if not isinstance(value, str) or value.strip().lower() not in EASINGS:
        raise Stop("motion.invalid-easing", f"unknown default easing {value!r}", f"use one of {', '.join(sorted(EASINGS))}")
    return value.strip().lower()


def _require_finite_range(value, low, high, label):
    if not _is_finite_num(value) or not (low <= float(value) <= high):
        raise Stop("motion.invalid", f"{label} must be between {low} and {high}", f"set {label} within [{low}, {high}]")
    return float(value)


def _is_finite_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
