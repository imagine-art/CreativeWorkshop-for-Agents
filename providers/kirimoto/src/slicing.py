"""Turn a model into G-code: settings in everyday words in, Kiri:Moto's own settings out."""
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

import nodejs_wheel
import numpy as np

import model
from stop import Stop

VERSION = "4.7.3"
HERE = os.path.dirname(os.path.abspath(__file__))
PATTERNS = {"gyroid": "gyroid", "grid": "grid", "triangles": "triangle", "honeycomb": "hex"}
# Kiri:Moto's density is not the share of the room that gets filled: 15 percent honeycomb fills 38. These are
# pairs of its density and the share that came out, measured in the G-code of a large block.
FILLED = {
    "grid": ((0, 0), (1.5, 2.1), (3, 4.2), (6, 8.3), (10, 13.6), (20, 26.5), (30, 38.4), (45, 55.3), (60, 71), (80, 89.6), (94, 101.5)),
    "triangles": ((0, 0), (1.5, 2.7), (3, 5.3), (6, 10.4), (10, 16.8), (20, 30.7), (30, 42.3), (45, 56.4), (60, 68.2), (80, 81.2), (94, 89)),
    "honeycomb": ((0, 0), (1.5, 4.3), (3, 8.8), (6, 16.9), (10, 26.6), (20, 47.5), (30, 63.5), (45, 82.8), (60, 97.2)),
}
SOLID = 95              # percent from which lines side by side take the place of a pattern
# nozzle and bed in degrees, fan from 0 to 255, top speed in mm/s, grams per cubic centimetre, cubic millimetres per second
MATERIALS = {
    "pla": (205, 60, 255, 500, 1.24, 12),
    "petg": (235, 80, 128, 80, 1.27, 9),
    "abs": (245, 100, 0, 100, 1.04, 11),
    "tpu": (225, 50, 128, 30, 1.21, 4),
}
# What programs that show G-code call the lines, so that they can colour them.
LINES = {"brim": "SKIRT", "shells": "WALL-OUTER", "solid fill": "SKIN", "sparse infill": "FILL", "support": "SUPPORT"}
ROOM = 3                # millimetres between the model and the skirt
# Kiri:Moto takes a line as round, so a flat one needs this much more. It counts the factor twice in solid layers.
FLAT = 4 / math.pi


def _node():
    folder = os.path.dirname(nodejs_wheel.__file__)
    return os.path.join(folder, "node.exe") if os.name == "nt" else os.path.join(folder, "bin", "node")


def _density(pattern, percent):
    """Kiri:Moto's density for the share of the inside to fill, in percent."""
    if percent <= 0:
        return 0
    if percent >= SOLID:
        return 1
    if pattern == "gyroid":     # our own, which fills what it is told (see gyroid.mjs)
        return percent / 100
    sets, fills = zip(*FILLED[pattern])
    return float(np.interp(percent, fills, sets)) / 100


def _settings(s, heat, bed):
    nozzle, layer = float(s.get("nozzle", 0.4)), float(s.get("layer_height", 0.2))
    _, _, fan, fastest, _, flow = MATERIALS[s.get("material", "pla")]
    if layer > 0.75 * nozzle + 1e-9:
        raise Stop("settings.layer-height", f"layers of {layer:g} mm are too thick for a nozzle of {nozzle:g} mm",
                   f"use a layer_height of {math.floor(75 * nozzle) / 100:g} or less")
    # Faster than this, the plastic does not melt in time.
    speed = min(float(s.get("speed", 50)), fastest, flow / (nozzle * layer))
    slow = min(20, speed)
    hold, pattern = s.get("hold", "skirt"), s.get("pattern", "gyroid")
    solid = max(3, math.ceil(0.8 / layer - 1e-9))
    first = max(layer, min(0.2, 0.5 * nozzle))
    return speed, {
        "sliceHeight": layer, "firstSliceHeight": first, "sliceAdaptive": False, "sliceMinHeight": 0, "sliceLineWidth": 0,
        "sliceShells": int(s.get("walls", 3)), "sliceTopLayers": solid, "sliceBottomLayers": solid,
        "sliceShellOrder": "in-out", "sliceLayerStart": "last", "sliceDetectThin": "basic",
        "sliceFillSparse": _density(pattern, float(s.get("infill", 15))), "sliceFillType": PATTERNS[pattern],
        "sliceFillAngle": 45, "sliceFillOverlap": 0.35, "sliceFillWidth": 1, "sliceFillGrow": 0, "sliceFillRepeat": 1,
        "sliceSolidMinArea": 1, "sliceSolidMinThick": 0.4,
        "sliceSupportType": "automatic" if s.get("supports", "auto") == "auto" else "disabled",
        "sliceSupportAngle": float(s.get("overhang", 50)), "sliceSupportDensity": 0.15, "sliceSupportExtra": 0,
        "sliceSupportGap": 1, "sliceSupportNozzle": 0, "sliceSupportOffset": nozzle, "sliceSupportOutline": True,
        "firstLayerRate": slow, "firstLayerFillRate": slow, "firstLayerFanSpeed": 0,
        "outputFeedrate": speed, "outputFinishrate": speed * 0.7, "outputSeekrate": max(120, speed), "outputMinSpeed": min(10, speed),
        "outputShortPoly": 50, "outputMinLayerTime": 8, "outputMaxFlowrate": flow,
        "outputShellMult": FLAT, "outputSparseMult": FLAT, "outputFillMult": math.sqrt(FLAT),
        "outputRaft": hold == "raft", "outputRaftSpacing": 0.2,
        "outputBrimCount": {"skirt": 2, "brim": math.ceil(5 / nozzle)}.get(hold, 0), "outputBrimOffset": ROOM if hold == "skirt" else 0,
        "outputRetractDist": float(s.get("retraction", 1)), "outputRetractSpeed": 35, "outputRetractDwell": 0, "zHopDistance": 0.2,
        "outputFanSpeed": fan, "outputFanLayer": 1, "outputTemp": heat, "outputBedTemp": bed,
        "outputCoastDist": 0, "outputAvoidGaps": True, "outputLayerRetract": False, "ranges": [],
    }


def _edge(s):
    """Millimetres on the plate around the model."""
    nozzle = float(s.get("nozzle", 0.4))
    return {"skirt": ROOM + 2 * nozzle, "brim": 5 + nozzle, "raft": 4 + 4 * nozzle}.get(s.get("hold", "skirt"), 0)


def _check_size(size, s):
    bed = [float(s.get("bed_width", 220)), float(s.get("bed_depth", 220)), float(s.get("bed_height", 250))]
    words = " x ".join(f"{v:.0f}" for v in size)
    room = " x ".join(f"{v:g}" for v in bed)
    if any(a > b + 1e-6 for a, b in zip(size, bed)):
        fit = 0.95 * min(b / a for a, b in zip(size, bed)) * size[2]
        raise Stop("mesh.too-large", f"the model is {words} mm, but the printer has room for {room} mm",
                   f"print it smaller with a height of {max(1, math.floor(fit))}, or give the size of your printer with bed_width, bed_depth and bed_height")
    edge = _edge(s)
    if edge and any(a + 2 * edge > b + 1e-6 for a, b in zip(size[:2], bed)):
        if s.get("hold", "skirt") == "skirt":
            return dict(s, hold="none"), ["There is no room for a skirt around the model, so it is left out."]
        raise Stop("mesh.no-edge", f"the model is {words} mm, so a {s['hold']} does not fit on the bed",
                   "print it smaller with height, or use the setting hold: none")
    return s, []


def _code(text, heat, bed):
    lines = [line.strip() for part in text.splitlines() for line in part.split("|")]
    return [line.replace("{nozzle}", str(heat)).replace("{bed}", str(bed)) for line in lines if line]


def _start(s, heat, bed):
    if s.get("start_code", "").strip():
        return _code(s["start_code"], heat, bed)
    warm = [f"M140 S{bed} ; warm up the bed"] if bed else []
    wait = [f"M190 S{bed} ; wait for the bed"] if bed else []
    return [*warm, f"M104 S{heat} ; warm up the nozzle", "G28 ; find 0, 0, 0", *wait, f"M109 S{heat} ; wait for the nozzle"]


def _end(s, heat, bed, top):
    if s.get("end_code", "").strip():
        return _code(s["end_code"], heat, bed)
    lift = min(top + 10, float(s.get("bed_height", 250)))
    depth = float(s.get("bed_depth", 220))
    x, y = (0, depth) if s.get("center", "corner") == "corner" else (0, depth / 2)
    pull = [f"G1 E-{float(s.get('retraction', 1)):g} F2100 ; keep the nozzle from dripping"] if float(s.get("retraction", 1)) else []
    return [*pull, f"G1 Z{lift:.2f} F600 ; move away", f"G1 X{x:g} Y{y:g} F6000", "M107 ; fan off", "M104 S0 ; nozzle off", "M140 S0 ; bed off", "M84 ; motors off"]


def _told(line):
    """Kiri:Moto's notes between the moves, in the form that other programs read."""
    if line.startswith(";; --- layer "):
        return f";LAYER:{line.split()[3]}"
    if line.startswith("; feature "):
        return f";TYPE:{LINES.get(line[10:], line[10:].upper())}"
    return line


def _too_thin():
    return Stop("mesh.too-thin", "the model is too thin or too small for this nozzle", "print it larger with height, or use a finer nozzle")


def _run(shape, process, s, folder):
    triangles, made, job = (os.path.join(folder, name) for name in ("triangles.bin", "print.gcode", "job.json"))
    shape.triangles.astype("<f4").tofile(triangles)
    middle = s.get("center", "corner") == "middle"
    device = {
        "bedWidth": float(s.get("bed_width", 220)), "bedDepth": float(s.get("bed_depth", 220)), "maxHeight": float(s.get("bed_height", 250)),
        "bedRound": False, "bedBelt": False, "originCenter": middle, "extrudeAbs": False, "fwRetract": False,
        "gcodeTime": 0.8,       # makes the time 1.2 times the plain distance over speed, for slowing down in corners
        # Kiri:Moto runs what stands in braces as a script, so the person's own start and end codes are never given to it.
        "gcodePre": [";; PREAMBLE OFF", "G90", "M83"], "gcodePost": [], "gcodeFan": ["M106 S{fan_speed}"], "gcodeLayer": [], "gcodeTrack": [],
        "extruders": [{"extFilament": float(s.get("filament", 1.75)), "extNozzle": float(s.get("nozzle", 0.4)), "extOffsetX": 0, "extOffsetY": 0}],
    }
    with open(job, "w", encoding="utf-8") as f:
        json.dump({"triangles": triangles, "output": made, "device": device, "process": process}, f)
    done = subprocess.run([_node(), "--import", Path(HERE, "hooks.mjs").as_uri(), os.path.join(HERE, "engine.mjs"), job],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if done.returncode and "heap out of memory" in done.stderr:
        raise Stop("slicing.too-much", "the plan for a print this large and full does not fit in memory",
                   "use the grid pattern, which has longer lines, or less infill or thicker layers")
    if done.returncode:
        said = re.findall(r"^(?:\w*Error): (.+)$", done.stderr, re.M)
        raise Stop("slicing.failed", f"the model could not be turned into layers: {said[-1] if said else done.stderr.strip()[-200:]}", model.REPAIR)
    result = json.loads(done.stdout)
    if not result["printed"]:
        raise _too_thin()
    return made, result


def write(path, s, out_dir):
    usual = MATERIALS[s.get("material", "pla")]
    heat = int(s.get("nozzle_temperature", 0)) or usual[0]
    bed = int(s.get("bed_temperature", -1))
    bed = usual[1] if bed < 0 else bed
    shape, notes = model.read(path, s.get("up", "auto"), float(s.get("height", 0)))
    size = shape.size
    s, more = _check_size(size, s)
    notes += more
    speed, process = _settings(s, heat, bed)
    if size[2] < process["firstSliceHeight"]:
        raise _too_thin()
    if speed < float(s.get("speed", 50)) - 1e-6 and float(s.get("speed", 50)) != 50:        # 50 is the default, so nobody asked for it
        notes.append(f"The speed is {speed:.0f} mm/s, the most that this material and nozzle manage.")
    if s.get("supports", "auto") == "none" and model.hanging(shape, float(s.get("overhang", 50))) > 20:
        notes.append("Parts of the model hang in the air and there are no supports, so they can sag. Use supports: auto to add them.")

    out = os.path.join(out_dir, "print.gcode")
    with tempfile.TemporaryDirectory(prefix="slice-", dir=out_dir) as folder:
        made, result = _run(shape, process, s, folder)
        if result["lost"] * process["sliceHeight"] > 1:         # millimetres; the last bit of a tip is always too thin
            notes.append("Some parts of the model are thinner than the nozzle, so they are not printed. Print it larger with height, or use a finer nozzle.")
        thick = float(s.get("filament", 1.75))
        grams = result["filament"] * math.pi * (thick / 2) ** 2 * usual[4] / 1000
        minutes = max(1, round(result["seconds"] / 60))
        facts = [f"Made with CreativeWorkshop and Kiri:Moto {VERSION}", f"size: {' x '.join(f'{v:.2f}' for v in size)} mm",
                 f"layers: {result['layers']}", f"time: about {minutes} min",
                 f"filament: {result['filament'] / 1000:.2f} m, {grams:.1f} g of {s.get('material', 'pla').upper()}"]
        with open(made, encoding="utf-8") as f, open(out, "w", encoding="utf-8", newline="\n") as g:
            g.writelines(f"; {line}\n" for line in facts)
            g.writelines(f"{line}\n" for line in _start(s, heat, bed))
            g.writelines(_told(line.rstrip()) + "\n" for line in f if not line.startswith(("; start object", "; end object", "; --- ")))
            g.writelines(f"{line}\n" for line in _end(s, heat, bed, size[2]))
    props = {"format": "gcode", "size_mm": [round(float(v), 2) for v in size], "layers": result["layers"], "minutes": minutes,
             "filament_m": round(result["filament"] / 1000, 2), "grams": round(grams, 1), "supports": result["supported"],
             "nozzle_temperature": heat, "bed_temperature": bed}
    if notes:
        props["warnings"] = notes
    return {"toolpath": {"path": out, "format": "gcode", "props": props}}
