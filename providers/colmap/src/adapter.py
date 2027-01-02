"""COLMAP provider: speaks provider-protocol@1 and makes a 3D model out of photos that were taken all around a thing."""
import json
import logging
import os
import sys
import tempfile

# COLMAP reports its progress where only replies belong.
REPLIES = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
os.dup2(2, 1)
# Without this, threads that wait keep their processor busy, and next to another program everything takes ten times as long.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import numpy as np  # noqa: E402
import pycolmap  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))      # tools run isolated: name our own folder
import cameras  # noqa: E402
import depth  # noqa: E402
import photos  # noqa: E402
import skin  # noqa: E402
import surface  # noqa: E402
from photos import Stop  # noqa: E402

PROVIDER, VERSION = "colmap", pycolmap.__version__
# How large the photos are when looking for the cameras and for the colours, and when measuring depth; how fine the
# surface is (each step halves the cubes), its largest number of triangles, and the largest side of its picture.
DETAIL = {"low": (1200, 640, 8, 30_000, 2048), "normal": (1600, 1000, 9, 100_000, 4096), "high": (2400, 1600, 10, 300_000, 8192)}
USUAL = 1000            # larger photos are compared at this size, too
MORE = "take 20 to 40 photos in a circle around it, each showing at least two thirds of what the one before shows, in even light and without moving the thing"


def from_photos(path, settings, out_dir):
    everything = settings["keep"] == "everything"
    size, near, tree, most, largest = DETAIL[settings["detail"]]
    with tempfile.TemporaryDirectory(dir=out_dir, ignore_cleanup_errors=True) as work:
        pictures, small, large = (os.path.join(work, name) for name in ("photos", "small", "large"))
        os.mkdir(pictures)
        names, groups, warnings = photos.read(path, pictures, size)
        found = cameras.find(pictures, groups, work)
        if found is None:
            raise Stop("photos.no-overlap", "these photos do not fit together: too few spots can be seen in several of them", MORE)
        views = cameras.straighten(pictures, found, small, near)
        if len(views) < photos.FEWEST:
            raise Stop("photos.no-overlap", f"only {len(views)} of the {len(names)} photos fit together", MORE)
        used = {view.name for view in views}
        depth.measure(views, small, (1, near / USUAL) if near > USUAL else (1,))
        cloud = surface.join(small)
        up, middle = cameras.upwards(views), cameras.target(views)
        thing, up, ground, sure = surface.choose(cloud, views, up, middle, everything)
        if len(thing[0]) < 500:
            raise Stop("photos.too-plain", "the photos fit together, but almost nothing of the thing itself could be measured",
                       "plain, shiny and see-through things cannot be measured well; put it on a patterned cloth or newspaper, "
                       "use soft light, and let it fill most of each photo" + ("" if everything else ", or set keep to everything"))
        measured = None
        if not everything:
            thing, measured = surface.carve(thing, sure, views, small, up, ground)
        points, corners = surface.cover(thing, small, tree, most)
        if len(corners) < 100:
            raise Stop("photos.too-plain", "the photos fit together, but no surface could be found in them", MORE)
        views = cameras.straighten(pictures, found, large, size)
        picture, flat, sides = skin.paint(points, corners, views, largest)
        front = views[0].place - middle
        points, measures = _stand(points, up, front, settings["height"])
        model = os.path.join(work, "model.glb")
        skin.save(model, points, corners, picture, flat, sides)
        out = os.path.join(out_dir, "model.glb")
        os.replace(model, out)
    warnings += _doubts(names, used, views, up, middle, everything, measured)
    facts = {"photos": len(names), "photos_used": len(used), "faces": len(corners), "texture": list(sides),
             "size_m": [round(float(number), 4) for number in measures]}
    if measured is not None:
        facts["measured"] = round(float(measured), 2)
    report = os.path.join(out_dir, "report.json")
    with open(report, "w", encoding="utf-8", newline="\n") as file:
        json.dump({**facts, "used": [names[name] for name in sorted(used)], "not_used": [names[name] for name in sorted(set(names) - used)],
                   "warnings": warnings}, file, indent=2, ensure_ascii=False)
    props = {"format": "glb", **facts}
    if warnings:
        props["warnings"] = warnings
    return {"mesh": {"path": out, "format": "glb", "props": props}, "report": {"path": report, "format": "json", "props": {"photos_used": len(used)}}}


def _stand(points, up, front, height):
    """Upright, as tall as asked, in the middle of the ground, and facing forwards what the first photo showed."""
    front = front - up * (front @ up)
    if np.linalg.norm(front) < 1e-6:
        front = np.cross(up, [1, 0, 0] if abs(up[0]) < 0.9 else [0, 1, 0])
    front /= np.linalg.norm(front)
    points = points @ np.stack([np.cross(up, front), up, front]).T
    low, high = points.min(0), points.max(0)
    points = (points - [(low[0] + high[0]) / 2, low[1], (low[2] + high[2]) / 2]) * (height / max(high[1] - low[1], 1e-9))
    return points, np.ptp(points, 0)


def _doubts(names, used, views, up, middle, everything, measured):
    doubts = []
    lost = [os.path.basename(names[name]) for name in sorted(set(names) - used)]
    if lost:
        doubts.append(f"{len(lost)} of the {len(names)} photos could not be fitted in and were not used: {photos._some(lost)}.")
    if not everything:
        gap = cameras.gap(views, up, middle)
        if gap > surface.OPEN:
            doubts.append(f"The photos do not go all around the thing: {gap:.0f} of 360 degrees are missing, and there the model is open.")
    if measured is not None and measured < 0.75:
        doubts.append(f"Only {100 * measured:.0f} percent of the surface could be measured; the rest is guessed from the outlines in the photos. "
                      "More photos, closer together, and a less plain or shiny surface would help.")
    return doubts


HANDLERS = {"3d.generate.from-photos@1": ("photos", from_photos)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": sorted(HANDLERS)}


def invoke(params):
    handler = HANDLERS.get(params.get("capability"))
    if handler is None:
        raise Stop("provider.unsupported", f"{PROVIDER} does not implement {params.get('capability')}", "check machine.yaml bindings")
    name, work = handler
    out_dir = params["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    return {"outputs": work(params["inputs"][name]["path"], params.get("settings") or {}, out_dir)}


METHODS = {"describe": describe, "invoke": invoke}


def _error(code, message, fix):
    return {"error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    logging.basicConfig(level=logging.WARNING)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        method = METHODS.get(request.get("method"))
        try:
            if method is None:
                reply = _error("protocol.unknown-method", f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                reply = {"result": method(request.get("params") or {})}
        except Stop as stop:
            reply = _error(stop.code, str(stop), stop.fix)
        except Exception as error:
            logging.exception("the model could not be made")
            reply = _error("provider.failed", f"{type(error).__name__}: {error}", "try again with other photos or with less detail")
        REPLIES.write(json.dumps({"jsonrpc": "2.0", "id": request.get("id"), **reply}) + "\n")
        REPLIES.flush()


if __name__ == "__main__":
    main()
