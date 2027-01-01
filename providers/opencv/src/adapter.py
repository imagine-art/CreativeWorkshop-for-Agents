"""opencv provider: speaks provider-protocol@1 (JSON-RPC 2.0, one JSON object per line on stdio).

YuNet finds the faces in a few pictures a second; this file joins them into one track per face.
"""
import json
import math
import os
import sys

PROVIDER, VERSION = "opencv", "4.11.0.86"
LONG_SIDE = 960        # pictures are looked at this size: small enough to be quick, big enough for far faces
GAP = 1.0              # seconds a face may vanish (a turned head, a hand) and still be the same face
REACH = 2.5            # face widths a face may move between two looks
SHORTEST = 3           # sightings; anything seen less often is a mistake or a blink


class ProviderError(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.message, self.fix = code, message, fix


def _detector(size, confidence):
    import cv2
    import numpy as np
    model = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "yunet.onnx")
    if not os.path.isfile(model):
        raise ProviderError("provider.missing-model", "the face model is not downloaded yet", "run: bin/cw add opencv")
    # OpenCV cannot open a Windows path with letters outside English, so give it the model instead of its path.
    return cv2.FaceDetectorYN.create("onnx", np.fromfile(model, np.uint8), np.empty(0, np.uint8),
                                     size, confidence, 0.3, 200)


def look(path, rate, confidence):
    """[(time, [(x, y, w, h)])] with boxes as fractions of the picture, plus the picture's size and length."""
    import cv2
    video = cv2.VideoCapture(path)
    video.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)            # a phone held upright records sideways, with a note
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    seen, detector, size, first, count, last = [], None, (0, 0), None, 0, 0.0
    while video.grab():
        at = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
        first = at if first is None else first
        now = at - first if count == 0 or at > first else count / fps      # some files carry no clock
        count, last = count + 1, now
        if now + 1e-6 < len(seen) / rate:
            continue
        ok, picture = video.retrieve()
        if not ok:
            continue
        height, width = picture.shape[:2]
        scale = min(1.0, LONG_SIDE / max(width, height))
        small = (max(1, round(width * scale)), max(1, round(height * scale)))
        if detector is None or size != (width, height):
            detector, size = _detector(small, confidence), (width, height)
        found = detector.detect(cv2.resize(picture, small, interpolation=cv2.INTER_AREA))[1]
        boxes = [] if found is None else [
            (float(f[0]) / small[0], float(f[1]) / small[1], float(f[2]) / small[0], float(f[3]) / small[1])
            for f in found]
        seen.append((now, sorted(boxes)))
        while len(seen) / rate <= now:                                     # slower than the rate: keep in step
            seen.append((now, None))
    video.release()
    if not count or not size[0]:
        raise ProviderError("input.unreadable", "no picture could be read from this file",
                            "check that it is a video: bin/cw inspect <file>")
    return [s for s in seen if s[1] is not None], size, last + 1 / fps


def join(seen, size, minimum=SHORTEST):
    """Tracks: each new box goes to the nearest recent face of about the same size, where it was or was heading."""
    def middle(box):
        return (box[1] + box[3] / 2) * size[0], (box[2] + box[4] / 2) * size[1]

    tracks = []
    for now, boxes in seen:
        pairs = []
        for t, track in enumerate(tracks):
            then, w = track[-1][0], track[-1][3]
            if now - then > GAP:
                continue
            (x, y), (px, py) = middle(track[-1]), middle(track[-2] if len(track) > 1 else track[-1])
            k = (now - then) / (then - track[-2][0]) if len(track) > 1 else 0
            for b, box in enumerate(boxes):
                bx, by = middle((now, *box))
                away = min(math.hypot(bx - x, by - y), math.hypot(bx - x - (x - px) * k, by - y - (y - py) * k))
                if 0.55 < box[2] / w < 1.8 and away < REACH * max(w, box[2]) * size[0]:
                    pairs.append((away, t, b))
        used_tracks, used_boxes = set(), set()
        for _, t, b in sorted(pairs):
            if t not in used_tracks and b not in used_boxes:
                tracks[t].append((now, *boxes[b]))
                used_tracks.add(t)
                used_boxes.add(b)
        tracks += [[(now, *box)] for b, box in enumerate(boxes) if b not in used_boxes]
    return [t for t in tracks if len(t) >= minimum]


def track_faces(path, settings, out_dir):
    rate = float(settings.get("rate", 8))
    seen, size, duration = look(path, rate, float(settings.get("confidence", 0.7)))
    tracks = join(seen, size, minimum=1)
    # A glimpse is too brief to guide a camera, but it still needs to be hidden in a privacy edit.
    def describe(track):
        return {"from": round(track[0][0], 3), "to": round(track[-1][0], 3),
                "boxes": [[round(v, 4) for v in box] for box in track]}

    steady = (track for track in tracks if len(track) >= SHORTEST)
    faces = [{"id": n, **describe(track)} for n, track in enumerate(steady, 1)]
    brief = [describe(track) for track in tracks if len(track) < SHORTEST]
    out = os.path.join(out_dir, "faces.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"width": size[0], "height": size[1], "duration": round(duration, 3), "count": len(faces),
                   "box": ["time", "x", "y", "width", "height"], "faces": faces, "brief": brief}, f)
    return {"faces": {"path": out, "format": "json", "props": {"count": len(faces)}}}


def global_motion_report(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import global_motion
    try:
        data = global_motion.analyze(path, float(settings.get("rate", 8)))
    except ValueError as exc:
        raise ProviderError("input.unreadable", str(exc), "Choose a readable video clip") from exc
    out = os.path.join(out_dir, "motion.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(data, f, allow_nan=False)
    return {"motion": {"path": out, "format": "json", "props": {"measured": data["measured"]}}}


def impact_cue_report(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import impact_cues
    kinds = [k.strip() for k in str(settings.get("kinds", ",".join(impact_cues.KINDS))).split(",") if k.strip()]
    unknown = [k for k in kinds if k not in impact_cues.KINDS]
    if not kinds or unknown:
        raise ProviderError("setting.invalid", f"kinds must be chosen from {', '.join(impact_cues.KINDS)}",
                            "for example: impact,sudden-stop")
    region = None
    text = str(settings.get("region", "") or "").strip()
    if text:
        try:
            region = [float(v) for v in text.split(",")]
        except ValueError:
            region = []
        if (len(region) != 4 or min(region) < 0 or region[2] <= 0 or region[3] <= 0
                or region[0] + region[2] > 1.0001 or region[1] + region[3] > 1.0001):
            raise ProviderError("setting.invalid", "region must be 'x,y,w,h' as fractions of the picture between 0 and 1",
                                "for example: 0.1,0.2,0.5,0.5")
    try:
        report, _ = impact_cues.analyze(path, float(settings.get("sensitivity", 0.5)),
                                       float(settings.get("minimum_gap", 0.2)), kinds, region)
    except impact_cues.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "Choose a readable video clip") from exc
    except Exception as exc:
        if type(exc).__name__ == "error":
            raise ProviderError("input.unreadable", "the video could not be decoded", "Choose a readable video clip") from exc
        raise
    out = os.path.join(out_dir, "impact-cues.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, allow_nan=False)
    lab = os.path.join(out_dir, "impact-cues-labels.txt")
    with open(lab, "w", encoding="utf-8") as f:
        f.write(impact_cues.labels(report["cues"]))
    return {"cues": {"path": out, "format": "json", "props": {"count": len(report["cues"])}},
            "labels": {"path": lab, "format": "txt"}}


def preview(path, settings, out_dir):
    # The isolated protocol process does not include the adapter's directory on sys.path.
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import blocking
    import cv2
    try:
        plan = blocking.shot(path)
    except OSError as exc:
        raise ProviderError("input.unreadable", str(exc), "Check the path to the JSON shot plan.") from exc
    except (ValueError, RecursionError) as exc:
        raise ProviderError("input.invalid", str(exc),
                            'Start with {"duration": 2} and supply two XYZ points per path.') from exc
    try:
        return {"video": blocking.render(plan, settings, out_dir)}
    except (OSError, RuntimeError, cv2.error) as exc:
        raise ProviderError("provider.failed", str(exc),
                            "Check available disk space, output permissions and MP4 encoder support.") from exc


def replace_surface(path, settings, out_dir, artwork):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import surface
    try:
        return {"video": surface.replace(path, artwork, settings, out_dir)}
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except surface.Lost as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "trim the video to the part where the whole surface is visible, mark the corners in another "
                            "frame with 'at', or change 'surroundings'") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc),
                            "take a still with video.frames.thumbnail and read the four corners from it") from exc


def remove_object(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import removal
    import surface
    try:
        return {"video": removal.remove(path, settings, out_dir)}
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except (surface.Lost, removal.Unsuitable) as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "trim the video to a part where it keeps moving and stays clear of other moving things, or "
                            "mark it in another frame with 'at'") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc),
                            "take a still with video.frames.thumbnail and read two corners of the box from it") from exc


def repair_frames(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import repair
    import surface
    try:
        return repair.repair(path, settings, out_dir)
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except repair.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "list fewer frames, raise 'max_gap', or clean the video up with video.restore.clean-up first") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc), "check 'find' and 'times', or trim the video") from exc


def stitch_panorama(path, settings, out_dir, following):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import panorama
    import photos
    try:
        return {"image": panorama.stitch([path, following, *photos.split_paths(settings.get("extra_images"))],
                                         settings, out_dir)}
    except photos.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "check the path and the file") from exc
    except panorama.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "use photos taken from one spot that share about a third of their view, or try the other "
                            "'kind'") from exc


def long_screenshot(path, settings, out_dir, following):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import long_screenshot as pages
    import photos
    try:
        return {"image": pages.join([path, following, *photos.split_paths(settings.get("extra_images"))],
                                    settings, out_dir)}
    except photos.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "check the path and the file") from exc
    except pages.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "take the screenshots on one device, scroll less than a full screen each time and give "
                            "them in the order they were taken") from exc


def merge_exposures(path, settings, out_dir, following):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import exposures
    import photos
    try:
        return {"image": exposures.merge([path, following, *photos.split_paths(settings.get("extra_images"))],
                                         settings, out_dir)}
    except photos.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "check the path and the file") from exc
    except exposures.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "use the darker and brighter photos of one bracketed shot, straight from the camera") from exc


def add_motion_blur(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import motion_blur
    import surface
    try:
        return {"video": motion_blur.add(path, settings, out_dir)}
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc


def lens_look(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import lens_look as look
    import surface
    try:
        return {"video": look.apply(path, settings, out_dir)}
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except look.BadColor as exc:
        raise ProviderError("input.invalid", str(exc), "give six hex digits, such as #4D8DFF") from exc


def lift_signature(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import photos
    import signature
    try:
        return {"image": signature.lift(path, settings, out_dir)}
    except photos.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "check the path and the file") from exc
    except signature.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "photograph the paper from above in even light, filling most of the picture") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc), "check the settings and the size of the photo") from exc


def join_continuation(path, settings, out_dir, following):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import continuation
    from continuation_media import Refused

    try:
        outputs = continuation.join(path, following, settings, out_dir)
        return {"video": {"path": outputs["video"], "format": "mp4"},
                "report": {"path": outputs["report"], "format": "json"}}
    except Refused as exc:
        raise ProviderError("input.unsuitable", str(exc), exc.fix) from exc


def correct_color_drift(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import color_drift
    import surface
    try:
        return color_drift.correct(path, settings, out_dir)
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except color_drift.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "use one shot without cuts or sudden light changes, and an anchor inside the clip") from exc


def lock_background(path, settings, out_dir, mask):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import background_lock
    import surface

    try:
        return background_lock.lock(path, mask, settings, out_dir)
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source and mask videos") from exc
    except background_lock.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "use one locked-off shot with a matching white-on-black protection mask") from exc


def reduce_texture_shimmer(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import surface
    import texture_shimmer

    try:
        return texture_shimmer.restore(path, settings, out_dir)
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except texture_shimmer.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc), "trim the video or use a smaller copy") from exc


def twin_takes(path, settings, out_dir, second):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import surface
    import twin_takes as takes

    try:
        return takes.combine(path, second, settings, out_dir)
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check both takes or export them again") from exc
    except takes.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc), exc.fix) from exc


def long_exposure_photo(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import long_exposure
    import surface
    try:
        return {"image": long_exposure.expose(path, settings, out_dir)}
    except surface.DecodeError as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except long_exposure.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "choose a part where the camera stays on one view with 'start' and 'end', or turn 'steady' "
                            "off for a video from a tripod") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc), "give times in seconds within the length of the video") from exc


def brighten_faces(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import photos
    import portrait
    try:
        return {"image": portrait.brighten(path, settings, out_dir, _detector)}
    except photos.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "check the path and the file") from exc
    except portrait.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "save the photo as an 8-bit or 16-bit PNG, JPEG or TIFF first") from exc
    except ValueError as exc:
        raise ProviderError("input.invalid", str(exc),
                            "check the settings with: bin/cw describe image.adjust.brighten-faces") from exc


def action_photo(path, settings, out_dir):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import action_photo as action
    try:
        return {"image": action.make(path, settings, out_dir)}
    except action.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "check the source video or export it again") from exc
    except action.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "film one moving subject with the camera on a tripod, or choose the action with 'start' "
                            "and 'end' and adjust 'threshold'") from exc


def stack_focus(path, settings, out_dir, following):
    if os.path.dirname(__file__) not in sys.path:
        sys.path.insert(0, os.path.dirname(__file__))
    import focus
    import photos
    try:
        return {"image": focus.stack([path, following, *photos.split_paths(settings.get("extra_images"))], settings, out_dir)}
    except photos.Unreadable as exc:
        raise ProviderError("input.unreadable", str(exc), "check the path and the file") from exc
    except focus.Unsuitable as exc:
        raise ProviderError("input.unsuitable", str(exc),
                            "use photos of one view from one place that differ only in their focus") from exc


HANDLERS = {"image.background.signature": ("image", lift_signature),
            "image.composite.focus-stack": ("image", stack_focus),
            "image.adjust.brighten-faces": ("image", brighten_faces),
            "image.composite.long-screenshot": ("image", long_screenshot),
            "image.composite.merge-exposures": ("image", merge_exposures),
            "image.composite.panorama": ("image", stitch_panorama),
            "video.analyze.global-motion": ("video", global_motion_report),
            "video.analyze.impact-cues": ("video", impact_cue_report),
            "video.frames.action-photo": ("video", action_photo),
            "video.analyze.track-faces": ("video", track_faces),
            "video.composite.replace-surface": ("video", replace_surface),
            "video.effects.motion-blur": ("video", add_motion_blur),
            "video.composite.twin-takes": ("video", twin_takes),
            "video.frames.long-exposure": ("video", long_exposure_photo),
            "video.effects.lens-look": ("video", lens_look),
            "video.generate.blocking": ("plan", preview),
            "video.restore.lock-background": ("video", lock_background),
            "video.restore.remove-object": ("video", remove_object),
            "video.restore.color-drift": ("video", correct_color_drift),
            "video.restore.texture-shimmer": ("video", reduce_texture_shimmer),
            "video.restore.repair-frames": ("video", repair_frames),
            "video.timeline.join-continuation": ("video", join_continuation)}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise ProviderError("provider.unsupported", f"opencv does not implement {capability}",
                            "check the bindings in machine.yaml")
    port, handler = HANDLERS[capability]
    others = {name: item["path"] for name, item in params["inputs"].items() if name != port}
    return {"outputs": handler(params["inputs"][port]["path"], params.get("settings") or {}, params["output_dir"], **others)}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    out, sys.stdout = sys.stdout, sys.stderr      # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method",
                                  f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except ProviderError as exc:
            response = _error(request_id, exc.code, exc.message, exc.fix)
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}",
                              "check that the file is a valid video")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
