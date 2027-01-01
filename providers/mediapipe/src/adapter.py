"""MediaPipe provider: speaks provider-protocol@1 to map faces and read body poses in photos.

MediaPipe's own finders expect one large face or person, so each one is found first and then looked at up close.
"""
import json
import math
import os
import sys

PROVIDER, VERSION = "mediapipe", "0.10.18"
LOOKS = (320, 960, 1920)        # long sides to find faces at: a close-up is only found small, a far face only found large
FACE_ROOM = 2.2                 # how much around a face to show, in face sizes
BODY_ROOM = (0.05, 0.15, 0.3)   # how much around a person to show, in person sizes; the best pose of the three wins
CLEAR = 0.5                     # visibility from which a point counts as seen
FITS = 0.2                      # overlap a pose needs with the person it was read from, or it is somebody else's
SAME_POSE = 0.1                 # average distance between two readings of one person, in person sizes


class ProviderError(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.message, self.fix = code, message, fix


def _model(name):
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), name)
    if not os.path.isfile(path):
        raise ProviderError("provider.missing-model", f"{name} is not downloaded yet", "run: bin/cw add mediapipe")
    return path


def _base(name):
    from mediapipe.tasks.python import BaseOptions
    with open(_model(name), "rb") as f:         # by content: MediaPipe cannot open some paths on Windows
        return BaseOptions(model_asset_buffer=f.read())


def read(path):
    """The picture as RGB, upright, with black where it is see-through."""
    import numpy as np
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        image.load()
        image = ImageOps.exif_transpose(image)
        if image.mode.startswith("I;16"):
            samples, clear = np.asarray(image), image.info.get("transparency")
            image = Image.fromarray((samples // 257).astype(np.uint8))
            if clear is not None:       # one exact 16-bit shade; its neighbours can look the same in 8 bits
                image.putalpha(Image.fromarray(np.where(samples == clear, 0, 255).astype(np.uint8)))
        if image.has_transparency_data:
            image = image.convert("RGBA")
            image = Image.alpha_composite(Image.new("RGBA", image.size, "black"), image)
        return np.array(image.convert("RGB"))


def cut(picture, left, top, right, bottom, side):
    """A square with only this part of the picture in its middle and black around it, and where the square starts."""
    import numpy as np
    height, width = picture.shape[:2]
    left, top, side = round(left), round(top), max(1, round(side))
    right, bottom = round(right), round(bottom)
    x, y = (left + right - side) // 2, (top + bottom - side) // 2
    square = np.zeros((side, side, 3), np.uint8)
    x0, y0, x1, y1 = max(0, left, x), max(0, top, y), min(width, right, x + side), min(height, bottom, y + side)
    if x1 > x0 and y1 > y0:
        square[y0 - y:y1 - y, x0 - x:x1 - x] = picture[y0:y1, x0:x1]
    return square, x, y


def _image(rgb):
    import mediapipe
    return mediapipe.Image(image_format=mediapipe.ImageFormat.SRGB, data=rgb)


def _box(left, top, right, bottom, size):
    """Whole pixels that stay inside the picture."""
    left, top = max(0, math.floor(left)), max(0, math.floor(top))
    return [left, top, max(0, min(size[0], math.ceil(right)) - left), max(0, min(size[1], math.ceil(bottom)) - top)]


def find_faces(picture, confidence):
    """[(x, y, width, height, score)], each face once."""
    import cv2
    import numpy as np
    height, width = picture.shape[:2]
    longest = max(height, width)
    model = np.fromfile(_model("yunet.onnx"), np.uint8)     # OpenCV cannot open some Windows paths either
    boxes, scores = [], []
    for side in dict.fromkeys([look for look in LOOKS if look < longest] + [min(longest, LOOKS[-1])]):
        small = (max(1, round(width * side / longest)), max(1, round(height * side / longest)))
        look = cv2.cvtColor(cv2.resize(picture, small, interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR)
        found = cv2.FaceDetectorYN.create("onnx", model, np.empty(0, np.uint8), small, confidence, 0.3, 5000).detect(look)[1]
        for face in () if found is None else found:
            x, y, w, h = (float(v) for v in face[:4])
            boxes.append((x * width / small[0], y * height / small[1], w * width / small[0], h * height / small[1]))
            scores.append(float(face[14]))
    return [(*boxes[i], scores[i]) for i in (cv2.dnn.NMSBoxes(boxes, scores, 0.0, 0.3) if boxes else ())]


def face_landmarks(path, settings, out_dir):
    from mediapipe.tasks.python import vision
    picture = read(path)
    height, width = picture.shape[:2]
    lines = vision.FaceLandmarksConnections
    parts = {name: sorted({i for line in part for i in (line.start, line.end)}) for name, part in {
        "outline": lines.FACE_LANDMARKS_FACE_OVAL, "lips": lines.FACE_LANDMARKS_LIPS,
        "left_eye": lines.FACE_LANDMARKS_LEFT_EYE, "right_eye": lines.FACE_LANDMARKS_RIGHT_EYE,
        "left_brow": lines.FACE_LANDMARKS_LEFT_EYEBROW, "right_brow": lines.FACE_LANDMARKS_RIGHT_EYEBROW,
        "left_iris": lines.FACE_LANDMARKS_LEFT_IRIS, "right_iris": lines.FACE_LANDMARKS_RIGHT_IRIS}.items()}
    faces = []
    options = vision.FaceLandmarkerOptions(base_options=_base("face_landmarker.task"), num_faces=1,
                                           output_face_blendshapes=True)
    with vision.FaceLandmarker.create_from_options(options) as mapper:
        for x, y, w, h, score in find_faces(picture, float(settings.get("confidence", 0.7))):
            side = max(w, h) * FACE_ROOM
            middle_x, middle_y = x + w / 2, y + h / 2
            square, left, top = cut(picture, middle_x - side / 2, middle_y - side / 2,
                                    middle_x + side / 2, middle_y + side / 2, side)
            found, size = mapper.detect(_image(square)), len(square)
            if not found.face_landmarks:
                continue
            points = [[round(left + p.x * size, 1), round(top + p.y * size, 1), round(p.z * size, 1)]
                      for p in found.face_landmarks[0]]
            nose = points[1]
            if not (x <= nose[0] <= x + w and y <= nose[1] <= y + h):       # a neighbour's face
                continue
            faces.append({"box": _box(x, y, x + w, y + h, (width, height)), "confidence": round(score, 3),
                          "expression": {shape.category_name: round(shape.score, 3)
                                         for shape in found.face_blendshapes[0] if shape.category_name != "_neutral"},
                          "landmarks": points})
    return _write(out_dir, "faces", faces, (width, height), {"parts": parts})


def _overlap(one, two):
    across = min(one[2], two[2]) - max(one[0], two[0])
    down = min(one[3], two[3]) - max(one[1], two[1])
    both = max(0, across) * max(0, down)
    return both / max(1e-9, sum((b[2] - b[0]) * (b[3] - b[1]) for b in (one, two)) - both)


def _seen(points, width, height):
    """The box around the points that can be seen, or None."""
    seen = [(x, y) for x, y, visible in points if visible > CLEAR and 0 <= x < width and 0 <= y < height]
    if not seen:
        return None
    xs, ys = zip(*seen)
    return min(xs), min(ys), max(xs), max(ys)


def read_pose(picture, person, reader):
    """(how well it fits, points) for the pose that belongs to this person, or None."""
    height, width = picture.shape[:2]
    x0, y0, x1, y1 = person
    best = (FITS, None)
    for room in BODY_ROOM:
        dx, dy = (x1 - x0) * room, (y1 - y0) * room
        square, left, top = cut(picture, x0 - dx, y0 - dy, x1 + dx, y1 + dy, max(x1 - x0 + 2 * dx, y1 - y0 + 2 * dy) * 1.2)
        for pose in reader.detect(_image(square)).pose_landmarks:
            points = [(left + p.x * len(square), top + p.y * len(square), p.visibility) for p in pose]
            around = _seen(points, width, height)
            if around and _overlap(around, person) > best[0]:
                best = (_overlap(around, person), points)
    return best if best[1] else None


def pose(path, settings, out_dir):
    from mediapipe.python.solutions.pose import PoseLandmark
    from mediapipe.tasks.python import vision
    picture = read(path)
    height, width = picture.shape[:2]
    names = [p.name.lower().replace("mouth_left", "left_mouth").replace("mouth_right", "right_mouth")
             for p in PoseLandmark]
    finder = vision.ObjectDetector.create_from_options(vision.ObjectDetectorOptions(
        base_options=_base("person_finder.tflite"), category_allowlist=["person"], max_results=100,
        score_threshold=float(settings.get("confidence", 0.4))))
    reader = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=_base("pose_landmarker.task"), num_poses=4))
    readings = []
    with finder, reader:
        for found in finder.detect(_image(picture)).detections:
            box = found.bounding_box
            person = (box.origin_x, box.origin_y, box.origin_x + box.width, box.origin_y + box.height)
            fit = read_pose(picture, person, reader)
            if fit:
                readings.append((*fit, person, found.categories[0].score))
    people, taken = [], []
    for _, points, person, score in sorted(readings, key=lambda reading: -reading[0]):
        size = max(person[2] - person[0], person[3] - person[1])
        if any(sum(math.dist(a[:2], b[:2]) for a, b in zip(points, other)) / len(points) < SAME_POSE * size
               for other in taken):
            continue
        taken.append(points)
        people.append({"box": _box(*person, (width, height)), "confidence": round(score, 3),
                       "points": {name: [round(x, 1), round(y, 1), round(visible, 3)]
                                  for name, (x, y, visible) in zip(names, points)}})
    bones = [[names[line.start], names[line.end]] for line in vision.PoseLandmarksConnections.POSE_LANDMARKS]
    return _write(out_dir, "people", people, (width, height), {"bones": bones})


def _write(out_dir, name, found, size, more):
    found.sort(key=lambda one: (one["box"][0] + one["box"][2] / 2, one["box"][1] + one["box"][3] / 2))
    report = {"width": size[0], "height": size[1], "count": len(found), **more,
              name: [{"id": n, **one} for n, one in enumerate(found, 1)]}
    out = os.path.join(out_dir, f"{name}.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(report, f)
    return {name: {"path": out, "format": "json", "props": {"count": len(found)}}}


HANDLERS = {"image.analyze.face-landmarks": face_landmarks, "image.analyze.pose": pose}


def invoke(params):
    capability = params["capability"].split("@")[0]
    if capability not in HANDLERS:
        raise ProviderError("provider.unsupported", f"{PROVIDER} does not implement {capability}",
                            "check the bindings in machine.yaml")
    try:
        return {"outputs": HANDLERS[capability](params["inputs"]["image"]["path"], params.get("settings") or {},
                                                params["output_dir"])}
    except (OSError, SyntaxError) as exc:
        raise ProviderError("input.unreadable", f"the picture cannot be read: {exc}",
                            "save it as JPEG or PNG first") from exc


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{name}@1" for name in HANDLERS]}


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
                              "check that the file is a valid picture")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
