"""Finds people in a picture and follows 33 points of each body and 21 of each hand, with the networks of MediaPipe."""
import math
import zipfile

import cv2
import numpy as np

BODY, HAND, FINDER = 256, 224, 224        # pixels on the side of what each network looks at
WRISTS, INDEXES, LITTLES = (15, 16), (19, 20), (17, 18)
MIDDLE, REACH = 33, 34                    # two more points of the body network: between the hips, and how far the body reaches from there


def _sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def _anchors():
    """Where the finder looks, in parts of the picture."""
    places = []
    for cells, count in ((28, 2), (14, 2), (7, 6)):
        y, x = np.mgrid[0:cells, 0:cells]
        places.append(np.repeat(np.stack([x.ravel() + 0.5, y.ravel() + 0.5], 1) / cells, count, 0))
    return np.concatenate(places)


class Area:
    """A turned square of the picture. `up` points from its middle to its top."""

    def __init__(self, x, y, side, angle):
        self.x, self.y, self.side, self.angle = float(x), float(y), float(side), float(angle)

    @classmethod
    def towards(cls, middle, top, scale, shift=0.0):
        """The square around a middle with another point straight above it."""
        across, down = top[0] - middle[0], top[1] - middle[1]
        reach = math.hypot(across, down)
        angle = math.atan2(across, -down)
        side = 2 * reach * scale
        return cls(middle[0] + math.sin(angle) * shift * side, middle[1] - math.cos(angle) * shift * side, side, angle)

    def turn(self):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return np.array([[c, -s], [s, c]])

    def cut(self, picture, size):
        scale, turn = self.side / size, self.turn()
        corner = np.array([self.x, self.y]) - turn @ np.full(2, size / 2) * scale
        matrix = np.hstack([turn * scale, corner[:, None]])
        return cv2.warpAffine(picture, matrix, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def out(self, points, size):
        """From pixels of the cut-out to pixels of the picture; a depth is scaled alike."""
        placed = points.astype(float) * (self.side / size)
        placed[:, :2] = (points[:, :2] - size / 2) @ self.turn().T * (self.side / size) + (self.x, self.y)
        return placed

    def turned(self, world):
        """Metres along the axes of the camera instead of those of the cut-out."""
        world = world.astype(float)
        world[:, :2] = world[:, :2] @ self.turn().T
        return world


def _refined(points, heat):
    """Move each point to the middle of the warm spot around it, as MediaPipe does."""
    size, reach = heat.shape[1], 3
    points = points.copy()
    for number, warm in enumerate(heat):
        column, row = (int(v * size / BODY) for v in points[number, :2])
        if not (0 <= column < size and 0 <= row < size):
            continue
        top, left = max(0, row - reach), max(0, column - reach)
        part = _sigmoid(warm[top:row + reach + 1, left:column + reach + 1])
        if part.max() >= 0.5:
            y, x = np.mgrid[top:top + part.shape[0], left:left + part.shape[1]]
            points[number, :2] = np.array([(x * part).sum(), (y * part).sum()]) / part.sum() * BODY / size
    return points


class Networks:
    def __init__(self, folder):
        self.finder = cv2.dnn.readNet(f"{folder}/person_finder.onnx")
        self.body_net = self._inside(f"{folder}/pose_landmarker.task", "pose_landmarks_detector.tflite")
        self.hand_net = self._inside(f"{folder}/hand_landmarker.task", "hand_landmarks_detector.tflite")
        self.anchors = _anchors()

    @staticmethod
    def _inside(path, name):
        with zipfile.ZipFile(path) as file:
            return cv2.dnn.readNetFromTFLite(np.frombuffer(file.read(name), np.uint8))

    @staticmethod
    def _run(net, picture, names, low=0.0):
        data = picture.transpose(2, 0, 1)[None].astype(np.float32) / 255
        net.setInput(data * (1 - low) + low)
        return net.forward(names)

    def people(self, picture, least=0.5):
        """[(sure, Area)] of the people in a square or wide part of the picture, the surest first."""
        height, width = picture.shape[:2]
        side = max(height, width)
        scale = FINDER / side
        small = cv2.resize(picture, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
        top, left = (FINDER - small.shape[0]) // 2, (FINDER - small.shape[1]) // 2
        square = np.zeros((FINDER, FINDER, 3), np.uint8)
        square[top:top + small.shape[0], left:left + small.shape[1]] = small
        places, scores = self._run(self.finder, square, self.finder.getUnconnectedOutLayersNames(), low=-1.0)
        if places.shape[-1] == 1:
            places, scores = scores, places
        scores = _sigmoid(scores[0, :, 0])
        found = []
        for number in np.argsort(-scores):
            if scores[number] < least:
                break
            points = places[0, number, 4:].reshape(-1, 2) / FINDER + self.anchors[number]
            points = (points * FINDER - (left, top)) / scale
            area = Area.towards(points[0], points[1], 1.25)
            if area.side > 8 and all(math.hypot(area.x - a.x, area.y - a.y) > 0.25 * min(area.side, a.side) for _, a in found):
                found.append((float(scores[number]), area))
        return found

    def body(self, picture, area):
        """How sure it is that someone is there, 39 points in pixels, how well each is seen, and the same points in metres."""
        names = ["Identity", "Identity_1", "Identity_3", "Identity_4"]
        points, sure, heat, world = self._run(self.body_net, area.cut(picture, BODY), names)
        points = points.reshape(39, 5)
        seen = _sigmoid(points[:, 3]) * _sigmoid(points[:, 4])
        placed = area.out(_refined(points[:, :3], heat[0]), BODY)
        return float(sure.ravel()[0]), placed, seen, area.turned(world.reshape(39, 3))

    def hand(self, picture, area):
        """How sure it is that this is a hand, and its 21 points in pixels, with their depth in the same measure.

        The network has another output in metres, but OpenCV 4.11 reads that one wrongly: it gives the same bent hand for every picture."""
        points, sure = self._run(self.hand_net, area.cut(picture, HAND), ["Identity", "Identity_1"])
        return float(sure.ravel()[0]), area.out(points.reshape(21, 3), HAND)


def next_area(points):
    return Area.towards(points[MIDDLE, :2], points[REACH, :2], 1.25)


def hand_area(points, side):
    """Where the hand should be, going by the wrist and the knuckles that the body network gives."""
    wrist = points[WRISTS[side], :2]
    middle = (2 * points[INDEXES[side], :2] + points[LITTLES[side], :2]) / 3
    return Area.towards(middle, middle + (middle - wrist), 2.7, 0.1)


def closer_hand_area(points):
    """The same, going by the 21 points of the hand itself."""
    knuckles = points[[5, 9, 13], :2].mean(0)
    area = Area.towards(points[0, :2], knuckles, 1.0)
    turn = area.turn()
    flat = points[:, :2] @ turn
    low, high = flat[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]].min(0), flat[[0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18]].max(0)
    side = (high - low).max() * 2.0
    middle = turn @ ((low + high) / 2 - (0, 0.1 * side))
    return Area(middle[0], middle[1], side, area.angle)
