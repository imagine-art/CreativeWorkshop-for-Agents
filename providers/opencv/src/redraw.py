"""Draw the picture that belongs between two others, by moving both along the motion that joins them."""
import cv2
import numpy as np

SLIP = 1.5         # pixels by which going there and back may miss before a point counts as hidden
FAINT = 1e-3       # weight of a hidden point: used only where nothing better lands
TILE = 12          # pixels on the side of the squares in which pictures are compared


def grid(shape):
    y, x = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    return x, y


def sample(values, x, y, how=cv2.INTER_LINEAR):
    return cv2.remap(values, x, y, how, borderMode=cv2.BORDER_REPLICATE)


def motion(first, second):
    """Where each point of the first picture is in the second. Both are 8-bit grey."""
    return cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(first, second, None)


def moved(first, back, moment):
    """Roughly the first picture as it should look at a later moment, from the motion of the second back to it."""
    x, y = grid(first.shape)
    return sample(first, x + moment * back[..., 0], y + moment * back[..., 1])


def outside(picture, other):
    """How far each pixel is from anything the other picture has within one pixel of that place."""
    near = np.ones((3, 3), np.uint8)
    apart = cv2.max(cv2.subtract(cv2.erode(other, near), picture), cv2.subtract(picture, cv2.dilate(other, near)))
    return apart if apart.ndim == 2 else apart.max(2)


def tiles(difference):
    height, width = difference.shape
    return cv2.resize(difference.astype(np.float32), (max(1, width // TILE), max(1, height // TILE)),
                      interpolation=cv2.INTER_AREA)


class Between:
    """The motion between two pictures, ready to draw any moment from 0 (the first) to 1 (the second)."""

    def __init__(self, first, second):
        self.shape = first.shape
        self.there, self.back = motion(first, second), motion(second, first)
        self.x, self.y = grid(self.shape)
        self.seen = self._seen(self.there, self.back), self._seen(self.back, self.there)

    def _seen(self, go, come):
        """1 where a point is found again on the way back, near 0 where the other picture hides it."""
        x, y = self.x + go[..., 0], self.y + go[..., 1]
        miss = np.linalg.norm(go + sample(come, x, y), axis=2)
        height, width = self.shape
        within = (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)
        return np.where(within, np.exp(-(miss / SLIP) ** 2), 0).astype(np.float32) + FAINT

    def _at(self, moment):
        """The movement of whatever is at each place at that moment, carried there from both pictures."""
        height, width = self.shape
        total = np.zeros((3, height * width))
        for flow, sign, share, seen in ((self.there, 1, moment, self.seen[0]), (self.back, -1, 1 - moment, self.seen[1])):
            x, y = self.x + share * flow[..., 0], self.y + share * flow[..., 1]
            left, top = np.floor(x), np.floor(y)
            for right in (0, 1):
                for down in (0, 1):
                    column, row = left + right, top + down
                    weight = seen * (1 - np.abs(x - column)) * (1 - np.abs(y - row)) * (1 - share + FAINT)
                    ok = (column >= 0) & (column < width) & (row >= 0) & (row < height)
                    place = row[ok].astype(np.int64) * width + column[ok].astype(np.int64)
                    weight = weight[ok]
                    for k, value in enumerate((sign * flow[..., 0][ok], sign * flow[..., 1][ok], None)):
                        total[k] += np.bincount(place, weight if value is None else weight * value, height * width)
        total = total.reshape(3, height, width).transpose(1, 2, 0)
        wide = total
        for reach in (2, 8, 32):                    # nothing landed here: ask further and further away
            wide = wide + 1e-6 * cv2.GaussianBlur(wide, (0, 0), reach)
        return (wide[..., :2] / np.maximum(wide[..., 2:], 1e-30)).astype(np.float32)

    def plan(self, moment):
        flow = self._at(moment)
        height, width = self.shape
        weights = []
        for seen, share, trust in ((self.seen[0], -moment, 1 - moment), (self.seen[1], 1 - moment, moment)):
            x, y = self.x + share * flow[..., 0], self.y + share * flow[..., 1]
            within = (x > -1) & (x < width) & (y > -1) & (y < height)
            weights.append(np.where(within, trust * sample(seen, x, y), 1e-6 * trust).astype(np.float32))
        return flow, (-moment, 1 - moment), weights[1] / (weights[0] + weights[1])

    def draw(self, plan, first, second):
        """One plane or picture of any size and depth, from the same plane of both pictures."""
        flow, shares, second_share = plan
        size = first.shape[1], first.shape[0]
        scale = np.float32([size[0] / self.shape[1], size[1] / self.shape[0]])
        if size != (self.shape[1], self.shape[0]):
            flow = cv2.resize(flow, size, interpolation=cv2.INTER_LINEAR)
            second_share = cv2.resize(second_share, size, interpolation=cv2.INTER_LINEAR)
        x, y = grid(first.shape)
        moved = [sample(p.astype(np.float32), x + share * scale[0] * flow[..., 0], y + share * scale[1] * flow[..., 1],
                        cv2.INTER_CUBIC) for p, share in zip((first, second), shares)]
        if first.ndim == 3:
            second_share = second_share[..., None]
        mixed = moved[0] * (1 - second_share) + moved[1] * second_share
        return np.clip(np.rint(mixed), 0, np.iinfo(first.dtype).max).astype(first.dtype)
