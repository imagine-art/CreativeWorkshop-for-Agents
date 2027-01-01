"""Zoom the distant plane independently while keeping the near plane fixed."""
from contextlib import closing
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image


MAX_SECONDS = 10


def check_shot(depths, subject=None):
    """Reject ambiguous layers before rendering, using samples across the shot."""
    shares = []
    for depth in depths:
        low, high = np.percentile(depth, [5, 95])
        if not np.isfinite([low, high]).all() or high <= low:
            raise ValueError("no clear separation")
        d = (depth-low)/(high-low)
        if subject is not None:
            # The selected layer is validated per frame by select_subject.
            shares.append(0.)
            continue
        # A foreground spanning both sides is often ground or scenery.
        if min(np.mean(d[:, 0] >= .55), np.mean(d[:, -1] >= .55)) > .10:
            raise ValueError("foreground extends along both sides of the frame")
        shares.append(np.mean((d > .45) & (d < .70)))
    if not shares or np.median(shares) > .15:
        raise ValueError("too much intermediate depth for two layers")


def projection(frame, depth, amount, center=None, subject=None, *, previous=None):
    h, w = frame.shape[:2]
    if not 0 <= amount <= .35:
        raise ValueError("use a background enlargement up to 35%")
    if not np.isfinite(depth).all():
        raise ValueError("missing depth")
    low, high = np.percentile(depth, [5, 95])
    if high-low < max(abs(high)*.1, 1e-5):
        raise ValueError("no clear separation")
    d = cv.resize(np.clip((depth-low)/(high-low), 0, 1).astype(np.float32), (w, h))
    if not amount and subject is None and previous is None:
        return frame.copy(), d

    # A single similarity transform keeps architecture straight. Fill only
    # newly visible background, excluding subject colours from the donors.
    near = (d >= .55).astype(np.uint8) if subject is None else select_subject(frame, d, subject)
    if previous is not None:
        if previous:
            last = previous[0]
            if last.shape != near.shape or (last & near).sum() < .5*(last | near).sum():
                raise ValueError("lost the subject between frames")
        previous[:] = [near]
    if not amount:
        return frame.copy(), d
    return composite(frame, near, amount, center), d


def composite(frame, near, amount, center):
    h, w = frame.shape[:2]
    matrix = cv.getRotationMatrix2D(center or (w/2, h/2), 0, 1+amount)
    back = cv.warpAffine(frame, matrix, (w, h), borderMode=cv.BORDER_REPLICATE)
    guard = cv.dilate(near, np.ones((5, 5), np.uint8))
    covered = cv.warpAffine(guard*255, matrix, (w, h)) > 0
    missing = covered & (near == 0)
    if missing.mean() > .25:
        raise ValueError("too much hidden background")
    if missing.any():
        # Exclude the whole projected silhouette so colour from its
        # interior cannot leak into a newly visible border.
        repair = covered | (near > 0)
        if repair.all():
            raise ValueError("no visible background")
        back = cv.inpaint(back, repair.astype(np.uint8), 3, cv.INPAINT_NS)
    back[near > 0] = frame[near > 0]
    return back




def select_subject(frame, d, box):
    """Select a near object inside a normalized left, top, right, bottom box."""
    left, top, right, bottom = box
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("invalid subject box")
    h, w = d.shape
    x, y = round(left*w), round(top*h)
    roi = np.s_[y:round(bottom*h), x:round(right*w)]
    patch = d[roi]
    if min(patch.shape) < 8:
        raise ValueError("subject box too small")
    # Use the middle of the box for the seed, away from ground and side walls.
    rows, cols = patch.shape
    middle = patch[rows//4:3*rows//4, cols//4:3*cols//4]
    peak = np.percentile(middle, 95)
    if peak < .65 or peak - np.percentile(patch, 20) < .24:
        raise ValueError("no distinct near subject inside box")
    labels = np.zeros_like(d, dtype=np.uint8)
    labels[roi] = np.where(patch > peak-.15, cv.GC_PR_FGD, cv.GC_PR_BGD)
    core = labels[roi][rows//4:3*rows//4, cols//4:3*cols//4]
    core[middle >= peak-.04] = cv.GC_FGD
    if not np.any(labels == cv.GC_BGD):
        raise ValueError("leave background outside the subject box")
    cv.grabCut(frame, labels, None, None, None, 2, cv.GC_INIT_WITH_MASK)
    _, parts = cv.connectedComponents(labels & 1)
    votes = np.bincount(parts[labels == cv.GC_FGD])
    mask = (parts == votes.argmax()).astype(np.uint8)
    if mask.sum() < .01*w*h or mask[roi].mean() > .92:
        raise ValueError("subject not isolated")
    return mask



def render_shot(pairs, count, amount=.12, subject=None):
    """Stream an uncut shot of (frame, depth) pairs with a smooth zoom."""
    if count < 2:
        raise ValueError("need at least two frames")
    if not 0 <= amount <= .35:
        raise ValueError("use a background enlargement up to 35%")
    previous = []
    seen = 0
    for index, (frame, depth) in enumerate(pairs):
        if index >= count:
            raise ValueError("more frames than expected")
        if subject is None:
            check_shot([depth])
        h, w = frame.shape[:2]
        center = None
        if subject is not None:
            l, t, r, b = subject
            center = ((l+r)*w/2, (t+b)*h/2)
        progress = index/(count-1)
        strength = amount*progress**2*(3-2*progress)
        out, _ = projection(frame, depth, strength, center, subject, previous=previous)
        seen += 1
        yield out
    if seen != count:
        raise ValueError("shot ended early")


def run(path, settings, out_dir, estimate):
    from focus_video import Clip, write

    amount = settings.get("amount", .12)
    text = settings.get("subject", "").strip()
    subject = tuple(float(part) for part in text.split(",")) if text else None
    if subject is not None and (len(subject) != 4 or not (
            0 <= subject[0] < subject[2] <= 1 and 0 <= subject[1] < subject[3] <= 1)):
        raise ValueError("use a normalized left,top,right,bottom subject box")
    if not 0 <= amount <= .35:
        raise ValueError("use a background enlargement up to 35%")

    clip = Clip(path)
    if max(clip.size) > 1920:
        raise ValueError("scale the longest side to 1920 pixels or less")
    with closing(iter(clip)) as frames:
        count = 0
        for count, _ in enumerate(frames, 1):
            if count > round(MAX_SECONDS * clip.fps):
                raise ValueError("trim the shot to 10 seconds or less")
    if count < 2:
        raise ValueError("need at least two frames")

    def pairs():
        with closing(iter(clip)) as frames:
            previous = None
            for frame in frames:
                thumbnail = cv.resize(frame, (64, 36), interpolation=cv.INTER_AREA).astype(np.int16)
                if previous is not None and np.mean(np.abs(thumbnail - previous)) > 45:
                    raise ValueError("a cut or sudden change was detected; use one continuous shot")
                previous = thumbnail
                image = Image.fromarray(frame)
                image.thumbnail((512, 512), Image.Resampling.BILINEAR)
                yield frame, np.asarray(estimate(image), dtype=np.float32)

    output = Path(out_dir) / "video.mp4"
    with closing(pairs()) as source:
        write(render_shot(source, count, amount, subject), clip.size, clip.rate, str(output),
              path if clip.has_audio else None)
    return {"video": {"path": str(output), "format": "mp4", "props": {
        "width": clip.size[0], "height": clip.size[1], "fps": clip.fps,
        "duration": count / clip.fps, "has_audio": clip.has_audio,
    }}}
