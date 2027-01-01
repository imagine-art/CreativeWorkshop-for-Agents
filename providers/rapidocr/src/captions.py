"""Read the captions that are part of a video's picture, with the times they come and go.

Finding where text is costs little and reading it costs much. So each line is found once, followed from frame
to frame by the shape of its letters, and read when it is gone.
"""
import re
from collections import Counter
from difflib import SequenceMatcher

import cv2
import numpy as np

AREAS = {"bottom": (0.55, 1.0), "middle": (0.25, 0.75), "top": (0.0, 0.45), "anywhere": (0.0, 1.0)}
SIZE = 960              # the longer side of the picture is made this long: larger is slower, and the engine then joins words
LOOK, LOOK_AGAIN = 0.25, 1.0        # seconds between searches: with nothing on screen, and with a caption there
SAME = 0.6              # how alike the letters must be to count as the same line
TOO_LONG = 15.0         # seconds: no caption stays longer, but a logo does


class Line:
    """One line of text at one place, from the first frame that shows it to the first that does not."""

    def __init__(self, box, strip, time):
        self.box, self.start, self.end, self.misses = box, time, None, 0
        self.off_centre = abs((box[0] + box[2]) / strip.shape[1] - 1) / 2
        self.text, self.score, self.last_piece, self.parts, self.views = "", 0.0, 0.0, [], []
        self.look(strip)

    def cut(self, strip, wider=0):
        x0, y0, x1, y1 = self.box
        return strip[y0:y1, max(0, x0 - wider):x1 + wider]

    def look(self, strip):
        """Learn the shape of the letters, again when a caption has faded in, and keep a view to read later."""
        letters = _letters(_grey(self.cut(strip)))
        strong = np.abs(letters)
        self.mask = strong > 0.4 * np.percentile(strong, 97)
        self.shape = letters[self.mask] - letters[self.mask].mean()
        if len(self.views) < 12:
            self.views.append([self.cut(strip, wider).copy() for wider in ((self.box[3] - self.box[1]) // 2, 0)])

    def on(self, strip):
        """Whether the same letters are at the same place. Only the letters count, not the picture around them."""
        now = _letters(_grey(self.cut(strip)))[self.mask]
        now = now - now.mean()
        size = float(np.linalg.norm(now) * np.linalg.norm(self.shape))
        return size > 0 and float(now @ self.shape) / size > SAME

    def covers(self, box):
        """Whether a box found later is this line or a part of it, and not a longer line that took its place."""
        more = 0.8 * (self.box[3] - self.box[1])
        return _shared(self.box, box) > 0.5 and box[0] > self.box[0] - more and box[2] < self.box[2] + more


def _grey(picture):
    return cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY).astype(np.float32)


def _letters(grey):
    return grey - cv2.GaussianBlur(grey, (0, 0), max(2.0, grey.shape[0] / 5))


def _shared(a, b):
    """How much of the lower of two boxes is at the height of the other, for boxes that are above each other."""
    if min(a[2], b[2]) - max(a[0], b[0]) < 0.3 * min(a[2] - a[0], b[2] - b[0]):
        return 0.0
    return (min(a[3], b[3]) - max(a[1], b[1])) / max(1, min(a[3] - a[1], b[3] - b[1]))


def _find(engine, strip):
    """The box around each line of text. Pieces that sit side by side are one line."""
    found, _ = engine.auto_text_det(strip)
    height, width = strip.shape[:2]
    boxes = []
    for points in found if found is not None else []:
        (x0, y0), (x1, y1) = points.min(axis=0), points.max(axis=0)
        if y1 - y0 >= 8 and x1 - x0 >= 0.6 * (y1 - y0):
            boxes.append([int(x0), int(y0), int(x1) + 1, int(y1) + 1])
    lines = []
    for box in sorted(boxes):
        for line in lines:
            tall = min(line[3] - line[1], box[3] - box[1])
            level = min(line[3], box[3]) - max(line[1], box[1])
            if level > 0.6 * tall and box[0] - line[2] < 1.2 * tall:
                line[:] = [line[0], min(line[1], box[1]), max(line[2], box[2]), max(line[3], box[3])]
                break
        else:
            lines.append(box)
    return [(max(0, x0 - 3), max(0, y0 - 2), min(width, x1 + 3), min(height, y1 + 2)) for x0, y0, x1, y1 in lines]


def _frames(path, position):
    """Every frame's time and the part of its picture that can hold captions."""
    video = cv2.VideoCapture(path, cv2.CAP_FFMPEG)      # the other readers take a % for a numbering, or never answer
    try:
        rate = video.get(cv2.CAP_PROP_FPS) or 25
        every, number, last = max(1, round(rate / 30)), 0, -1.0
        while video.grab():
            time = video.get(cv2.CAP_PROP_POS_MSEC) / 1000
            number += 1
            if (number - 1) % every or time <= last:
                continue
            ok, picture = video.retrieve()
            if not ok:
                continue
            last = time
            height, width = picture.shape[:2]
            top, bottom = AREAS[position]
            strip = picture[int(height * top):max(int(height * bottom), int(height * top) + 1)]
            scale = SIZE / max(width, height)
            yield time, cv2.resize(strip, (max(16, round(width * scale)), max(16, round(strip.shape[0] * scale))),
                                   interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC), 1 / rate * every
    finally:
        video.release()


def _follow(engine, frames):
    """Every line of text in the video, and the time of the end."""
    showing, done, since, searched, end = [], [], [], -LOOK, 0.0
    for time, strip, length in frames:
        end = time + length
        lost = False
        for line in list(showing):
            if line.on(strip):
                line.misses, line.end = 0, None
                continue
            line.misses += 1
            line.end = time if line.end is None else line.end
            if line.misses > 2:         # one bad frame is not the end of a caption
                showing.remove(line)
                done.append(_read(engine, line))
                lost = True
        since.append((time, strip))
        steady = showing and not any(line.misses for line in showing)
        if not (lost or time - searched >= (LOOK_AGAIN if steady else LOOK)):
            continue
        searched = time
        for box in _find(engine, strip):
            known = [line for line in showing if _shared(line.box, box) > 0.5]
            if any(line.covers(box) for line in known):
                for line in known:
                    if not line.misses:
                        line.look(strip)
                continue
            new = Line(box, strip, time)
            for earlier, before in reversed(since[:-1]):
                if not new.on(before):
                    break
                new.start = earlier
            new.parts = [line for line in known if not line.misses]
            showing.append(new)
        since = since[-3:]
    for line in showing:
        line.end = end if line.end is None else line.end
        done.append(_read(engine, line))
    return done, end


def _read(engine, line):
    """The words of a line. It is read three times, over another part of the picture and with another margin when it
    can. Most readings decide the letters. A space is easily missed and hardly ever made up, so most spaces win."""
    readings = []
    for n, margin in ((len(line.views) // 2, 0), (0, 1), (-1, 0 if len(line.views) > 2 else 1)):
        (text, score), = engine.text_rec([line.views[n][margin]])[0]
        text = re.sub("^[.,'`]{1,2} | [.,'`]$", "", text.strip())        # specks beside the words
        readings.append((re.sub("^-+ ?", "- ", text), float(score)))
        if score < 0.3:         # not text at all
            break
    votes = Counter(_plain(text) for text, _ in readings)
    line.text, line.score = max(readings, key=lambda reading: (votes[_plain(reading[0])], reading[0].count(" "), reading[1]))
    line.views = line.mask = line.shape = None      # a film has thousands of lines
    return line


def _plain(text):
    return "".join(c for c in text.casefold() if c.isalnum())


def _alike(a, b):
    a, b = _plain(a), _plain(b)
    return a == b or min(len(a), len(b)) > 5 and SequenceMatcher(None, a, b, autojunk=False).ratio() > 0.9


def _grows(before, line):
    """Whether a line is the one before with more words, as in captions that show one word after another."""
    a, b = _plain(before.text), _plain(line.text)
    if before.last_piece >= 0.7 or not 0 < len(a) < len(b) or not b.startswith(a):
        return False
    # A new English word needs a boundary (No and Now are different). Chinese words can touch.
    if a[-1].isascii() and b[len(a)].isascii():
        letters = [i for i, c in enumerate(line.text.casefold()) if c.isalnum()]
        return letters[len(a)] > letters[len(a) - 1] + 1
    return True


def _whole(lines):
    """Of a line and a longer one found around it, keep the longer if it has the same words and more. Otherwise
    something in the picture was taken for a part of the line."""
    kept = []
    for line in sorted(lines, key=lambda line: line.start):
        parts = [part for part in line.parts if part in kept]
        if all(_plain(part.text) in _plain(line.text) for part in parts):
            kept = [other for other in kept if other not in parts] + [line]
            line.start = min([line.start] + [part.start for part in parts])
    return kept


def _joined(lines):
    """Put together what one line was split into, such as at a cut or when its words appear one after another."""
    out = []
    for line in sorted(lines, key=lambda line: (line.start, line.box[1])):
        line.last_piece = line.end - line.start
        for before in reversed(out):
            if abs(line.start - before.end) > 0.3 or _shared(before.box, line.box) < 0.5:
                continue
            grows = _grows(before, line)
            if _alike(before.text, line.text) or grows:
                if grows or line.score > before.score:
                    before.text, before.score, before.box = line.text, line.score, line.box
                before.end, before.last_piece = line.end, line.last_piece
                break
        else:
            out.append(line)
    return out


def _beside(line, other):
    """Whether two lines are shown together and begin at the same place, as when two people speak."""
    return (min(line.end, other.end) - max(line.start, other.start) > 0.5 * (line.end - line.start)
            and abs(line.box[0] - other.box[0]) < line.box[3] - line.box[1])


def _captions_only(lines, end):
    """Leave out text that is in the picture for another reason: logos, signs and what is too brief to read."""
    stays = [line for line in lines if line.end - line.start > TOO_LONG
             or len(lines) > 2 and line.end - line.start > 0.9 * end]
    lines = [line for line in lines if line not in stays and line.end - line.start >= 0.15]
    if len(lines) > 3:
        tall = np.median([line.box[3] - line.box[1] for line in lines])
        lines = [line for line in lines if 0.55 * tall < line.box[3] - line.box[1] < 1.8 * tall]
        centred = [line.off_centre < 0.06 for line in lines]
        if sum(centred) > 0.7 * len(lines):
            middle = [line for line, keep in zip(lines, centred) if keep]
            lines = [line for line in lines if line in middle or any(_beside(line, other) for other in middle)]
    return lines, stays


def _cues(lines):
    """Captions with a start, an end and their lines from top to bottom."""
    times = sorted({time for line in lines for time in (line.start, line.end)})
    marks = [time for n, time in enumerate(times) if not n or time - times[n - 1] > 0.12]

    def snap(time):
        return max((mark for mark in marks if mark <= time), default=time)

    cues = []
    for start, end in zip(marks, marks[1:]):
        shown = sorted((line for line in lines if snap(line.start) <= start and snap(line.end) >= end), key=lambda line: line.box[1])
        if not shown:
            continue
        text = "\n".join(line.text for line in shown)
        if cues and cues[-1]["text"] == text and cues[-1]["end"] == start:
            cues[-1]["end"] = end
        else:
            cues.append({"start": start, "end": end, "text": text, "score": min(line.score for line in shown)})
    return cues


def read(engine, path, position, min_confidence):
    """The captions, the text that was left out because it never changes, and whether there was any picture."""
    lines, end = _follow(engine, _frames(path, position))
    lines = [line for line in lines if line.score >= min_confidence and re.search(r"\w", line.text)]
    lines, stays = _captions_only(_joined(_whole(lines)), end)
    return _cues(lines), list(dict.fromkeys(line.text for line in stays)), end
