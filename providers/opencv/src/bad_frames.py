"""Find frames that do not belong between their neighbours, and frames that stand still while the rest moves.

A frame is bad only when the frames before and after it agree with each other and it agrees with neither. A cut, a
fast object or a new scene fails the first half of that test, so it is left alone.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np
from redraw import motion, moved, outside, tiles

LONG = 0.06          # share of the picture that a glitch of several frames must cover: a blink is smaller
AGREE = 0.20         # most of the picture that may differ between the frames around a glitch
REPEAT = 1.5         # most that any square of a repeated picture may differ, in grey levels
MOVING = 4.0         # least that some square must change for the picture to be moving
CADENCE = 0.12       # more repeats than this per frame are how the video was made, not faults
STROBE = 0.20        # more glitches than this are a flashing light or an effect


@dataclass
class Run:
    first: int
    last: int
    kind: str
    match: float = 1.0           # how well the frames around it fit each other
    reason: str = field(default="")

    @property
    def length(self):
        return self.last - self.first + 1


def grey(picture):
    return cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)


class Search:
    """Give it every frame in order, small and in colour, then call done()."""

    def __init__(self, find, max_gap, sensitivity):
        self.glitches, self.repeats = find in ("both", "glitches"), find in ("both", "repeats")
        self.max_gap = max_gap
        self.level = 30 - 26 * sensitivity                   # grey levels a square must be off by
        self.least = 0.15 * 10 ** (-2 * sensitivity)         # share of the picture that must be off
        self.window, self.start = [], 0                      # the frames in memory, and the number of the first
        self.steps = []                                      # change since the frame before: mean, and in the worst square
        self.found, self.damaged = [], []
        self.known = {}                                      # how unlike two frames are, by their numbers
        self.past = None                                     # the frame before the window
        self.resume = 1                                      # frames before this one are settled

    def add(self, picture, damaged=False):
        if self.window:
            change = tiles(cv2.absdiff(grey(picture), grey(self.window[-1])))
            self.steps.append((float(change.mean()), float(change.max())))
        else:
            self.steps.append((0.0, 0.0))
        number = self.start + len(self.window)
        if damaged:
            self.damaged.append(number)
        self.window.append(picture)
        if len(self.window) == self.max_gap + 3:
            self._next()

    def _off(self, picture, other):
        return float((tiles(outside(picture, other)) > self.level).mean())

    def _unlike(self, one, other):
        """How much of one of these two frames in the window cannot be made by moving the parts of the other.

        Looking both ways also finds pictures that only lost their detail: a sharp one cannot be made from those.
        """
        key = self.start + one, self.start + other
        if key not in self.known:
            self.known[key] = self._compare(self.window[one], self.window[other])
        return self.known[key]

    def _compare(self, a, b):
        return max(self._off(p, moved(q, motion(grey(p), grey(q)), 1)) for p, q in ((a, b), (b, a)))

    def _look(self):
        """Is the second frame in the window the start of a glitch?"""
        if not self.glitches or self.start + 1 < self.resume or len(self.window) < 3:
            return
        # nearly every frame ends here: it is like the one before it, or can be followed from there
        if self._off(self.window[1], self.window[0]) < self.least or self._unlike(0, 1) < self.least:
            return
        for after in range(2, min(len(self.window), self.max_gap + 2)):
            apart = self._unlike(0, after)
            least = max(self.least + 3 * apart, LONG if after > 2 else 0)
            if apart <= AGREE and all(self._unlike(*sorted((middle, side))) >= least
                                      for middle in range(1, after) for side in (0, after)):
                run = Run(self.start + 1, self.start + after - 1, "glitch", round(1 - apart, 3))
                if not self._sound(after, apart):
                    run.reason = "a frame beside it seems to be bad too"
                self.found.append(run)
                self.resume = self.start + after
                return

    def _sound(self, after, apart):
        """Are the frames on both sides of a glitch good ones themselves?

        In any movement a frame further away fits worse. If it fits much better, the nearer one is bad too.
        """
        if apart < self.least:
            return True
        further = [] if self.past is None else [(self.past, self.window[after])]
        if after + 1 < len(self.window):
            further.append((self.window[0], self.window[after + 1]))
        return all(self._compare(*pair) >= apart / 2 for pair in further)

    def _next(self):
        self._look()
        self.known = {key: value for key, value in self.known.items() if key[0] > self.start}
        self.past = self.window.pop(0)
        self.start += 1

    def done(self):
        """The runs to repair and the runs to leave alone, each in order."""
        while len(self.window) > 2:
            self._next()
        count = len(self.steps)
        repair, leave = [], []
        for run in joined(self.damaged, "damaged"):
            (repair if run.length <= self.max_gap else leave).append(run)
            run.reason = "" if run.length <= self.max_gap else "longer than max_gap"
        if sum(run.length for run in self.found) > max(3, STROBE * count):
            for run in self.found:
                run.reason = "so many that it looks like a flashing light or an effect"
            leave += self.found
        else:
            for run in self.found:
                (leave if run.reason else repair).append(run)
        repeats = self._repeats() if self.repeats else []
        some = [run for run in repeats if not run.reason]
        if len(some) > max(5, CADENCE * count):
            for run in some:
                run.reason = "so many that the video seems to be made with fewer pictures a second"
        for run in repeats:
            (leave if run.reason else repair).append(run)
        repair, crowded = apart(repair, count, self.max_gap)
        return repair, sorted(leave + crowded, key=lambda run: run.first)

    def _repeats(self):
        still = [i for i in range(1, len(self.steps)) if self.steps[i][1] < REPEAT]
        runs = []
        for run in joined(still, "repeat"):
            if run.first < 2 or run.last + 1 >= len(self.steps):
                continue                              # it starts or ends still
            around = self.steps[run.first - 1], self.steps[run.last + 1]
            own = max(self.steps[i][0] for i in range(run.first, run.last + 1))
            if min(peak for _, peak in around) < MOVING or min(mean for mean, _ in around) < 5 * own:
                continue                              # hardly anything moves, so nothing is missing
            if run.length > self.max_gap:
                run.reason = "longer than max_gap, so it may be a held picture"
            runs.append(run)
        return runs


def joined(numbers, kind):
    runs = []
    for number in sorted(set(numbers)):
        if runs and number == runs[-1].last + 1:
            runs[-1].last = number
        else:
            runs.append(Run(number, number, kind))
    return runs


def apart(runs, count, max_gap):
    """Merge runs that touch, and set aside those without a good frame on both sides."""
    good, bad = [], []
    for run in sorted(runs, key=lambda run: (run.first, run.last)):
        if good and run.first <= good[-1].last + 1:
            last = good[-1]
            if run.last > last.last:
                last.last = run.last
            last.match = min(last.match, run.match)
        else:
            good.append(Run(run.first, run.last, run.kind, run.match))
    for run in list(good):
        if run.first == 0 or run.last >= count - 1:
            run.reason = "at the very start or end, with nothing on one side to draw it from"
        elif run.length > max_gap:
            run.reason = "longer than max_gap"
        if run.reason:
            good.remove(run)
            bad.append(run)
    return good, bad
