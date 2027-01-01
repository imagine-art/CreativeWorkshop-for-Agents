"""Find where one scene ends and the next begins, without mistaking fast movement for it."""
import numpy as np

WIDTH, HEIGHT, BLOCK = 64, 40, 8            # the pictures are compared at this size
REACH_X, REACH_Y = 24, 16                   # how far a block is looked for
SHIFTS = [(y, x) for y in range(-REACH_Y, REACH_Y + 1) for x in range(-REACH_X, REACH_X + 1)
          if max(abs(x), abs(y)) <= 2 or (x % 2 == 0 and y % 2 == 0)]
FOUND = 0.75                                # share of the blocks that must be found again
CHANGED = 4                                 # mean difference, of 255, below which nothing much happened


def _soften(picture):
    """Average each pixel with its neighbours, so that moving by half a pixel does not look like a change."""
    wide = np.pad(picture.astype(np.int16), ((1, 1), (1, 1), (0, 0)), mode="edge")
    rows = wide[:-2] + 2 * wide[1:-1] + wide[2:]
    return (rows[:, :-2] + 2 * rows[:, 1:-1] + rows[:, 2:]) // 16


def unmatched(first, second):
    """How badly the blocks of one picture can be found near their place in the next, from 0 to 255."""
    first, second = _soften(first), _soften(second)
    around = np.full((HEIGHT + 2 * REACH_Y, WIDTH + 2 * REACH_X, 3), 1000, np.int16)
    around[REACH_Y:-REACH_Y, REACH_X:-REACH_X] = second
    best = np.full((HEIGHT // BLOCK, WIDTH // BLOCK), 255.0)
    for y, x in SHIFTS:
        there = around[REACH_Y + y:REACH_Y + y + HEIGHT, REACH_X + x:REACH_X + x + WIDTH]
        off = np.abs(first - there).reshape(HEIGHT // BLOCK, BLOCK, WIDTH // BLOCK, BLOCK * 3).mean((1, 3))
        np.minimum(best, off, out=best)
    # What leaves the picture cannot be found again, so the worst blocks do not count.
    return float(np.sort(best, axis=None)[:round(best.size * FOUND)].mean())


class CutFinder:
    """Takes small RGB pictures one by one. A cut stands out from the changes just before and after it."""

    def __init__(self):
        self.recent, self.changes, self.known = [], [], {}
        self.cuts = set()                   # n: there is a cut between picture n and n + 1
        self.count = 0

    def add(self, picture):
        if self.recent:
            self.changes.append(float(np.abs(picture.astype(np.int16) - self.recent[-1]).mean()))
        self.recent = [*self.recent, picture][-4:]
        self.count += 1
        if self.count >= 3:
            self._judge(self.count - 3)

    def finish(self):
        if self.count >= 2:
            self._judge(self.count - 2)
        return self.cuts

    def _unmatched(self, pair):
        if pair not in self.known:
            place = pair - (self.count - len(self.recent))
            self.known[pair] = unmatched(self.recent[place], self.recent[place + 1])
            self.known.pop(pair - 4, None)
        return self.known[pair]

    def _judge(self, pair):
        beside = [n for n in (pair - 1, pair + 1) if 0 <= n < len(self.changes)]
        if self.changes[pair] < CHANGED:
            return
        # Things that move are found again nearby, however fast. After a cut they are not.
        lost = self._unmatched(pair)
        clear = CHANGED if len(beside) == 2 else 2 * CHANGED        # there is less to compare with at either end
        if lost >= clear and all(lost >= 2 * self._unmatched(n) for n in beside):
            self.cuts.add(pair)
