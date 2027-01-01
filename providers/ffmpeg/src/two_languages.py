"""Put the captions of two languages together, though each has its own times and its own way to split sentences."""
import bisect

SHARED = 0.5            # share of the shorter caption that both must be on screen to belong together
BRIEF = 0.7             # seconds; a caption that would stand alone for less joins its neighbour
LEAST_MATCHED = 0.5     # share of the second language that must find a partner


class Apart(ValueError):
    """Two files whose times have nothing to do with each other."""


def _shared(one, other):
    return min(one[1], other[1]) - max(one[0], other[0])


def _free(cue, taken):
    """The longest stretch of a caption during which none of the others is on screen."""
    best, at = (cue[0], cue[0]), cue[0]
    for start, end in sorted((t[0], t[1]) for t in taken if _shared(cue, t) > 0) + [(cue[1], cue[1])]:
        if start - at > best[1] - best[0]:
            best = (at, start)
        at = max(at, end)
    return best


def pair(first, second):
    """([(start, end, words, second words)], matched): every caption of both languages is in it at least once.

    The first language keeps its times. A long sentence of the second stays on screen while the first shows its parts.
    """
    first, partners, alone, matched = sorted(first), [[] for _ in first], [], 0
    starts, longest = [cue[0] for cue in first], max((cue[1] - cue[0] for cue in first), default=0)
    for cue in sorted(second):
        nearby = range(bisect.bisect_left(starts, cue[0] - longest), bisect.bisect_left(starts, cue[1]))
        near = [n for n in nearby if _shared(first[n], cue) > 0]
        length = cue[1] - cue[0]
        # Input cues are normalized through SRT. Compare in milliseconds so offsets cannot change an exact tie.
        chosen = [n for n in near if round(_shared(first[n], cue) * 1000)
                  >= SHARED * round(min(length, first[n][1] - first[n][0]) * 1000)]
        matched += bool(chosen)
        if not chosen and near:
            start, end = _free(cue, [first[n] for n in near])
            if round((end - start) * 1000) < BRIEF * 1000:
                chosen = [max(near, key=lambda n: _shared(first[n], cue))]
            else:
                cue = (start, end, cue[2])
        for n in chosen:
            partners[n].append(cue[2])
        if not chosen:
            alone.append((cue[0], cue[1], "", cue[2]))
    if matched < LEAST_MATCHED * len(second):
        raise Apart(f"only {matched} of {len(second)} captions of the second language are on screen together with the first")
    cues = [(start, end, words, " ".join(found)) for (start, end, words), found in zip(first, partners)]
    return sorted(cues + alone, key=lambda cue: cue[:2]), matched
