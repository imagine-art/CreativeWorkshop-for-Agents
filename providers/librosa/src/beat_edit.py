"""Cut a folder of clips to the beat of a song.

The song gives the places where a cut may fall: its beats, placed on the attack of the sound and not on a frame of the
analysis. How strong the music is decides how many beats a shot lasts. Every shot then takes the stretch of a clip
where most happens and which has not been shown yet. Cuts are counted in whole frames from the start of the video, so
that rounding never adds up.
"""
import json
import math
import os
import tempfile
from fractions import Fraction

import librosa
import numpy as np

from beat_edit_media import SOUND, STEP, Stop, canvas, clips_of, common_rate, music, render

RATE, HOP = 22050, 512                  # what finds the beats
FINE = 64                               # what places them: 3 ms
REACH = 0.05                            # seconds a beat may be moved to the attack next to it
FLOOR = 0.1                             # of the average loudness: weaker sound cannot be an attack
FAINTEST = 0.02                         # rise that counts as an attack; a single soft note only fills a few pitches
LEAD = 3.5                              # an attack is this many steps after the first frame that shows it
UNEVEN, WEAK = 0.12, 1.5                # beats that jump by more, or that stand out by less, are not a steady beat
REPEATS, FAINT = 0.2, 0.5               # nor is sound that does not repeat with the beat, or has no attacks at all
CONTRAST = 3.0                          # dB between quiet and strong passages that make a difference in pace
AROUND = 4                              # beats before and after that decide how strong a beat is
PACES = {"calm": (16, 8, 4), "normal": (8, 4, 2), "fast": (4, 2, 1)}       # beats per shot: quiet, middle, strong
FADE_OUT = 1.5                          # seconds, when the video ends before the music
MOST_CUTS = 2000


# ---------------------------------------------------------------- the song

def _loudness(sound, times):
    """dB between each time and the next one."""
    edges = np.append(times, times[-1] + np.median(np.diff(times))) * RATE
    power = np.concatenate([[0], np.cumsum(sound.astype(np.float64) ** 2)])
    edges = np.clip(edges.astype(int), 0, len(sound))
    return 10 * np.log10(np.diff(power[edges]) / np.maximum(np.diff(edges), 1) + 1e-8)


def _on_the_attack(sound, beats):
    """Move each beat to where the most new sound begins beside it, over all pitches, so a held bass note does not hide a hi-hat."""
    wide, window = 4 * FINE, np.hanning(4 * FINE)
    reach = round(REACH * RATE / FINE)
    padded = np.pad(sound, (reach + 8) * FINE)
    floor, out = FLOOR * wide * np.sqrt(np.mean(sound ** 2)) + 1e-9, []
    for beat in beats:
        first = round(beat * RATE / FINE) + 8 - 5                   # of the frames below, in steps of FINE
        pieces = np.lib.stride_tricks.sliding_window_view(padded[first * FINE:][:(2 * reach + 7) * FINE], wide)[::FINE]
        level = np.log(np.abs(np.fft.rfft(pieces * window, axis=1)) + floor)
        rise = np.maximum(level[3:] - level[:-3], 0).mean(axis=1)
        if rise.size and rise.max() > FAINTEST:
            beat = (first - 8 - reach + int(rise.argmax()) + LEAD) * FINE / RATE
        out.append(max(beat, 0))
    # A beat without an attack of its own may not end up on that of its neighbour.
    gap = np.median(np.diff(beats))
    return np.array([new if abs((new - old)) <= gap / 4 else old for new, old in zip(out, beats)])


def _repeats(onsets, gap):
    """How alike the attacks are one, two or four beats later: near 0 for speech, noise and hits at random, up to 1 for a loop."""
    # The beat finder answers with an even row of beats for any sound at all, so evenness alone proves nothing.
    centred = onsets - onsets.mean()
    power = max(float(centred @ centred), 1e-9)
    lags = [lag for beats in (1, 2, 4) for lag in range(beats * gap - 2, beats * gap + 3) if 0 < lag < len(centred)]
    return max((float(centred[lag:] @ centred[:-lag]) / power for lag in lags), default=0.0)


def beats_of(sound):
    """The beats of a song in seconds, how strong each is from 0 to 1, and the first beat of the first bar."""
    onsets = librosa.onset.onset_strength(y=sound, sr=RATE, hop_length=HOP)
    _, frames = librosa.beat.beat_track(onset_envelope=onsets, sr=RATE, hop_length=HOP, trim=False)
    frames = np.unique(frames)
    if len(frames) >= 8:
        gaps = np.diff(frames)
        uneven = np.median(np.abs(gaps - np.median(gaps))) / np.median(gaps)
        jumps = np.mean(np.abs(gaps - np.median(gaps)) > 0.15 * np.median(gaps))
        near = np.max([np.roll(onsets, n)[frames] for n in (-1, 0, 1)], axis=0)
        stands_out = near.mean() / max(onsets.mean(), 1e-9)
    if (len(frames) < 8 or uneven > UNEVEN or jumps > 0.3 or stands_out < WEAK or np.median(near) < FAINT and near.mean() < FAINT
            or _repeats(onsets, int(np.median(gaps))) < REPEATS):
        raise Stop("audio.no-steady-beat", "no steady beat was found in this music",
                   "choose music with a clear rhythm, or cut at fixed times with seconds_per_cut, such as 2")
    times = _on_the_attack(sound, frames * HOP / RATE)
    loud = _loudness(sound, times)
    padded = np.pad(loud, AROUND, mode="edge")
    smooth = np.convolve(padded, np.ones(2 * AROUND + 1) / (2 * AROUND + 1), mode="valid")
    low, high = np.percentile(smooth, [10, 90])
    strong = np.clip((smooth - low) / (high - low), 0, 1) if high - low >= CONTRAST else np.full(len(times), 0.5)
    bass = librosa.feature.melspectrogram(y=sound, sr=RATE, hop_length=HOP, n_mels=4, fmin=30, fmax=150).sum(axis=0)
    bass = np.maximum(np.diff(np.log(bass + 0.01 * bass.max() + 1e-9), prepend=0), 0)[np.minimum(frames, len(onsets) - 1)]
    chroma = librosa.util.sync(librosa.feature.chroma_stft(y=sound, sr=RATE, hop_length=HOP), frames, pad=True)
    change = np.linalg.norm(np.diff(chroma, axis=1), axis=0)                   # chords usually change with the bar
    change = np.pad(change, (max(len(times) - len(change), 0), 0))[-len(times):]    # no sound comes before a beat at 0
    weight = bass / (bass.mean() + 1e-9) + change / (change.mean() + 1e-9)
    return times, strong, int(np.argmax([weight[n::4].mean() for n in range(4)]))


# ---------------------------------------------------------------- the footage

class Footage:
    """What is left of every clip, and the stretch of it where most happens."""

    def __init__(self, clips):
        self.clips = clips
        self.free = [list(clip.scenes) for clip in clips]           # stretches without a cut inside, in seconds
        self.moved = [np.concatenate([[0], np.cumsum(clip.motion)]) for clip in clips]
        self.used = [0] * len(clips)

    def left(self):
        return sum(right - left for free in self.free for left, right in free)

    def best(self, n, seconds, tight):
        """(motion, start, free stretch) of the best place for a shot, or None. Tight wastes nothing."""
        found = None
        for place, (left, right) in enumerate(self.free[n]):
            room = right - left - seconds
            if room < 0:
                continue
            starts = np.array([left]) if tight else left + np.minimum(np.arange(int(room / STEP) + 2) * STEP, room)
            ends = np.interp((starts + seconds) / STEP, np.arange(len(self.moved[n])), self.moved[n])
            motion = (ends - np.interp(starts / STEP, np.arange(len(self.moved[n])), self.moved[n])) * STEP / seconds
            at = int(motion.argmax())
            if found is None or motion[at] > found[0] + 1e-9:
                found = float(motion[at]), float(starts[at]), place
        return found

    def take(self, n, start, seconds, place):
        left, right = self.free[n].pop(place)
        self.free[n][place:place] = [(a, b) for a, b in ((left, start), (start + seconds, right)) if b - a > 2 * STEP]
        self.used[n] += 1

    def choose(self, seconds, last, order, strength, tight):
        """The clip for the next shot. A clip is shown again only after all others, and never twice in a row."""
        places = {n: found for n in range(len(self.clips)) if (found := self.best(n, seconds, tight))}
        if len(places) > 1:
            places.pop(last, None)
        if not places:
            return None
        fewest = min(self.used[n] for n in places)
        if order == "given":
            n = min((n for n in places if self.used[n] == fewest))
        else:                                                       # the liveliest clips go to the strongest music
            ranked = sorted((n for n in places if self.used[n] == fewest), key=lambda n: places[n][0])
            n = ranked[round(strength * (len(ranked) - 1))]
        return n, places[n]


# ---------------------------------------------------------------- the edit

def _marks(sound, s, start):
    """Every place where a cut may fall, in seconds of the video, with its strength and its place in the bar."""
    fixed = float(s.get("seconds_per_cut", 0))
    if fixed:
        shortest = float(s.get("shortest_shot", 0.4))
        if fixed < shortest:
            raise Stop("video.shots-too-short", f"cuts every {fixed:g} seconds make shots shorter than shortest_shot, which is "
                       f"{shortest:g} seconds", "choose a smaller shortest_shot or a larger seconds_per_cut")
        times = np.arange(1, math.floor(len(sound) / RATE / fixed) + 2) * fixed
        return times, np.full(len(times), 0.5), None
    beats, strong, first = beats_of(sound)
    keep = beats > start + 1e-6
    bar = (np.arange(len(beats)) - first) % 4
    return beats[keep] - start, strong[keep], bar[keep]


def _beats_for(at, strong, bar, s):
    """How many beats a shot lasts that begins at beat `at`."""
    if bar is None:
        return 1
    if s.get("beats_per_cut", 0):
        return int(s["beats_per_cut"])
    level = float(strong[at:at + 4].mean()) if at < len(strong) else 0.5
    beats = PACES[s.get("pace", "normal")][0 if level < 0.3 else 2 if level > 0.7 else 1]
    if beats >= 4 and at < len(bar) and bar[at]:
        beats += 4 - int(bar[at]) - (4 if beats > 4 else 0)         # come back to the start of a bar
    return beats


def plan(marks, strong, bar, clips, total, fps, s, tight=False):
    """Shots as rows of the cut list, until `total` frames are filled or the footage ends."""
    footage, cuts, frame, at, last = Footage(clips), [], 0, -1, None
    frames = [round(Fraction(float(t)) * fps) for t in marks]
    # Length is judged between the marks themselves. Judged between frames, half of the cuts that are exactly the shortest
    # shot apart would be dropped, because the nearest frame is now a little earlier and now a little later.
    shortest = float(s.get("shortest_shot", 0.4))
    last_cut = total - math.ceil(Fraction(str(shortest)) * fps) + 1     # the last shot may miss part of a frame too
    while frame < total:
        beats = _beats_for(max(at, 0), strong, bar, s) if at >= 0 or bar is None else 1
        here = float(marks[at]) if at >= 0 else 0.0
        ends = [n for n in range(at + 1, len(frames)) if marks[n] - here >= shortest - 1e-6 and frame < frames[n] <= last_cut]
        ends = [n for n in ends if n >= at + beats][:1] + [n for n in ends if n < at + beats][::-1]
        options = [(frames[n], n) for n in ends] or [(total, len(frames))]
        for end, mark in options:                                   # a shorter shot where no clip is long enough
            seconds = float((end - frame) / fps)
            strength = float(strong[max(at, 0)]) if len(strong) else 0.5
            chosen = footage.choose(seconds, last, s.get("order", "given"), strength, tight)
            if chosen:
                break
        else:
            break
        last, (motion, start, place) = chosen
        footage.take(last, start, seconds, place)
        cuts.append({"clip": clips[last].name, "from": round(start, 4), "frame": frame, "start": round(float(frame / fps), 4),
                     "end": round(float(end / fps), 4), "strength": round(strength, 2), "motion": round(motion, 2)})
        frame, at = end, mark
        if len(cuts) > MOST_CUTS:
            raise Stop("video.too-many-cuts", f"this makes more than {MOST_CUTS} cuts", "choose a calmer pace or a shorter length")
    return cuts, frame, footage


def _automatic(clips, sound, s, fps):
    start = float(s.get("start_at", 0))
    rest = len(sound) / RATE - start
    if rest < 1:
        raise Stop("audio.start-after-end", f"the music is only {len(sound) / RATE:.1f} seconds long",
                   "choose a start_at at least one second before its end")
    wanted = float(s.get("length", 0))
    if wanted > rest + 0.05:
        raise Stop("audio.too-short", f"from {start:g} seconds on, the music lasts {rest:.1f} seconds and not {wanted:g}",
                   "choose a smaller length or start_at, or make the music longer first")
    total = math.floor(Fraction(min(wanted or rest, rest)) * fps + Fraction(1, 1000))
    marks, strong, bar = _marks(sound, s, start)
    cuts, end, footage = plan(marks, strong, bar, clips, total, fps, s)
    if end < total:
        packed = plan(marks, strong, bar, clips, total, fps, s, tight=True)
        if packed[1] > end:
            cuts, end, footage = packed
    if not cuts or (wanted and end < total):
        have = sum(right - left for clip in clips for left, right in clip.scenes)
        raise Stop("video.not-enough-footage", f"the clips fill {float(end / fps):.1f} of {float(total / fps):.1f} seconds "
                   f"without showing anything twice; together they last {have:.1f} seconds",
                   "add clips, choose a shorter length, or a faster pace if the clips are short")
    shown = marks[marks < float(end / fps)]
    tempo = None if bar is None else round(60 / float(np.median(np.diff(marks))), 1) if len(marks) > 1 else None
    return cuts, end, {"music_from": start, "tempo": tempo, "beats": [] if bar is None else [round(float(t), 4) for t in shown]}


# ---------------------------------------------------------------- a cut list that was changed by hand

def _again(path, clips, sound, fps):
    """Cuts from a cut list. Start, clip and from can be changed; everything else follows from them."""
    fix = "start from the cut_list of an earlier run and change only start, clip and from"
    try:
        with open(path, encoding="utf-8-sig") as f:
            document = json.load(f)
        rows = [(float(row["start"]), str(row["clip"]), float(row["from"])) for row in document["cuts"]]
        start, length = float(document.get("music_from", 0)), float(document["length"])
        beats = [float(t) for t in document.get("beats", [])]
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise Stop("edit.broken", f"the cut list cannot be read: {error!r}", fix) from None
    numbers = [start, length, *beats, *(n for row in rows for n in (row[0], row[2]))]
    if not rows or len(rows) > MOST_CUTS or not all(math.isfinite(n) and n >= 0 for n in numbers) or rows[0][0]:
        raise Stop("edit.broken", "the cut list needs at least one cut, the first at 0, and no negative times", fix)
    if start + length > len(sound) / RATE + 0.1:
        raise Stop("audio.too-short", f"the cut list needs {start + length:.1f} seconds of music", "use the music it was made with")
    total, named, cuts = round(Fraction(length) * fps), {clip.name: clip for clip in clips}, []
    for n, (at, name, begin) in enumerate(rows, 1):
        frame = round(Fraction(at) * fps)
        end = round(Fraction(rows[n][0]) * fps) if n < len(rows) else total
        if end <= frame:
            raise Stop("edit.order", f"cut {n} at {at:g} seconds does not end after it starts", "put the cuts in order of start")
        if name not in named:
            raise Stop("edit.unknown-clip", f"cut {n} names {name!r}, which is not in the ZIP", "use one of: " + ", ".join(list(named)[:8]))
        if begin + float((end - frame) / fps) > named[name].seconds + float(1 / fps):
            raise Stop("edit.clip-too-short", f"cut {n} needs {name} from {begin:g} to {begin + float((end - frame) / fps):.2f} "
                       f"seconds, but it ends at {named[name].seconds:.2f}", "take it from an earlier place, or cut sooner")
        cuts.append({"clip": name, "from": round(begin, 4), "frame": frame, "start": round(float(frame / fps), 4),
                     "end": round(float(end / fps), 4)})
    return cuts, total, {"music_from": start, "tempo": document.get("tempo"), "beats": beats}


def edit(inputs, s, out_dir):
    with tempfile.TemporaryDirectory(dir=out_dir) as work:
        changed = (inputs.get("edit") or {}).get("path")
        clips = clips_of(inputs["clips"]["path"], work, look=not changed)
        song = music(inputs["audio"]["path"], work)
        heard = librosa.resample(song.mean(axis=1), orig_sr=SOUND, target_sr=RATE)
        if np.abs(heard).max(initial=0) < 1e-3:
            raise Stop("audio.silent", "the music is silent", "choose another sound file")
        fps = common_rate(clips)
        if changed:
            cuts, total, about = _again(changed, clips, heard, fps)
        else:
            cuts, total, about = _automatic(clips, heard, s, fps)
        size = canvas(clips, s.get("aspect", "auto"))
        first = round(about["music_from"] * SOUND)
        count = round(total / fps * SOUND)
        part = np.zeros((count, 2), np.float32)
        played = song[first:first + count]
        part[:len(played)] = played
        if first + count < len(song) - SOUND // 10:
            fade = min(round(FADE_OUT * SOUND), count // 4)
            part[count - fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        video = os.path.join(out_dir, "edit.mp4")
        lowered = render(video, work, cuts, {clip.name: clip for clip in clips}, total, fps, size,
                         s.get("fit", "cover"), part, float(s.get("keep_sound", 0)))
    names = {cut["clip"] for cut in cuts}
    for cut in cuts:
        if about["beats"]:
            nearest = min(about["beats"], key=lambda t: abs(t - cut["start"]))
            cut["off_beat"] = round(cut["start"] - nearest, 4) if cut["frame"] else None
    report = {"length": round(float(total / fps), 4), "frames": total, "fps": str(fps), "width": size[0], "height": size[1],
              **about, "cuts": cuts, "not_used": [clip.name for clip in clips if clip.name not in names],
              "music_turned_down_db": lowered}
    listing = os.path.join(out_dir, "cuts.json")
    with open(listing, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    return {"video": {"path": video, "format": "mp4",
                      "props": {"width": size[0], "height": size[1], "duration": report["length"], "cuts": len(cuts)}},
            "cut_list": {"path": listing, "format": "json", "props": {"cuts": len(cuts)}}}
