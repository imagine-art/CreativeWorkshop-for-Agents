"""Works out where the parts of an animated glTF file are at each moment of a film, so that Blender shows it like other players.

Blender reads the keys of an animation, but not the curves that a file draws between them, and bends some turns."""
import numpy as np

import glb

RATE = 24           # Blender takes this many frames of a file for a second
EARLY = 1e-4        # a key this close ahead has been reached; times in a file are rounded


class Film:
    """The moments that become frames, in seconds of the animation, how often it has started again by then, and what to tell."""

    def __init__(self, times, rounds, notes):
        self.times, self.rounds, self.notes = times, rounds, notes


def plan(path, settings, out, most):
    """Work out the frames and save the model with one frame of Blender for each."""
    if not glb.is_gltf(path):
        raise glb.Unreadable("this kind of file holds no animation", "animation.missing", "export the animated model as glb")
    model, name = Movement(path), settings["animation"].strip()
    names = model.names()
    chosen = model.choose(name) if names else []
    if names and not chosen:
        raise glb.Unreadable(f"this model has no animation called {name!r}", "animation.unknown", f"choose one of these: {', '.join(names)}")
    length, start, fps = model.length(chosen), settings["start"], settings["fps"]
    if not length > 0:
        raise glb.Unreadable("nothing moves in this model", "animation.missing", "3d.render.still takes a picture of it, and 3d.render.frames turns it around")
    if start >= length:
        raise glb.Unreadable(f"this animation ends after {length:.4g} seconds", "animation.too-short", "choose an earlier start")
    count = max(1, round((settings["seconds"] or length - start) * fps))
    if count > most:
        raise glb.Unreadable(f"{count} frames are too many for one film", "animation.too-long", f"choose fewer seconds or a lower fps; {most} frames fit")
    times = start + np.arange(count) / fps
    rounds = np.floor((times + EARLY) / length)         # an end that the file rounded up is the start of the next round
    times = (times - rounds * length).clip(0)
    model.write_at(out, chosen, times)
    others = [other for number, other in enumerate(names) if number not in chosen]
    return Film(times, rounds, [f"only the animation {names[0]!r} was filmed; this model also holds {', '.join(others)}"] if others and not name else [])


def calm(way, rounds, width):
    """The way of a camera that follows without shaking. When the movement starts again, so does the camera."""
    calmed = np.empty_like(way)
    for number in np.unique(rounds):
        own = np.flatnonzero(rounds == number)
        for frame in own:           # a straight line through what is near
            away = own - frame
            weight = np.exp(-(away / width) ** 2 / 2)
            total, lean, spread = weight.sum(), (weight * away).sum(), (weight * away ** 2).sum()
            level = weight @ way[own]
            across = total * spread - lean ** 2
            calmed[frame] = (spread * level - lean * ((weight * away) @ way[own])) / across if across > 1e-9 else level / total
    return calmed


class Movement(glb.Model):
    """The file with nothing but one movement in it."""
    packed = ("EXT_meshopt_compression", "KHR_meshopt_compression")         # Draco packs only surfaces, which some builds of Blender can open

    def _parts(self):
        return []       # the surfaces do not matter here

    def names(self):
        return [clip.get("name") or str(number) for number, clip in enumerate(self.json.get("animations", []), 1)]

    def choose(self, name):
        """The numbers of the animations to play. Nothing if there is no such name."""
        clips, names = self.json.get("animations", []), self.names()
        if name:
            wanted = [number for number, own in enumerate(names) if own == name] or \
                     [number for number, own in enumerate(names) if own.lower() == name.lower()]
            if not wanted and name.isdecimal() and 0 < int(name) <= len(names):
                wanted = [int(name) - 1]
            return wanted[:1]
        targets = [self._target(channel) for clip in clips for channel in clip["channels"]]
        return list(range(len(clips))) if len(set(targets)) == len(targets) else [0]      # if each moves something else, they belong together

    def _target(self, channel):
        target = channel["target"]
        pointer = target.get("extensions", {}).get("KHR_animation_pointer", {}).get("pointer")
        return pointer or f"/nodes/{target.get('node')}/{target['path']}"

    def _keys(self, sampler):
        keys = self.values(sampler["input"]).ravel()
        if not len(keys) or not np.isfinite(keys).all() or (np.diff(keys) < 0).any():
            raise glb.Unreadable("the times of an animation in this model are damaged")
        return keys

    def length(self, chosen):
        clips = self.json.get("animations", [])
        return max((self._keys(sampler)[-1] for number in chosen for sampler in clips[number]["samplers"]), default=0.0)

    def write_at(self, path, chosen, times):
        """Save as GLB with one frame of Blender for each of these times."""
        self.added = []
        before = len(self.json.setdefault("bufferViews", []))
        clock = self._list((np.arange(len(times)) / RATE).astype("<f4")[:, None], {"componentType": 5126, "type": "SCALAR"}, limits=True)
        channels, samplers = [], []
        for number in chosen:
            clip = self.json["animations"][number]
            for channel in clip["channels"]:
                sampler, target = clip["samplers"][channel["sampler"]], self._target(channel)
                rows = self.values(sampler["output"])
                kind = self.json["accessors"][sampler["output"]]["type"]
                turn = target.startswith("/nodes/") and target.endswith("/rotation")
                values = _at(times, self._keys(sampler), rows, sampler.get("interpolation", "LINEAR"), turn)
                samplers.append({"input": clock, "output": self._list(values.reshape(-1, rows.shape[1]).astype("<f4"), {"componentType": 5126, "type": kind})})
                channels.append({**channel, "sampler": len(samplers) - 1})
        for number, material in enumerate(self.json.get("materials", [])):
            material.setdefault("name", f"material {number}")       # Blender stumbles over a changing colour without one
        self.json["animations"] = [{"name": "film", "channels": channels, "samplers": samplers}]
        self._save(path, keep=before)


def _at(times, keys, rows, curve, turn):
    """The value at each time, by the rules of glTF. There can be several rows for one key, such as the weights of all shapes."""
    smooth = curve == "CUBICSPLINE"
    if not np.isfinite(rows).all() or len(rows) % (len(keys) * (3 if smooth else 1)):
        raise glb.Unreadable("the values of an animation in this model are damaged")
    rows = rows.reshape(len(keys), 3, -1) if smooth else rows.reshape(len(keys), -1)
    last = (np.searchsorted(keys, times + EARLY, "right") - 1).clip(0)
    following = (last + 1).clip(max=len(keys) - 1)
    if curve == "STEP":
        return rows[last]
    gap = (keys[following] - keys[last])[:, None]
    share = ((times - keys[last])[:, None] / np.where(gap > 0, gap, 1)).clip(0, 1)
    if smooth:
        begin, leave, arrive, end = rows[last, 1], rows[last, 2] * gap, rows[following, 0] * gap, rows[following, 1]
        values = begin + share ** 2 * (3 - 2 * share) * (end - begin) + share * (1 - share) * ((1 - share) * leave - share * arrive)
    else:
        begin, end = rows[last], rows[following]
        if turn:        # the shorter way round, at an even speed
            begin, end = _unit(begin), _unit(end)
            near = (begin * end).sum(1, keepdims=True)
            end, angle = np.where(near < 0, -end, end), np.arccos(np.abs(near).clip(0, 1))
            wide = np.where(angle > 1e-4, np.sin(angle), 1)
            values = np.where(angle > 1e-4, (np.sin((1 - share) * angle) * begin + np.sin(share * angle) * end) / wide, begin + share * (end - begin))
        else:
            values = begin + share * (end - begin)
    return _unit(values) if turn else values


def _unit(rows):
    size = np.linalg.norm(rows, axis=1, keepdims=True)
    return np.where(size > 0, rows / np.where(size > 0, size, 1), (0, 0, 0, 1))
