"""Say which sounds are in a recording and when: judge each piece of it, then join the pieces that agree."""
import csv
import difflib
import functools
import json
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import numpy as np
import sherpa_onnx
from recording import PIECE, RATE, Recording, Refusal

FILES = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model")
MODEL, LABELS = (os.path.join(FILES, name) for name in ("model.int8.onnx", "class_labels_indices.csv"))
WORKERS = min(4, os.cpu_count() or 1)
SILENCE = "Silence"
UNHEARD = 1e-4                  # -80 dB: the model calls anything this quiet silence, so it need not be asked
NARROWEST = 2                   # seconds; times are not known better than this
NOTES = ["Times are accurate to about 2 seconds.", "A score is how sure the result is, from 0 to 1, not how loud the sound is."]


def names():
    for path in (MODEL, LABELS):
        if not os.path.isfile(path):
            raise Refusal("provider.missing-model", f"{os.path.basename(path)} is missing", "install this utility again")
    with open(LABELS, encoding="utf-8", newline="") as file:
        return [row["display_name"] for row in csv.DictReader(file)]


def _plain(text):
    return " ".join(text.split()).casefold()


def _closest(asked, known):
    """The names that contain what was asked for, then the ones that are spelled like it."""
    asked = _plain(asked)
    within = sorted((name for name in known if asked in name or (len(name) > 2 and name in asked)), key=len)
    alike = difflib.get_close_matches(asked, known, 5, 0.6)
    return [known[name] for name in dict.fromkeys(alike[:2] + within + alike)][:5]


def look_for(text, all_names):
    """The places in the list of the names asked for. Some names have commas in them, so the longest match counts."""
    known = {_plain(name): name for name in all_names if name != SILENCE}
    parts, wanted = [part for part in (part.strip() for part in text.split(",")) if part], []
    while parts:
        for count in range(len(parts), 0, -1):
            name = known.get(_plain(", ".join(parts[:count])))
            if name:
                break
        else:
            if _plain(parts[0]) == _plain(SILENCE):
                raise Refusal("audio.unknown-sound", "Silence is not a sound to look for", "use audio.analyze.silence to find silent parts")
            close = _closest(parts[0], known)
            raise Refusal("audio.unknown-sound", f"there is no sound called {parts[0]!r}", "the closest names are: " + "; ".join(close)
                          if close else "use everyday English names such as Speech, Music, Dog, Siren, Laughter or Applause")
        wanted.append(all_names.index(name))
        parts = parts[count:]
    return list(dict.fromkeys(wanted))


@functools.cache                # loading the model takes longer than judging a short recording
class Listener:
    def __init__(self, count):
        self.count = count
        self.tagger = sherpa_onnx.AudioTagging(sherpa_onnx.AudioTaggingConfig(
            model=sherpa_onnx.AudioTaggingModelConfig(
                zipformer=sherpa_onnx.OfflineZipformerAudioTaggingModelConfig(model=MODEL), num_threads=1, provider="cpu"),
            labels=LABELS, top_k=count))

    def scores(self, piece):
        """How sure the model is of each sound, or nothing if there is nothing to hear."""
        if np.ptp(piece) <= 2 * UNHEARD:
            return None
        stream = self.tagger.create_stream()
        # Short pieces are filled up with silence: the model judges those of a second or less far better that way.
        stream.accept_waveform(RATE, np.pad(piece, (0, PIECE - len(piece))))
        result = np.zeros(self.count, np.float32)
        for event in self.tagger.compute(stream):
            result[event.index] = event.prob
        return result

    def listen(self, recording):
        """The start and the scores of every piece, in order, with only a few pieces in memory at a time."""
        with ThreadPoolExecutor(WORKERS) as pool, closing(recording.pieces()) as pieces:
            waiting = deque()
            for start, piece in pieces:
                waiting.append((start, pool.submit(self.scores, piece)))
                if len(waiting) > 2 * WORKERS:
                    start, scores = waiting.popleft()
                    yield start, scores.result()
            for start, scores in waiting:
                yield start, scores.result()


def stretches(starts, scores, lowest, total):
    """Join the pieces in a row that have the sound.

    Pieces overlap by half. A piece without the sound also tells about the half that it shares with the next one, so a
    stretch begins where the last piece without the sound ends, and ends where the next one without it begins.
    """
    found, first = [], None
    for at in range(len(starts) + 1):
        heard = at < len(starts) and scores[at] >= lowest
        if heard and first is None:
            first = at
        elif not heard and first is not None:
            start = starts[first - 1] + PIECE / RATE if first else 0
            end = starts[at] if at < len(starts) else total
            if end - start < NARROWEST:
                start = max(0, min((start + end) / 2 - NARROWEST / 2, total - NARROWEST))
                end = min(total, start + NARROWEST)
            found.append({"start": round(start, 2), "end": round(end, 2), "score": round(float(max(scores[first:at])), 3)})
            first = None
    return found


def classify(path, settings, out_dir):
    all_names = names()
    # Use the score precision for both the array filter and the individual stretches.
    lowest = float(np.float32(settings.get("lowest_score", 0.3)))
    most = int(settings.get("most_sounds", 20))
    wanted = look_for(settings.get("only") or "", all_names)
    silence = all_names.index(SILENCE)
    recording, starts, kept, silent = Recording(path), [], {}, True
    for at, (start, scores) in enumerate(Listener(len(all_names)).listen(recording)):
        starts.append(start)
        if scores is None:
            continue
        silent = silent and int(scores.argmax()) == silence
        for index in np.flatnonzero(scores >= lowest):          # the few sounds that count, not all 527 of each piece
            kept.setdefault(int(index), {})[at] = float(scores[index])
    kept.pop(silence, None)
    silent = silent and not kept
    sounds = []
    for index, heard in sorted(kept.items()):
        if wanted and index not in wanted:
            continue
        parts = stretches(starts, [heard.get(at, -1) for at in range(len(starts))], lowest, recording.seconds)
        sounds.append({"name": all_names[index], "score": max(part["score"] for part in parts),
                       "seconds": round(sum(part["end"] - part["start"] for part in parts), 2), "stretches": parts})
    sounds.sort(key=lambda sound: (-sound["score"], -sound["seconds"]))
    report = {"duration": round(recording.seconds, 3), "silent": silent, "sounds": sounds[:most],
              "left_out": max(0, len(sounds) - most), "notes": NOTES}
    if wanted:
        heard = {sound["name"] for sound in sounds}
        report["not_heard"] = [all_names[index] for index in wanted if all_names[index] not in heard]
    out = os.path.join(out_dir, "sounds.json")
    with open(out, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    return {"path": out, "format": "json", "props": {
        "duration": report["duration"], "silent": silent, "found": len(sounds), "strongest": [sound["name"] for sound in sounds[:5]]}}
