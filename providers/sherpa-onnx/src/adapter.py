"""sherpa-onnx provider: speaks provider-protocol@1 and finds who speaks when.

One model hears where voices start, stop and overlap, another one tells the voices apart. A transcript of the same
recording can be given along; its words then go to the person who was speaking at that moment.
"""
import json
import os
import sys

PROVIDER, VERSION = "sherpa-onnx", "2.0.4"
CAPABILITY = "audio.transcribe.diarize"
RATE = 16000            # what the models listen at
ALIKE = 0.65            # how far apart two samples of one voice may be; measured on recordings with 1, 2 and 4 people
SHORTEST = 0.3          # seconds; a shorter sound is no turn
BREATH = 0.5            # seconds of silence that do not end a turn
SLIP = 0.4              # seconds; a shorter change of speaker inside a sentence is an error of the word times


class Stop(Exception):
    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = code, fix


def decode(path):
    """The recording as the models hear it: one channel, 16,000 samples a second."""
    import av
    import numpy as np
    parts = []
    try:
        with av.open(path, metadata_errors="ignore") as container:
            if not container.streams.audio:
                raise Stop("input.no-sound", "this file has no sound in it", "use a recording that has sound")
            resampler = av.AudioResampler(format="flt", layout="mono", rate=RATE)
            for frame in container.decode(container.streams.audio[0]):
                parts += [part.to_ndarray()[0] for part in resampler.resample(frame)]
            parts += [part.to_ndarray()[0] for part in resampler.resample(None)]
    except av.error.FFmpegError as exc:
        raise Stop("input.unreadable", f"this file cannot be read as a recording ({exc.strerror})",
                   "check that it plays, or convert it with audio.format.convert") from exc
    sound = np.concatenate(parts) if parts else np.zeros(0, "float32")
    if not len(sound):
        raise Stop("input.unreadable", "no sound could be read from this file", "check that it plays, or convert it with audio.format.convert")
    return np.ascontiguousarray(sound, "float32")


def find_turns(sound, count):
    """[(start, end, voice)] in seconds. Turns overlap where people speak at the same time."""
    import sherpa_onnx as so
    folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model")
    turns, voices = (os.path.join(folder, name) for name in ("turns.onnx", "voices.onnx"))
    if not (os.path.isfile(turns) and os.path.isfile(voices)):
        raise Stop("provider.missing-model", "the speaker models are not downloaded yet", f"run: bin/cw add {PROVIDER}")
    threads = max(1, min(4, os.cpu_count() or 1))
    finder = so.OfflineSpeakerDiarization(so.OfflineSpeakerDiarizationConfig(
        segmentation=so.OfflineSpeakerSegmentationModelConfig(
            pyannote=so.OfflineSpeakerSegmentationPyannoteModelConfig(model=turns), num_threads=threads),
        embedding=so.SpeakerEmbeddingExtractorConfig(model=voices, num_threads=threads),
        clustering=so.FastClusteringConfig(num_clusters=count or -1, threshold=ALIKE),
        min_duration_on=SHORTEST, min_duration_off=BREATH))
    return [(turn.start, turn.end, turn.speaker) for turn in finder.process(sound).sort_by_start_time()]


def tidy(turns, duration):
    """Turns in order, inside the recording, with voices numbered in the order in which they are first heard."""
    numbers, out = {}, []
    for start, end, voice in sorted(turns):
        start, end = round(max(0, start), 3), round(min(end, duration), 3)
        if end > start:
            out.append((start, end, numbers.setdefault(voice, len(numbers))))
    return out


def label(names, count):
    given = [name.strip() for name in names.split(",")] if names.strip() else []
    if len(given) > count:
        raise Stop("setting.invalid", f"{len(given)} names were given, and {count} {'person was' if count == 1 else 'people were'} heard",
                   "give one name for each speaker, or set speakers to the number of people")
    labels = [given[i] if i < len(given) and given[i] else f"Speaker {i + 1}" for i in range(count)]
    if len({name.casefold() for name in labels}) < count:
        raise Stop("setting.invalid", "two speakers have the same name", "give every speaker a different name")
    return labels


def read_transcript(path, duration):
    """The sentences of a transcript: [{text, start, end, words: [{text, start, end}]}]."""
    fix = "use the JSON file that audio.transcribe.speech makes from this recording"
    try:
        with open(path, encoding="utf-8-sig") as f:
            data = json.load(f)
        segments = data["segments"]
        for item in [thing for segment in segments for thing in (segment, *segment["words"])]:
            if not isinstance(item["text"], str) or not 0 <= float(item["start"]) <= float(item["end"]):
                raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise Stop("transcript.unreadable", "this is not a transcript with the time of every word", fix) from exc
    if segments and max(float(segment["end"]) for segment in segments) > duration + 1:
        raise Stop("transcript.other-recording", "this transcript is longer than the recording", fix)
    return data, segments


def who(start, end, turns):
    """The voice heard most during a word. A word outside all turns goes to the nearest one."""
    heard = {}
    for first, last, voice in turns:
        shared = min(end, last) - max(start, first)
        if shared > 0:
            heard[voice] = heard.get(voice, 0) + shared
    if heard:
        return max(heard, key=lambda voice: (heard[voice], -voice))
    return min(turns, key=lambda turn: (max(turn[0] - end, start - turn[1]), turn[0]))[2]


def runs(values):
    """[(first, after last)] of equal neighbours."""
    edges = [0, *(i for i in range(1, len(values)) if values[i] != values[i - 1]), len(values)]
    return list(zip(edges, edges[1:]))


def next_slip(words, voices):
    """(first, after last, real voice) of a short word heard as another person, or None.

    One between two parts of the same person comes before one at an edge: only it has a neighbour on both sides.
    """
    parts, edges = runs(voices), []
    for first, last in parts if len(parts) > 1 else []:
        if words[last - 1]["end"] - words[first]["start"] >= SLIP:
            continue
        # A pause separates a short reply from a timestamp slip within continuous speech.
        if first and words[first]["start"] - words[first - 1]["end"] >= SLIP:
            continue
        if last < len(words) and words[last]["start"] - words[last - 1]["end"] >= SLIP:
            continue
        if not first or last == len(words):
            edges.append((first, last, voices[first - 1] if first else voices[last]))
        elif voices[first - 1] == voices[last]:
            return first, last, voices[last]
    return edges[0] if edges else None


def split(segment, turns):
    """One sentence as [(voice, segment)], cut where another person goes on."""
    words = segment["words"]
    if not words:
        return [(who(segment["start"], segment["end"], turns), dict(segment))]
    voices = [who(word["start"], word["end"], turns) for word in words]
    slip = next_slip(words, voices)
    while slip:
        first, last, voice = slip
        voices[first:last] = [voice] * (last - first)
        slip = next_slip(words, voices)             # the runs are others now
    parts = runs(voices)
    if len(parts) == 1:
        return [(voices[0], dict(segment))]
    out, text, at = [], segment["text"], 0
    for first, last in parts:                       # cut the sentence itself: only it knows where spaces belong
        begin = at
        for word in words[first:last]:
            found = text.find(word["text"], at)
            at = found + len(word["text"]) if found >= 0 else at
        said = text[begin:at if last < len(words) else None].strip()
        part = {**segment, "start": words[first]["start"], "end": words[last - 1]["end"], "text": said, "words": words[first:last]}
        sure = [word["confidence"] for word in part["words"] if "confidence" in word]
        if "confidence" in segment and sure:
            part["confidence"] = round(sum(sure) / len(sure), 3)
        out.append((voices[first], part))
    return out


def diarize(audio, transcript, settings, out_dir):
    sound = decode(audio)
    duration = len(sound) / RATE
    data, segments = read_transcript(transcript, duration) if transcript else ({}, [])
    turns = tidy(find_turns(sound, int(settings.get("speakers", 0))), duration)
    names = label(str(settings.get("names", "")), len({voice for _, _, voice in turns}))
    total = sum(end - start for start, end, _ in turns)
    result = {"duration": round(duration, 3), "speakers": []}
    for voice, name in enumerate(names):
        own = [end - start for start, end, number in turns if number == voice]
        result["speakers"].append({"name": name, "seconds": round(sum(own), 3), "share": round(sum(own) / total, 3), "turns": len(own)})
    result["turns"] = [{"start": start, "end": end, "speaker": names[voice]} for start, end, voice in turns]
    if transcript:
        said = [(names[voice], part) for segment in segments for voice, part in split(segment, turns)] if turns else [
            (None, dict(segment)) for segment in segments]
        lines = []
        for name, part in said:
            if not lines or lines[-1][0] != name:
                lines.append((name, []))
            lines[-1][1].append(part["text"])
        space = "" if data.get("language") in ("zh", "ja", "yue") else " "
        result.update({key: data[key] for key in ("language", "language_name", "language_confidence") if key in data})
        result["text"] = "\n\n".join((f"{name}: " if name else "") + space.join(texts) for name, texts in lines)
        result["segments"] = [{"speaker": name, **part, "words": [{**word, "speaker": name} for word in part["words"]]} for name, part in said]
    out = os.path.join(out_dir, "speakers.json")
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return {"speakers": {"path": out, "format": "json", "props": {"format": "json", "speakers": len(names), "turns": len(turns)}}}


def describe(_params):
    return {"provider": PROVIDER, "upstream_version": VERSION, "bindings": [f"{CAPABILITY}@1"]}


def invoke(params):
    if params["capability"].split("@")[0] != CAPABILITY:
        raise LookupError(params["capability"])
    inputs = params["inputs"]
    transcript = inputs["transcript"]["path"] if inputs.get("transcript") else None
    return {"outputs": diarize(inputs["audio"]["path"], transcript, params.get("settings") or {}, params["output_dir"])}


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message, "data": {"code": code, "message": message, "fix": fix}}}


def main():
    out, sys.stdout = sys.stdout, sys.stderr        # stray prints must never corrupt the protocol
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        request_id, method = request.get("id"), METHODS.get(request.get("method"))
        try:
            if method is None:
                response = _error(request_id, "protocol.unknown-method", f"unknown method {request.get('method')!r}", "use describe or invoke")
            else:
                response = {"jsonrpc": "2.0", "id": request_id, "result": method(request.get("params") or {})}
        except Stop as exc:
            response = _error(request_id, exc.code, str(exc), exc.fix)
        except LookupError as exc:
            response = _error(request_id, "provider.unsupported", f"{PROVIDER} does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            response = _error(request_id, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the recording plays")
        out.write(json.dumps(response) + "\n")
        out.flush()


if __name__ == "__main__":
    main()
