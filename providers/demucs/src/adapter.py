"""demucs provider: speaks provider-protocol@1 to split songs into stems with Demucs v4 (htdemucs) on the CPU."""
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from fractions import Fraction
from pathlib import Path

# PyTorch calls getpass.getuser during import. The isolated Windows environment
# can omit USERNAME and has no Unix pwd fallback.
if os.name == "nt" and not os.environ.get("USERNAME"):
    os.environ["USERNAME"] = "creativeworkshop"

import demucs
import imageio_ffmpeg
import sphn
import torch
from demucs.api import Separator
from demucs.audio import convert_audio
from demucs.htdemucs import HTDemucs
from safetensors.torch import load_file

MODEL = "955717e8"   # htdemucs, Demucs v4's default: one hybrid transformer, four stems
STEMS = ("vocals", "drums", "bass", "other")
MAX_MINUTES = 10                            # memory grows with length: 1.5 GB for 3 minutes, 3.3 GB for 10
STAMP = (2020, 1, 1, 0, 0, 0)               # a fixed date inside the ZIP, so the same song gives the same bytes
_SEPARATOR = None


class Refusal(ValueError):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


class LocalSeparator(Separator):
    """Use the two pinned files directly, without Demucs' remote or pickle loaders."""

    def _load_model(self):
        folder = Path(self._repo)
        config = json.loads((folder / f"{MODEL}.json").read_text(encoding="utf-8"))
        if config["klass"] != "demucs.htdemucs.HTDemucs" or json.loads(config["args"]):
            raise ValueError("Expected the HTDemucs four-stem model configuration")
        settings = json.loads(config["kwargs"])
        segment = settings["segment"]
        settings["segment"] = Fraction(segment["numerator"], segment["denominator"])
        model = HTDemucs(**settings)
        if set(model.sources) != set(STEMS):
            raise ValueError("Expected vocals, drums, bass and other")
        model.load_state_dict(load_file(str(folder / f"{MODEL}.safetensors"), device="cpu"), strict=True)
        self._model = model.eval()
        self._audio_channels = model.audio_channels
        self._samplerate = model.samplerate


def _separator():
    global _SEPARATOR
    if _SEPARATOR is None:
        folder = Path(os.environ.get("CW_FILES_DIR") or Path(sys.prefix) / "files") / "model"
        # Turn off random time shifts so repeated runs give the same stems.
        _SEPARATOR = LocalSeparator(model=MODEL, repo=folder, device="cpu", shifts=0, overlap=0.25, split=True)
    return _SEPARATOR


def _read(path):
    """Returns the audio as channels x samples floats, its sample rate and its channel count."""
    name = os.path.basename(path)
    unreadable = Refusal(f"{name} could not be read as audio",
                         "convert it to WAV, FLAC, MP3 or Ogg first with audio.format.convert")
    try:
        seconds = sphn.durations([path])[0]
    except Exception:
        raise unreadable from None
    if seconds is None:
        raise unreadable
    if seconds > MAX_MINUTES * 60:
        raise Refusal(f"{name} is {seconds / 60:.1f} minutes long, and this utility separates up to {MAX_MINUTES} minutes",
                      f"split it into parts of up to {MAX_MINUTES} minutes with audio.edit.split, then separate each part")
    try:
        data, rate = sphn.read(path)
    except Exception:
        raise unreadable from None
    channels, samples = data.shape
    if not samples:
        raise Refusal(f"{name} holds no sound", "check that the right file was given")
    if channels > 2:
        raise Refusal(f"{name} has {channels} channels, and the model separates mono or stereo",
                      "mix it down to stereo first with audio.format.channels")
    return torch.from_numpy(data), int(rate), channels


def _separate(path):
    """Returns each stem at the input's sample rate, channel count and length, and those three."""
    wav, rate, channels = _read(path)
    separator = _separator()
    # always convert, even at 44.1 kHz: Demucs only converts a mono input when it also resamples it
    music = convert_audio(wav, rate, separator.samplerate, separator.audio_channels)
    with torch.inference_mode():
        _, stems = separator.separate_tensor(music)
    return stems, rate, channels, wav.shape[1]


def _back(stem, rate, channels, samples):
    stem = convert_audio(stem, _separator().samplerate, rate, channels)[:, :samples]
    return torch.nn.functional.pad(stem, (0, samples - stem.shape[1]))


def _ffmpeg(*args, **more):
    return subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", *args], capture_output=True, **more)


def _tags(path):
    """What FFmpeg needs to copy the title, artist and other tags of the song. Nothing when it has none."""
    about = _ffmpeg("-nostdin", "-i", path).stderr.decode("utf-8", "replace")
    if "Metadata:" not in about:
        return []
    # Ogg files have their tags in the stream and not in the file.
    stream = re.search(r"^Input #0, ogg,.*?Stream #0:(\d+)[^\n]*Audio:", about, re.DOTALL | re.MULTILINE)
    return ["-i", path, "-map", "0:a", "-map_metadata", f"1:s:{stream[1]}" if stream else "1", "-map_chapters", "-1"]


def _save(stem, rate, tags, out):
    """Write a WAV and return its peak level in dBFS (None for silence).

    24 bits hold all that can be heard. Parts of a loud song can peak above full scale, which only 32-bit float holds.
    """
    peak = float(stem.abs().max()) if stem.numel() else 0.0
    sound = ["-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(stem.shape[0]), "-i", "pipe:0"]
    kind = ["-c:a", "pcm_f32le" if peak > 1 else "pcm_s24le", out]
    data = stem.T.contiguous().numpy().astype("<f4").tobytes()
    done = _ffmpeg(*sound, *tags, *kind, input=data)
    if done.returncode and tags:                # the sound is right without its tags
        done = _ffmpeg(*sound, *kind, input=data)
    if done.returncode:
        raise RuntimeError((done.stderr.decode("utf-8", "replace").strip().splitlines() or ["the sound could not be written"])[-1])
    return round(20 * math.log10(peak), 1) if peak >= 2 ** -16 else None


def stems(params):
    source = params["inputs"]["audio"]["path"]
    found, rate, channels, samples = _separate(source)
    out, part = (os.path.join(params["output_dir"], name) for name in ("stems.zip", "stem.wav"))
    listed, tags = [], _tags(source)
    with zipfile.ZipFile(out, "w") as archive:     # WAV barely compresses, so the stems are stored as they are
        for name in STEMS:
            peak = _save(_back(found[name], rate, channels, samples), rate, tags, part)
            archive.writestr(zipfile.ZipInfo(f"{name}.wav", date_time=STAMP), Path(part).read_bytes())
            listed.append({"name": name, "file": f"{name}.wav", "peak_dbfs": peak})
        manifest = {"model": "htdemucs", "sample_rate": rate, "channels": channels,
                    "seconds": round(samples / rate, 3), "stems": listed}
        archive.writestr(zipfile.ZipInfo("manifest.json", date_time=STAMP), json.dumps(manifest, indent=2) + "\n")
    os.remove(part)
    return {"outputs": {"archive": {"path": out, "format": "zip",
                                    "props": {"stems": len(listed), "seconds": manifest["seconds"],
                                              "sample_rate": rate, "channels": channels}}}}


def vocals(params):
    keep = (params.get("settings") or {}).get("keep", "vocals")
    if keep not in ("vocals", "instrumental"):
        raise Refusal(f"keep must be vocals or instrumental, not {keep!r}",
                      "use keep=vocals for the voice alone or keep=instrumental for the music without it")
    source = params["inputs"]["audio"]["path"]
    found, rate, channels, samples = _separate(source)
    part = found["vocals"] if keep == "vocals" else found["drums"] + found["bass"] + found["other"]
    out = os.path.join(params["output_dir"], f"{keep}.wav")
    peak = _save(_back(part, rate, channels, samples), rate, _tags(source), out)
    return {"outputs": {"audio": {"path": out, "format": "wav",
                                  "props": {"keep": keep, "seconds": round(samples / rate, 3), "sample_rate": rate,
                                            "channels": channels, "peak_dbfs": peak}}}}


HANDLERS = {"audio.separate.stems@1": stems, "audio.separate.vocals@1": vocals}


def describe(_params):
    return {"provider": "demucs", "upstream_version": demucs.__version__, "bindings": sorted(HANDLERS)}


def invoke(params):
    handler = HANDLERS.get(params.get("capability"))
    if handler is None:
        raise LookupError(params.get("capability"))
    return handler(params)


METHODS = {"describe": describe, "invoke": invoke}


def _error(request_id, code, message, fix):
    return {"jsonrpc": "2.0", "id": request_id,
            "error": {"code": -32000, "message": message,
                      "data": {"code": code, "message": message, "fix": fix}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        req = json.loads(line)
        rid = req.get("id")
        method = METHODS.get(req.get("method"))
        try:
            if method is None:
                resp = _error(rid, "protocol.unknown-method", f"unknown method {req.get('method')!r}", "use describe or invoke")
            else:
                resp = {"jsonrpc": "2.0", "id": rid, "result": method(req.get("params") or {})}
        except Refusal as exc:
            resp = _error(rid, "input.unsupported", str(exc), exc.fix)
        except LookupError as exc:
            resp = _error(rid, "provider.unsupported", f"demucs does not implement {exc}", "check machine.yaml bindings")
        except Exception as exc:
            resp = _error(rid, "provider.failed", f"{type(exc).__name__}: {exc}", "check that the input is a valid audio file")
        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
