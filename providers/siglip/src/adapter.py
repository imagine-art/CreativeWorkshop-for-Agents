"""SigLIP provider: which words fit a picture. Everything runs on the CPU, from files the runtime installed."""
import io
import json
import math
import os
import re
import string
import sys
import unicodedata

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageCms, ImageOps
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
SIDE = 224                                  # pixels: what the model looks at
TOKENS, END = 64, 1                         # length of a phrase for the model, and the token that ends and fills it
SCALE, BIAS = math.exp(4.7649970054626465), -12.9324369430542      # from the weights of google/siglip-base-patch16-224
ASK = "{}", "This is a photo of {}."
# From the model's value to a chance that the word is right. Fitted on 600 photos with known contents (COCO val2017),
# as SLOPE * (value - SHARE * best value of the built-in words) + START. Next to a word that fits very well, others count less.
SHARE, SLOPE, START = 0.3, 0.527, 2.740
OWN_MOST = 500                              # own words: each takes a few hundredths of a second
_LOADED = {}


class Unsuitable(ValueError):
    """An input or setting that cannot be used. The second part says what to do."""

    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _file(name):
    path = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model", name)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{name} was not found; run `bin/cw add siglip` while connected to the internet")
    return path


def _model(name):
    if name not in _LOADED:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4    # the same everywhere, as the number of threads changes the last digits
        _LOADED[name] = ort.InferenceSession(_file(name), options, providers=["CPUExecutionProvider"])
    return _LOADED[name]


def _unit(vectors):
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def look(picture):
    """The picture as a direction that can be compared with those of phrases."""
    pixels = np.asarray(picture.resize((SIDE, SIDE), Image.Resampling.BICUBIC), np.float32) / 127.5 - 1
    return _unit(_model("picture.onnx").run(["pooler_output"], {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0])[0]


def _tokens(phrase):
    if "tokenizer" not in _LOADED:
        _LOADED["tokenizer"] = Tokenizer.from_file(_file("tokenizer.json"))
        _LOADED["tokenizer"].no_padding()
        _LOADED["tokenizer"].no_truncation()
    if not phrase.isascii():                # jalapeño is not in its alphabet, jalapeno is
        phrase = "".join(letter for letter in unicodedata.normalize("NFKD", phrase) if not unicodedata.combining(letter))
    plain = " ".join(phrase.lower().translate(str.maketrans("", "", string.punctuation)).split())
    return [token for token in _LOADED["tokenizer"].encode(plain).ids if token != END]


def read(phrases):
    """A direction for every phrase. One at a time: in the 8-bit model, phrases read together change each other a little."""
    out = np.zeros((len(phrases), 768), np.float32)
    for row, phrase in enumerate(phrases):
        for way in ASK:
            tokens = (_tokens(way.format(phrase))[:TOKENS - 1] + [END] * TOKENS)[:TOKENS]
            out[row] += _unit(_model("words.onnx").run(["pooler_output"], {"input_ids": np.array([tokens], np.int64)})[0])[0]
    return _unit(out)


def built_in():
    """{word: (what the model is asked, broader words, shift of its value)} from words.txt"""
    words = {}
    with open(os.path.join(HERE, "words.txt"), encoding="utf-8") as lines:
        for line in lines:
            if not line.strip() or line.startswith("#"):
                continue
            broader, entries = line.strip().split(": ", 1)
            for entry in entries.split("; "):
                entry, _, shift = entry.partition(" @ ")
                word, _, phrase = entry.partition(" = ")
                if word in words:
                    raise ValueError(f"words.txt has {word!r} twice")
                words[word] = phrase or word, () if broader == "-" else tuple(broader.split(", ")), float(shift or 0)
    return words


def _built_in_directions(words):
    with np.load(os.path.join(HERE, "words.npz"), allow_pickle=False) as stored:
        if stored["phrases"].tolist() != [phrase for phrase, _, _ in words.values()]:
            raise ValueError("words.npz does not belong to words.txt; run make_words.py")
        return _unit(stored["directions"].astype(np.float32))


def _chance(values, best):
    return 1 / (1 + np.exp(-(SLOPE * (values - SHARE * best) + START)))


def built_in_chances(words, values):
    """How likely each built-in word is right. The raises were measured on photos, so a drawing or a page gets none."""
    best = float(values.max())
    plain = _chance(values, best)
    graphic = any(chance >= 0.5 and "graphic" in broader for chance, (_, broader, _) in zip(plain, words.values()))
    shifts = np.array([shift for _, _, shift in words.values()])
    return _chance(values + (np.minimum(shifts, 0) if graphic else shifts), best)


def own_words(text):
    words = {}
    for part in re.split(r"[,;\t\r\n]", text):
        word = " ".join(part.strip(" \"\u201c\u201d").split())
        if word:
            words.setdefault(word.lower(), word)
    words = list(words.values())
    if len(words) > OWN_MOST:
        raise Unsuitable(f"words has {len(words)} entries, but {OWN_MOST} is the most", "leave out words, or run it once for each part")
    for word in words:
        tokens = _tokens(word)
        if not tokens or _LOADED["tokenizer"].token_to_id("<unk>") in tokens:
            raise Unsuitable(f"the model cannot read {word!r}", "write the words in English, with plain letters")
        if len(tokens) > 40:
            raise Unsuitable(f"{word[:40]!r}... is too long for one keyword", "put a comma between the words")
    return words


def _to_8bit(picture):
    """Pillow's own convert() turns deep greys white."""
    if picture.mode != "F" and not picture.mode.startswith("I"):
        return picture
    values = np.nan_to_num(np.asarray(picture).astype(np.float64), posinf=0, neginf=0)
    # A file of 16 bits has their whole range, however dark it is. One of 32 bits, or with fractions, does not say
    # where white is: there it is the value that all but a few stray pixels stay under.
    top = np.percentile(values, 99.9)
    likely = {"F": (1, 255, 65535), "I": (255, 65535)}.get(picture.mode, (65535,))
    most = next((white for white in likely if top <= white * 1.01), top)
    return Image.fromarray(np.rint(np.clip(values / most, 0, 1) * 255).astype(np.uint8))


def _low_halves(opened, path):
    """The lower 8 of the 16 bits of each colour, which Pillow leaves out, where one colour means see-through. Or None."""
    if "transparency" not in opened.info or [tile[3] for tile in opened.tile] not in (["RGB;16B"], [("RGB;16B",)]):
        return None
    with Image.open(path) as again:
        again.tile = [(*tile[:3], "RGB;16L") for tile in again.tile]        # read each pair of bytes the other way round
        again.load()
        return ImageOps.exif_transpose(again)


def open_picture(path):
    """The picture upright, in sRGB, and on white where it is transparent, or on grey when what is left is light."""
    try:
        with open(path, "rb") as handle, Image.open(handle) as opened:     # by its path, a raw TIFF would not be turned
            if getattr(opened, "n_frames", 1) > 1:          # the first picture that moves, not a poster in front of it
                opened.seek(1 if getattr(opened, "default_image", False) else 0)
            low = _low_halves(opened, path)
            opened.load()
            picture = ImageOps.exif_transpose(opened)
    except Image.DecompressionBombError:
        raise Unsuitable("the picture has too many pixels", "make it smaller first; 1000 pixels are plenty here") from None
    except (OSError, SyntaxError, ValueError):
        raise Unsuitable("the file cannot be read as a picture", "check that it opens in a picture viewer") from None
    if picture.mode.startswith("I") and "transparency" in picture.info:
        # Compare before RGBA conversion clips different deep greys to the same value.
        opaque = np.asarray(picture) != picture.info["transparency"]
        cover = Image.fromarray(opaque.astype(np.uint8) * 255)
    elif low is not None:
        key = np.array(picture.info["transparency"])
        opaque = ((np.asarray(picture) != key >> 8) | (np.asarray(low) != key & 255)).any(axis=2)
        cover = Image.fromarray(opaque.astype(np.uint8) * 255)
    else:
        cover = picture.convert("RGBA").getchannel("A") if picture.has_transparency_data else None
    profile = picture.info.get("icc_profile")
    picture = _to_8bit(picture)
    if profile:
        try:
            plain = picture if picture.mode in ("RGB", "CMYK", "L") else picture.convert("RGB")
            picture = ImageCms.profileToProfile(plain, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                                                ImageCms.createProfile("sRGB"), outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass                            # a damaged profile, or one for another kind of picture
    picture = picture.convert("RGB")
    if cover is not None:
        if cover.getextrema()[1] == 0:
            raise Unsuitable("the picture is fully transparent", "use a picture with something in it")
        light = np.average(np.asarray(picture.convert("L")), weights=np.asarray(cover)) > 200       # a white logo
        picture = Image.composite(picture, Image.new("RGB", picture.size, "grey" if light else "white"), cover)
    return picture


def tags(path, settings):
    text = str(settings.get("words") or "")
    names = own_words(text) if text.strip() else None
    if names == []:
        raise Unsuitable("words has no words in it", "write words with commas between them, or leave it out")
    sure, most = float(settings.get("sure", 0.5)), int(settings.get("most", 20))
    words = built_in()
    picture = open_picture(path)
    small = np.asarray(picture.resize((SIDE, SIDE), Image.Resampling.BOX)).astype(int)
    if np.ptp(small, axis=(0, 1)).max() <= 4:
        return []                           # one colour, or hardly more: nothing is in it
    seen = look(picture)
    values = SCALE * (_built_in_directions(words) @ seen) + BIAS
    if names:
        own = SCALE * (read(names) @ seen) + BIAS
        chances = _chance(own, max(float(values.max()), float(own.max())))
        words = {name: (name, (), 0) for name in names}
    else:
        chances = built_in_chances(words, values)
    found = {}
    for word, chance in zip(words, chances.tolist()):
        if chance >= sure:
            found[word] = max(chance, found.get(word, 0))
            if settings.get("broader", True):
                for wide in words[word][1]:
                    found[wide] = max(chance, found.get(wide, 0))
    ranked = sorted(found, key=lambda word: (-found[word], word not in words, word))[:most]
    return [{"word": word, "score": round(found[word], 3)} for word in ranked]


def invoke(params):
    if params["capability"].split("@")[0] != "image.analyze.tags":
        raise LookupError(f"siglip does not implement {params['capability']}")
    found = tags(params["inputs"]["image"]["path"], params.get("settings") or {})
    path = os.path.join(params["output_dir"], "tags.json")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"count": len(found), "keywords": ", ".join(item["word"] for item in found), "tags": found}, handle,
                  ensure_ascii=False, indent=2)
    return {"outputs": {"tags": {"path": path, "format": "json", "props": {
        "count": len(found), "keywords": ", ".join(item["word"] for item in found)}}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        method = request.get("method")
        try:
            if method == "describe":
                reply["result"] = {"provider": "siglip", "bindings": ["image.analyze.tags@1"]}
            elif method == "invoke":
                reply["result"] = invoke(request.get("params") or {})
            elif method == "shutdown":
                reply["result"] = {"ok": True}
            else:
                raise ValueError(f"unknown method: {method}")
        except Exception as error:
            known = isinstance(error, Unsuitable)
            reply["error"] = {"code": -32000, "message": str(error), "data": {
                "code": "input.unsuitable" if known else "provider.failed", "message": str(error),
                "fix": error.fix if known else "check the picture, and that `bin/cw add siglip` finished"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
