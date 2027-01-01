"""Answers a question about a picture with Qwen3.5, a small open model that sees pictures, on the CPU."""
import io
import json
import math
import os
import re
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageCms, ImageOps
from tokenizers import Tokenizer

CELL = 32                                   # the model sees a picture as cells of 32 x 32 pixels
CELLS = {"normal": 400, "fine": 1000}
MOST_TOKENS = {"short": 120, "full": 300}
ASK = {"short": "{}\nAnswer in the language of the question, in a few words, or in one sentence if needed. "
                "If the picture does not show it, say so.",
       "full": "{}\nAnswer in the language of the question, in two to five plain sentences, without headings, lists or bold text. "
               "If the picture does not show it, say so."}
START, PICTURE, END = "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"
_LOADED = {}


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _file(name):
    return os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model", name)


def _model(name):
    if name not in _LOADED:
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 8    # the same everywhere, as the number of threads changes the last digits
        _LOADED[name] = ort.InferenceSession(_file(name), options, providers=["CPUExecutionProvider"])
    return _LOADED[name]


def _tokenizer():
    if "tokenizer" not in _LOADED:
        _LOADED["tokenizer"] = Tokenizer.from_file(_file("tokenizer.json"))
    return _LOADED["tokenizer"]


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
    """The picture upright, in sRGB, and on white where it is transparent, or on grey when white would hide a part of it."""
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
        shade, seen = np.asarray(picture.convert("L")), np.asarray(cover)
        light = np.average(shade, weights=seen) > 200 or np.average(shade > 235, weights=seen) > 0.02   # white writing
        picture = Image.composite(picture, Image.new("RGB", picture.size, "grey" if light else "white"), cover)
    return picture


def size_for(width, height, cells):
    """Whole cells across and down that keep the shape, about as many as asked for."""
    scale = math.sqrt(cells / (width * height))
    across, down = max(1, round(width * scale)), max(1, round(height * scale))
    if across * down > cells * 1.1:         # a very long picture, a few cells high: a little shorter
        across, down = (cells // down, down) if across > down else (across, cells // across)
    return across, down


def look(picture, cells):
    """What the model sees: one row of numbers for every cell, and how many cells there are down and across."""
    across, down = size_for(*picture.size, cells)
    pixels = np.asarray(picture.resize((across * CELL, down * CELL), Image.Resampling.BICUBIC), np.float32) / 127.5 - 1
    # patches of 16 x 16 pixels, the four of a cell one after another, each twice as for two frames of a film
    patches = pixels.transpose(2, 0, 1).reshape(3, down, 2, 16, across, 2, 16).transpose(1, 4, 2, 5, 0, 3, 6)
    patches = np.repeat(patches.reshape(down * across * 4, 3, 1, 16, 16), 2, axis=2).reshape(down * across * 4, -1)
    grid = np.array([[1, down * 2, across * 2]], np.int64)
    seen = _model("picture.onnx").run(["image_features"], {"pixel_values": patches, "image_grid_thw": grid})[0]
    return seen, down, across


def _plain(text):
    """The question without the model's own marks, so that it stays a question."""
    for mark in [token.content for token in _tokenizer().get_added_tokens_decoder().values()]:
        text = text.replace(mark, " ")
    return text.strip()


def places(before, down, across, after):
    """Time, row and column of every token: a picture stands at one time, text runs on in all three."""
    picture = np.stack([np.zeros(down * across, np.int64), *np.divmod(np.arange(down * across), across)]) + before
    rest = before + max(down, across)
    return np.concatenate([np.tile(np.arange(before), (3, 1)), picture, np.tile(np.arange(rest, rest + after), (3, 1))], axis=1)


def answer(picture, question, length="short", detail="normal"):
    tokenizer, decoder = _tokenizer(), _model("text.onnx")
    seen, down, across = look(picture, CELLS[detail])
    before = tokenizer.encode(f"<|im_start|>user\n{START}", add_special_tokens=False).ids
    after = tokenizer.encode(f"{END}{ASK[length].format(question)}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                             add_special_tokens=False).ids
    tokens = before + [tokenizer.token_to_id(PICTURE)] * len(seen) + after
    inputs = _model("words.onnx").run(None, {"input_ids": np.array([tokens], np.int64)})[0].copy()
    inputs[0, len(before):len(before) + len(seen)] = seen
    place = places(len(before), down, across, len(after))[:, None, :].astype(np.int64)
    memory = {item.name: np.zeros([1 if side == "batch_size" else 0 if isinstance(side, str) else side for side in item.shape], np.float32)
              for item in decoder.get_inputs() if item.name.startswith("past")}
    names = [item.name for item in decoder.get_outputs()]
    stop = {tokenizer.token_to_id("<|im_end|>"), tokenizer.token_to_id("<|endoftext|>")}
    written, total = [], len(tokens)
    while len(written) < MOST_TOKENS[length]:
        given = {"inputs_embeds": inputs, "attention_mask": np.ones((1, total), np.int64), "position_ids": place,
                 "num_logits_to_keep": np.array(1, np.int64), **memory}
        out = dict(zip(names, decoder.run(None, given)))
        token = int(out["logits"][0, -1].argmax())      # always the likeliest word, so the answer stays the same
        if token in stop:
            break
        written.append(token)
        memory = {name: out[name.replace("past_key_values", "present").replace("past_", "present_")] for name in memory}
        inputs = _model("words.onnx").run(None, {"input_ids": np.array([[token]], np.int64)})[0]
        place, total = place[:, :, -1:] + 1, total + 1
    text = re.sub(r"```(\w*\n)?", "", tokenizer.decode(written)).strip()      # no frame around code
    return text if len(written) < MOST_TOKENS[length] else whole_sentences(text)


def whole_sentences(text):
    """An answer that hit the limit ends after its last whole sentence or line."""
    ends = [found.end() for found in re.finditer(r"[.!?]+[\"')\]]*(?=\s|$)|[。！？।]+|(?=\n)", text)
            if not re.search(r"(^|\s)(\d+|\w|Dr|Mr|Mrs|Ms|St|No|vs|e\.g|i\.e)\.$", text[:found.end()])]
    return text[:ends[-1]].strip() if ends and ends[-1] > len(text) // 3 else text + " ..."


def invoke(params):
    if params["capability"].split("@")[0] != "image.analyze.ask":
        raise LookupError(f"qwen-vl does not implement {params['capability']}")
    settings = params.get("settings") or {}
    question = _plain(str(settings.get("question", "What is in this picture?")))
    if not question:
        raise Unsuitable("question is empty", "write what you want to know, such as: what colour is the car?")
    text = answer(open_picture(params["inputs"]["image"]["path"]), question,
                  settings.get("length", "short"), settings.get("detail", "normal"))
    path = os.path.join(params["output_dir"], "answer.txt")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text + "\n")
    return {"outputs": {"answer": {"path": path, "format": "txt", "props": {}}}}


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        method = request.get("method")
        try:
            if method == "describe":
                reply["result"] = {"provider": "qwen-vl", "bindings": ["image.analyze.ask@1"]}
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
                "fix": error.fix if known else "check the picture, and that `bin/cw add qwen-vl` finished"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
