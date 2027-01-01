"""Reads a formula in a picture with TexTeller, a small model trained on printed and handwritten formulas, on the CPU."""
import io
import json
import os
import re
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageCms, ImageFilter, ImageOps
from tokenizers import Tokenizer

SIDE = 448              # the model sees a square of this size, with the formula in its upper left corner
MOST = 1000             # pieces of LaTeX in an answer; the model knows places for 1024
START, END = 0, 2       # the numbers of the pieces that open and close an answer
DOUBT = 0.6             # below this the model was torn between two readings
MUCH = 0.2              # formulas on paper cover about a twentieth of the picture, and photos of other things far more
_LOADED = {}


class Unsuitable(Exception):
    def __init__(self, message, fix):
        super().__init__(message)
        self.fix = fix


def _model():
    if not _LOADED:
        folder = os.path.join(os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files"), "model")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = 4    # the same everywhere, as the number of threads changes the last digits
        for name in ("picture", "text"):
            _LOADED[name] = ort.InferenceSession(os.path.join(folder, name + ".onnx"), options, providers=["CPUExecutionProvider"])
        _LOADED["pieces"] = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
    return _LOADED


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
    """The picture upright, in sRGB, and with paper behind it where it is transparent: white, or black when the writing is light."""
    try:
        with open(path, "rb") as handle, Image.open(handle) as opened:     # by its path, a raw TIFF would not be turned
            if getattr(opened, "n_frames", 1) > 1:          # the first picture that moves, not a poster in front of it
                opened.seek(1 if getattr(opened, "default_image", False) else 0)
            low = _low_halves(opened, path)
            opened.load()
            picture = ImageOps.exif_transpose(opened)
    except Image.DecompressionBombError:
        raise Unsuitable("the picture has too many pixels", "make it smaller first, or cut out the formula") from None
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
        box = cover.point(lambda value: 255 * (value > 127)).getbbox() or (0, 0, *cover.size)
        solid = np.asarray(cover.crop(box)) > 127
        inside = np.asarray(picture.crop(box))[solid]
        if solid.mean() > 0.5 and np.ptp(inside, axis=0).max() > 30:    # a card or a window with its own paper
            picture, cover = picture.crop(box), cover.crop(box)         # without its shadow
            behind = tuple(int(shade) for shade in np.median(inside, axis=0))
        else:
            behind = "black" if np.average(np.asarray(picture.convert("L")), weights=np.asarray(cover)) > 127 else "white"
        picture = Image.composite(picture, Image.new("RGB", picture.size, behind), cover)
    return picture


def _ground(grey, brightest=False):
    """The shade of the paper or screen at every point: the middle one of its surroundings, or the brightest."""
    picture = Image.fromarray(grey.astype(np.uint8))
    small = picture.copy()
    small.thumbnail((96, 96), Image.Resampling.BOX)
    if brightest:           # of paper on a table, this keeps more of the edge than the middle one does
        ground = small.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(5))
    else:
        ground = small.filter(ImageFilter.MedianFilter(21)).filter(ImageFilter.GaussianBlur(3))
    return np.asarray(ground.resize(picture.size, Image.Resampling.BICUBIC), np.float32)


def _inside(ink):
    """Where the picture is without a frame around it: (top, bottom, left, right)"""
    top, left, (bottom, right) = 0, 0, ink.shape
    while bottom - top > 2 and right - left > 2:
        part = ink[top:bottom, left:right]
        if min(part[0].mean(), part[-1].mean(), part[:, 0].mean(), part[:, -1].mean()) < 0.9:
            break
        top, bottom, left, right = top + 1, bottom - 1, left + 1, right - 1
    return top, bottom, left, right


def _unframed(grey):
    """The picture without a frame. A thin dark line around light paper stays: it can be a box that belongs to the formula."""
    paper = np.median(grey)
    top, bottom, left, right = _inside(abs(grey - paper) > 30)
    if top and grey[0].mean() < paper and top <= 0.06 * min(grey.shape):
        return np.pad(grey, max(grey.shape) // 5, constant_values=paper)        # paper around it, or the line would count as paper
    return grey[top:bottom, left:right]


def look(picture):
    """The formula alone, dark on white, as the numbers the model is given, and how much of the picture is not paper."""
    grey = np.asarray(picture.convert("L"), np.float32)
    grey = _unframed(grey)
    ground = _ground(grey)
    apart = grey - ground
    if np.maximum(apart - 12, 0).sum() > np.maximum(-apart - 12, 0).sum():      # a dark screen or a blackboard
        grey, ground = 255 - grey, 255 - ground
    if np.ptp(np.percentile(ground, (5, 95))) > 20:     # shadows
        grey = np.clip(grey / np.maximum(_ground(grey, brightest=True), 1), 0, 1) * 255
    paper = np.median(grey)
    busy = float((abs(grey - paper) > 25).mean()) if min(grey.shape) > 60 else 0    # a small picture can be all ink
    # a line is dark over a few pixels side by side, a speck is not
    around = np.asarray(Image.fromarray(grey.astype(np.uint8)).filter(ImageFilter.BoxBlur(1)), np.float32)
    brighter = grey[grey > paper]           # the grain of the paper, where there is no ink
    grain = min(0.6 * float((brighter - paper).mean()), 12) if brighter.size else 0      # more is not grain
    dark = grey[around < paper - max(12, 5 * grain)]
    if not dark.size:
        dark = grey[grey < paper - max(40, 15 * grain)]
    if not dark.size:
        raise Unsuitable("there is no formula to be seen in the picture", "use a picture with dark writing on light paper, or light on dark")
    ink = np.percentile(dark, 10)
    deep = paper - ink
    rows, columns = np.where(((around < paper - max(12, 0.08 * deep, min(5 * grain, 0.3 * deep))) & (grey < paper - 12)) | (grey < paper - max(0.5 * deep, 12)))
    grey = np.clip((grey - ink) / max(deep, 12), 0, 1) * 255
    grey = grey[rows.min():rows.max() + 1, columns.min():columns.max() + 1]
    scale = min(SIDE / grey.shape[1], SIDE / grey.shape[0])
    size = [max(1, int(length * scale)) for length in grey.shape[::-1]]
    small = Image.fromarray(grey.astype(np.uint8)).resize(size, Image.Resampling.BICUBIC if scale > 1 else Image.Resampling.BOX)
    given = np.zeros((1, 1, SIDE, SIDE), np.float32)
    given[0, 0, :size[1], :size[0]] = (np.asarray(small, np.float32) / 255 - 0.9545467) / 0.15394445
    return given, busy


def write(given):
    """The pieces of the answer, how sure the model was of each, and whether it came to an end."""
    model = _model()
    seen = model["picture"].run(None, {"pixel_values": given})[0]
    text = model["text"]
    past = {part.name: np.zeros((1, part.shape[1], 0, part.shape[3]), np.float32)
            for part in text.get_inputs() if part.name.startswith("past_key_values")}
    names = [part.name for part in text.get_outputs()]
    pieces, sure, last = [], [], START
    while len(pieces) < MOST:
        found = dict(zip(names, text.run(None, {"input_ids": np.array([[last]], np.int64), "encoder_hidden_states": seen,
                                                "use_cache_branch": np.array([bool(pieces)]), **past})))
        for name in past:
            if not pieces or ".encoder." not in name:       # what it knows of the picture is only worked out once
                past[name] = found[name.replace("past_key_values", "present")]
        scores = found["logits"][0, -1].astype(np.float64)
        last = int(scores.argmax())
        sure.append(float(1 / np.exp(scores - scores[last]).sum()))
        if last == END:
            return pieces, sure, True
        pieces.append(last)
        if any(len(pieces) >= long and pieces[-long:-step] == pieces[-long + step:]
               for steps, long in ((range(1, 5), 120), (range(5, 21), 320)) for step in steps):
            break                           # it says the same again and again, longer than the rows of a matrix do
    return pieces, sure, False


def tidy(latex):
    """The formula without the brackets around it and without spaces that mean nothing."""
    latex = re.sub(r"\\begin\{(equation|displaymath|math)\*?\}|\\end\{(equation|displaymath|math)\*?\}", " ", latex)
    latex = re.sub(r"\\(begin|end)\{(align|gather)\*?\}", r"\\\1{\2ed}", latex).replace("{split}", "{aligned}")
    lines = [line.strip() for line in re.split(r"(?<!\\)\\[\[\]()]|(?<=\\\\)\\\]", latex)]
    lines = [line for line in lines if line]
    latex = r" \\ ".join(lines)
    if len(lines) > 1:
        block = "aligned" if any(re.search(r"(?<!\\)&", line) and "\\begin" not in line for line in lines) else "gathered"
        latex = rf"\begin{{{block}}} {latex} \end{{{block}}}"
    latex = re.sub(r"(\\[bB]ig+[lr]?)\s*\{\s*(\\[{}|]|[^\s{}\\a-zA-Z])\s*\}", r"\1\2", latex)
    latex = re.sub(r"(\\[bB]ig+[lr]?)\s*\{\s*(\\[a-zA-Z]+)\s*\}", r"\1\2 ", latex)
    kept = re.split(r"(\\(?:text[a-z]*|mbox)\s*\{[^{}]*\})", latex)
    for n in range(0, len(kept), 2):
        kept[n] = re.sub(r"(?<!\\)\s+(?=[}^_&,;]|\\[a-zA-Z])|(?<=[{^_&])\s+", "", re.sub(r"\s+", " ", kept[n]))
    return re.sub(r"(\s|\\\\|\\(?=\s*$))+$", "", "".join(kept)).strip()


def whole(latex):
    """Whether everything that is opened is closed again."""
    plain = re.sub(r"\\\\|\\[{}]", "", latex)
    words = re.findall(r"\\(left|right|begin|end)(?![a-zA-Z])", plain)
    return (plain.count("{"), words.count("left"), words.count("begin")) == (plain.count("}"), words.count("right"), words.count("end"))


def read(picture):
    """(LaTeX, the least certainty, warnings)"""
    given, busy = look(picture)
    pieces, sure, ended = write(given)
    words = _model()["pieces"]
    latex = tidy(words.decode(pieces, skip_special_tokens=True))
    if not latex:
        raise Unsuitable("no formula could be read in the picture", "cut the picture to one formula, with little around it")
    warnings = []
    if busy > MUCH:
        warnings.append("This may not be a formula: much of the picture is dark or coloured. Cut it to the formula alone.")
    if not ended or not whole(latex):
        warnings.append("The formula is too long or too unclear, so it is not complete. Cut the picture into parts.")
    doubtful = [words.decode([piece]).strip() for piece, chance in zip(pieces, sure) if chance < DOUBT]
    doubtful = [word for word in dict.fromkeys(doubtful) if re.search(r"[^\s{}]", re.sub(r"[.,]?\\[\[\]()]|\\$", "", word))]
    if doubtful:
        more = f" and {len(doubtful) - 4} more" if len(doubtful) > 5 else ""
        warnings.append("Compare the result with the picture. Hard to read: " + "  ".join(doubtful[:4 if more else 5]) + more)
    return latex, min(sure), warnings


AROUND = {"nothing": "{}", "dollars": "${}$", "display": "\\[\n{}\n\\]"}


def invoke(params):
    if params["capability"].split("@")[0] != "document.ocr.formula":
        raise LookupError(f"texteller does not implement {params['capability']}")
    settings = params.get("settings") or {}
    latex, sure, warnings = read(open_picture(params["inputs"]["image"]["path"]))
    path = os.path.join(params["output_dir"], "formula.tex")
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(AROUND[settings.get("around", "nothing")].format(latex) + "\n")
    props = {"certainty": round(sure, 2)}
    if warnings:
        props["warnings"] = warnings
    return {"outputs": {"latex": {"path": path, "format": "tex", "props": props}}}



def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        method = request.get("method")
        try:
            if method == "describe":
                reply["result"] = {"provider": "texteller", "bindings": ["document.ocr.formula@1"]}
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
                "fix": error.fix if known else "check the picture, and that `bin/cw add texteller` finished"}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
