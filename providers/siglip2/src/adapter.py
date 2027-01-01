"""SigLIP provider: vectors for pictures and phrases in one shared space, with SigLIP 2 base on ONNX Runtime."""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageOps

PROVIDER = "siglip2"
UPSTREAM_VERSION = "2"
CAPABILITY = "image.analyze.embed@1"
MODEL_NAME = "siglip2-base-patch16-224"
SIDE = 224                   # pixels the model looks at, in both directions
PHRASE_TOKENS = 64           # the length the model was trained with
_LOADED = {}


def _file(name):
    files_dir = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    return os.path.join(files_dir, "siglip2-base", name)


def _session(name):
    """One half of the model, loaded when first needed: a search without words never reads the text half."""
    if name not in _LOADED:
        if not os.path.isfile(_file(name)):
            raise FileNotFoundError(f"SigLIP 2 was not found at {_file(name)}; "
                                    "run `bin/cw add siglip2` while connected to the internet")
        import onnxruntime
        _LOADED[name] = onnxruntime.InferenceSession(_file(name), providers=["CPUExecutionProvider"])
    return _LOADED[name]


def _tokenizer():
    if "tokenizer" not in _LOADED:
        from tokenizers import Tokenizer
        _LOADED["tokenizer"] = Tokenizer.from_file(_file("tokenizer.json"))   # pads every phrase to PHRASE_TOKENS
    return _LOADED["tokenizer"]


def _visible_rgb(image):
    """The picture as a person sees it: upright, 8-bit, transparent areas on white."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I;16"):
        # Pillow clips 16-bit grey instead of scaling it, which turns the picture white.
        samples, clear = np.asarray(image), image.info.get("transparency")
        image = Image.fromarray((samples // 257).astype(np.uint8))
        if clear is not None:       # one exact 16-bit shade; its neighbours can look the same in 8 bits
            image.putalpha(Image.fromarray(np.where(samples == clear, 0, 255).astype(np.uint8)))
    if image.has_transparency_data:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, (255, 255, 255, 255)), image)
    return image.convert("RGB")


def _unit(values):
    """The one vector in a model answer, scaled to length 1."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    length = np.linalg.norm(values)
    if not np.isfinite(length) or length == 0:
        raise ValueError("the model returned no usable vector")
    return values / length


def _image_vector(image):
    pixels = np.asarray(image.resize((SIDE, SIDE), Image.Resampling.BILINEAR), dtype=np.float32) / 127.5 - 1
    return _unit(_session("vision.onnx").run(["pooler_output"], {"pixel_values": pixels.transpose(2, 0, 1)[None]})[0])


def _phrase_vector(phrase):
    # The model learned from lower-case text.
    tokens = _tokenizer().encode(phrase.lower()).ids
    if len(tokens) > PHRASE_TOKENS:
        raise ValueError("the phrase is too long; use up to about 40 words")
    return _unit(_session("text.onnx").run(["pooler_output"], {"input_ids": np.array([tokens], dtype=np.int64)})[0])


def _numbers(vector):
    return [round(float(v), 6) for v in vector]


def embed(params):
    with Image.open(params["inputs"]["image"]["path"]) as opened:
        picture = _image_vector(_visible_rgb(opened))
    report = {"model": MODEL_NAME, "dimensions": len(picture), "vector": _numbers(picture)}
    props = {"dimensions": len(picture)}
    phrase = " ".join(params["settings"]["phrase"].split())
    if phrase:
        words = _phrase_vector(phrase)
        similarity = round(float(picture @ words), 4)
        report["phrase"] = {"text": phrase, "similarity": similarity, "vector": _numbers(words)}
        props["similarity"] = similarity

    os.makedirs(params["output_dir"], exist_ok=True)
    output = os.path.join(params["output_dir"], "embedding.json")
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False)
    return {"outputs": {"embedding": {"path": output, "format": "json", "props": props}}}


def invoke(params):
    if params["capability"] != CAPABILITY:
        raise LookupError(f"{PROVIDER} does not implement {params['capability']}")
    return embed(params)


def main():
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json.loads(line)
        reply = {"jsonrpc": "2.0", "id": request.get("id")}
        method = request.get("method")
        try:
            if method == "describe":
                reply["result"] = {"provider": PROVIDER, "upstream_version": UPSTREAM_VERSION,
                                   "bindings": [CAPABILITY]}
            elif method == "invoke":
                reply["result"] = invoke(request.get("params") or {})
            elif method == "shutdown":
                reply["result"] = {"ok": True}
            else:
                raise ValueError(f"unknown method: {method}")
        except Exception as exc:
            fix = "shorten the phrase" if "too long" in str(exc) else "check the input image and provider installation"
            reply["error"] = {"code": -32000, "message": str(exc),
                              "data": {"code": "siglip2.failed", "message": str(exc), "fix": fix}}
        sys.stdout.write(json.dumps(reply) + "\n")
        sys.stdout.flush()
        if method == "shutdown":
            return


if __name__ == "__main__":
    main()
