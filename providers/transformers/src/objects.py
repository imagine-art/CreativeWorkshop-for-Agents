"""Select objects in a picture with SAM 2.1: by a click, by a box, or by name.

SAM 2.1 only knows places. For names, OWLv2 first finds a box around every match.
"""
import os

import numpy as np
from PIL import Image, ImageOps

FINDER_FILES = "owlv2-base"
SELECTOR_FILES = "sam2.1-small"
LONGEST_PHRASE = 16         # the finder reads at most this many word pieces per name
SAME_THING = 0.5            # two boxes of one name that overlap more than this are one thing
SAME_BOX = 0.9              # two names on practically the same box: keep the better one
BOXES_AT_ONCE = 32
LARGEST_LOOK = 2048         # both models look at 960 to 1024 pixels; a big photo would only cost memory
_MODELS = {}


class Stop(Exception):
    """A problem the person can solve, with how to solve it."""

    def __init__(self, code, message, fix):
        super().__init__(message)
        self.code, self.fix = f"transformers.{code}", fix


def _load(kind, model_dir):
    if kind not in _MODELS:
        if not os.path.isfile(os.path.join(model_dir, "model.safetensors")):
            raise Stop("missing-model", f"the model files were not found in {model_dir}",
                       "run `bin/cw add transformers` while connected to the internet")
        from transformers import (Owlv2ForObjectDetection, Owlv2Processor, Sam2Model, Sam2Processor,
                                  logging)
        logging.set_verbosity_error()       # the selector's files also serve video, which it warns about
        processor, model = {"finder": (Owlv2Processor, Owlv2ForObjectDetection),
                            "selector": (Sam2Processor, Sam2Model)}[kind]
        _MODELS[kind] = (processor.from_pretrained(model_dir, local_files_only=True),
                         model.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval())
    return _MODELS[kind]


def open_picture(path):
    """The picture upright, as RGB on white, with its transparency and colour profile apart."""
    with Image.open(path) as opened:
        picture = ImageOps.exif_transpose(opened)
        picture.load()
    profile = picture.info.get("icc_profile") if picture.mode in ("RGB", "RGBA", "P") else None
    if picture.mode.startswith("I;16") or picture.mode == "I":
        samples, clear = np.asarray(picture), picture.info.get("transparency")
        picture = Image.fromarray((np.clip(samples, 0, 65535) / 257).astype(np.uint8))
        if clear is not None:       # one exact 16-bit shade; its neighbours can look the same in 8 bits
            picture.putalpha(Image.fromarray(np.where(samples == clear, 0, 255).astype(np.uint8)))
    alpha = None
    if picture.has_transparency_data:
        picture = picture.convert("RGBA")
        alpha = picture.getchannel("A")
        flat = Image.new("RGB", picture.size, "white")
        flat.paste(picture, mask=alpha)
        return flat, picture.convert("RGB"), alpha, profile
    picture = picture.convert("RGB")
    return picture, picture, alpha, profile


def names(text):
    found = list(dict.fromkeys(" ".join(name.split()) for name in text.replace("\n", ",").split(",")))
    found = [name for name in found if name]
    if not found:
        raise Stop("no-name", "there is nothing to look for",
                   "name one or more things in English, separated by commas, for example: red car, dog")
    return found


def _phrase(name):
    has_article = name.lower().startswith(("a ", "an ", "the "))
    return f"a photo of {name if has_article else 'a ' + name}"


def _overlap(box, others):
    """How much a box shares with each other box: 0 is nothing, 1 is all of it."""
    left, top = np.maximum(box[:2], others[:, :2]).T
    right, bottom = np.minimum(box[2:], others[:, 2:]).T
    shared = np.clip(right - left, 0, None) * np.clip(bottom - top, 0, None)
    area = np.prod(others[:, 2:] - others[:, :2], axis=1) + np.prod(box[2:] - box[:2])
    return shared / np.maximum(area - shared, 1e-9)


def _keep_each_once(scores, labels, boxes):
    kept = []
    for i in np.argsort(-scores, kind="stable"):
        if kept:
            shared = _overlap(boxes[i], boxes[kept])
            limit = np.where(labels[kept] == labels[i], SAME_THING, SAME_BOX)
            if (shared > limit).any():
                continue
        kept.append(int(i))
    return kept


def _smaller(picture):
    """The picture as the models get it, and how much smaller that is."""
    share = min(1, LARGEST_LOOK / max(picture.size))
    if share == 1:
        return picture, 1
    size = [max(1, round(side * share)) for side in picture.size]
    return picture.resize(size, Image.Resampling.LANCZOS, reducing_gap=3), share


def find(picture, wanted, confidence, files):
    """Everything that matches one of the names: (name, score, [left, top, right, bottom]), best first."""
    processor, model = _load("finder", os.path.join(files, FINDER_FILES))
    import torch

    phrases = [_phrase(name) for name in wanted]
    for name, phrase in zip(wanted, phrases):
        if len(processor.tokenizer(phrase)["input_ids"]) > LONGEST_PHRASE:
            raise Stop("long-name", f"{name!r} is too long to look for",
                       "use a few words, for example: man in a blue shirt")
    # Asking both ways and averaging finds more than either: "a photo of a dog" and "dog".
    inputs = processor(text=[phrases + wanted], images=_smaller(picture)[0], return_tensors="pt")
    with torch.inference_mode():
        outputs = model(**inputs)
    outputs.logits = (outputs.logits[..., :len(wanted)] + outputs.logits[..., len(wanted):]) / 2
    result = processor.post_process_grounded_object_detection(
        outputs=outputs, threshold=confidence, target_sizes=[(picture.height, picture.width)])[0]
    boxes = result["boxes"].numpy().astype(np.float64).reshape(-1, 4)
    boxes = np.clip(boxes, 0, [picture.width, picture.height] * 2)
    scores, labels = result["scores"].numpy(), result["labels"].numpy()
    real = ((boxes[:, 2:] - boxes[:, :2]) >= 1).all(axis=1)
    boxes, scores, labels = boxes[real], scores[real], labels[real]
    return [(wanted[labels[i]], float(scores[i]), boxes[i].tolist())
            for i in _keep_each_once(scores, labels, boxes)]


def read_points(text, size, setting):
    """x,y pairs as pixels. Numbers from 0 to 1 are shares of the picture."""
    try:
        points = [[float(value) for value in pair.split(",")] for pair in text.split()]
        if any(len(pair) != 2 for pair in points):
            raise ValueError
    except ValueError:
        raise Stop("bad-points", f"{setting} {text!r} is not a list of x,y pairs",
                   "write x,y with a space between pairs, for example: 0.4,0.5 0.6,0.5") from None
    width, height = size
    if all(0 <= value <= 1 for pair in points for value in pair):
        points = [[x * width, y * height] for x, y in points]
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in points):
        raise Stop("outside", f"{setting} {text!r} is outside the picture, which is {width}x{height}",
                   "use pixels inside the picture, or shares from 0 to 1")
    return points


def _select(picture, files, extent="auto", several_guesses=True, points=None, labels=None, boxes=None):
    """How strongly each pixel belongs to the selection; above zero is inside."""
    processor, model = _load("selector", os.path.join(files, SELECTOR_FILES))
    import torch

    small, share = _smaller(picture)
    prompt = {}
    if points:
        prompt["input_points"] = [[[[value * share for value in point] for point in points]]]
        prompt["input_labels"] = [[labels]]
    if boxes:
        prompt["input_boxes"] = [[[value * share for value in box] for box in boxes]]
    inputs = processor(images=small, return_tensors="pt", **prompt)
    inputs.pop("original_sizes")
    inputs.pop("reshaped_input_sizes", None)
    pixels = inputs.pop("pixel_values")
    best = None
    with torch.inference_mode():
        seen = model.get_image_embeddings(pixels)
        count = next(iter(inputs.values())).shape[1]
        for start in range(0, count, BOXES_AT_ONCE):
            part = {name: value[:, start:start + BOXES_AT_ONCE] for name, value in inputs.items()}
            outputs = model(image_embeddings=seen, multimask_output=several_guesses, **part)
            masks = outputs.pred_masks[0]                       # things, guesses, height, width
            areas = (masks > 0).sum((-1, -2))
            if extent == "part":
                guess = torch.where(areas > 0, areas, areas.max() + 1).argmin(1)
            elif extent == "whole":
                guess = areas.argmax(1)
            else:                                               # the guess it is surest of
                guess = outputs.iou_scores[0].argmax(1)
            masks = masks[torch.arange(len(guess)), guess]
            strongest = masks.amax(0)[None, None]
            best = strongest if best is None else torch.maximum(best, strongest)
        return processor.post_process_masks([best], [[picture.height, picture.width]], binarize=False)[0][0, 0].float().numpy()


def _shows_something(strength, alpha):
    """Whether any selected pixel can be seen. The models also find things in parts that are fully transparent."""
    chosen = strength > 0
    return bool((chosen if alpha is None else chosen & (np.asarray(alpha) > 0)).any())


def _save(opened, strength, settings, output_dir):
    _, colours, alpha, profile = opened
    if settings.get("invert"):
        strength = -strength
    mask = Image.fromarray(np.rint(np.clip(strength + 0.5, 0, 1) * 255).astype(np.uint8))
    if alpha is not None:       # what was already transparent stays out of the selection
        mask = Image.fromarray(np.rint(
            np.asarray(mask, np.float32) * np.asarray(alpha, np.float32) / 255).astype(np.uint8))
    output, keep = mask, {}
    if settings.get("result") == "cutout":
        output = colours.copy()
        output.putalpha(mask)
        keep = {"icc_profile": profile} if profile else {}
    path = os.path.join(output_dir, "image.png")
    output.save(path, format="PNG", **keep)
    return {"outputs": {"image": {"path": path, "format": "png", "props": {
        "width": output.width, "height": output.height, "mode": output.mode}}}}


def segment_prompt(source, settings, output_dir, files):
    opened = open_picture(source)
    picture = opened[0]
    points = read_points(settings["points"], picture.size, "points")
    left_out = read_points(settings["exclude"], picture.size, "exclude")
    corners = read_points(settings["box"], picture.size, "box")
    if corners and len(corners) != 2:
        raise Stop("bad-box", f"box {settings['box']!r} does not have two corners",
                   "give two opposite corners, for example: 0.2,0.1 0.6,0.9")
    if not points and not corners:
        points = [[picture.width / 2, picture.height / 2]]
    box = None
    if corners:
        (x1, y1), (x2, y2) = corners
        box = [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]
        if box[2] - box[0] < 1 or box[3] - box[1] < 1:
            raise Stop("bad-box", f"box {settings['box']!r} has no size", "give two opposite corners")
    # Several clicks say exactly what is meant. One click or a box can mean a part or the whole.
    exact = len(points) + len(left_out) > 1 and not corners and settings["extent"] == "auto"
    strength = _select(picture, files, settings["extent"], several_guesses=not exact,
                       points=points + left_out, labels=[1] * len(points) + [0] * len(left_out),
                       boxes=[box] if box else None)
    if not _shows_something(strength, opened[2]):
        raise Stop("nothing-selected", "nothing was found at that place",
                   "click nearer to the middle of the object, or draw a box around it")
    return _save(opened, strength, settings, output_dir)


def segment_text(source, settings, output_dir, files):
    opened = open_picture(source)
    wanted = names(settings["objects"])
    found = find(opened[0], wanted, settings["confidence"], files)
    if not found:
        raise Stop("not-found", f"the picture does not seem to have: {', '.join(wanted)}",
                   "use a simpler name or lower the confidence, or select it by its place with "
                   "image.segment.prompt")
    strength = _select(opened[0], files, boxes=[box for _, _, box in found])
    if not _shows_something(strength, opened[2]):
        raise Stop("nothing-selected", f"the picture seems to have {', '.join(dict.fromkeys(name for name, _, _ in found))}, "
                   "but nothing could be cut out there",
                   "select it by its place with image.segment.prompt, or use a larger picture")
    return _save(opened, strength, settings, output_dir)
