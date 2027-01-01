"""Offline, deterministic model-specific AI prompt designer for design.prompt.compose.

Every per-model rule is sourced from official provider documentation or ImagineArt's
official model API repositories and Help Center. When a provider does not publish a
specific limit, this module states that explicitly rather than inventing one.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

# Canonical model specs: all rules traced to official documentation URLs.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "kling-4.0": {
        "canonical_id": "kling-4.0",
        "api_model_id": "kling-4.0-frames",
        "display_name": "Kling 4.0 (Image-to-Video)",
        "kind": "video",
        "mode": "image-to-video",
        "aliases": ("kling", "kling-4", "kling-4.0-frames", "kling4", "kling-v4"),
        "max_chars": 2000,
        "max_chars_documented": True,
        "supports_negative_prompt": False,
        "supports_audio": True,
        "duration_min": 3,
        "duration_max": 30,
        "duration_default": 5,
        "duration_type": "string",
        "resolutions": ("720p", "1080p"),
        "resolution_default": "720p",
        "aspect_ratios": ("16:9", "9:16", "1:1", "4:3", "3:4"),
        "aspect_ratio_follows_start_image": True,
        "formula": "Action + physics -> single camera move -> Sound: what you hear (start image carries subject, place, and light).",
        "sources": [
            "https://github.com/imagine-art/kling-4-api",
            "https://docs.imagine.art/ai-models/video-models",
        ],
    },
    "kling-3.0-pro": {
        "canonical_id": "kling-3.0-pro",
        "api_model_id": "kling-3.0-pro-frames",
        "display_name": "Kling 3.0 Pro (Multi-Shot 60 FPS Video)",
        "kind": "video",
        "mode": "image-to-video",
        "aliases": ("kling-3", "kling-3.0", "kling-3.0-pro-frames"),
        "max_chars": 2000,
        "max_chars_documented": False,
        "supports_negative_prompt": False,
        "supports_audio": True,
        "duration_min": 3,
        "duration_max": 15,
        "duration_default": 5,
        "duration_type": "string",
        "resolutions": ("1080p",),
        "resolution_default": "1080p",
        "resolution_fixed": True,
        "aspect_ratios": ("16:9", "9:16", "1:1", "4:3", "3:4"),
        "aspect_ratio_follows_start_image": True,
        "formula": "Action & physics -> up to 6 planned shots -> single camera move per shot -> Sound: native dialogue and audio.",
        "sources": [
            "https://docs.imagine.art/ai-models/video-models",
            "https://github.com/imagine-art/imagine-js",
        ],
    },
    "seedance-2.5": {
        "canonical_id": "seedance-2.5",
        "api_model_id": "seedance-2.5-frames",
        "display_name": "Seedance 2.5 (Multi-Shot Image-to-Video)",
        "kind": "video",
        "mode": "image-to-video",
        "aliases": ("seedance", "seedance-2.5-frames", "seedance2.5"),
        "max_chars": 2000,
        "max_chars_documented": True,
        "supports_negative_prompt": False,
        "supports_audio": True,
        "duration_min": 4,
        "duration_max": 30,
        "duration_default": 5,
        "duration_type": "integer",
        "resolutions": ("480P", "720P", "1080P"),
        "resolution_default": "720P",
        "aspect_ratios": ("16:9", "9:16", "1:1", "4:3", "3:4"),
        "aspect_ratio_follows_start_image": True,
        "formula": "Visual rule first -> numbered timed shots Shot 1 (0-Ns) -> Sound: rule tied to cuts.",
        "sources": [
            "https://github.com/imagine-art/seedance-2.5-api",
            "https://docs.imagine.art/ai-models/video-models",
        ],
    },
    "minimax-hailuo-h3": {
        "canonical_id": "minimax-hailuo-h3",
        "api_model_id": "minimax-h3-frames",
        "display_name": "MiniMax Hailuo H3 / H3 Max (Stereo Image-to-Video)",
        "kind": "video",
        "mode": "image-to-video",
        "aliases": (
            "minimax-h3", "minimax-h3-frames", "minimax-hailuo-h3-max",
            "minimax", "hailuo", "hailuo-h3", "hailuo-3",
        ),
        "max_chars": 2000,
        "max_chars_documented": True,
        "supports_negative_prompt": False,
        "supports_audio": True,
        "duration_min": 5,
        "duration_max": 15,
        "duration_default": 5,
        "duration_type": "integer",
        "resolutions": ("480P", "768P"),
        "resolution_default": "768P",
        "aspect_ratios": ("16:9", "9:16", "1:1", "4:3", "3:4"),
        "aspect_ratio_follows_start_image": True,
        "formula": "Subject + action -> camera move + static elements that stay still -> Sound: with stereo left/right placement.",
        "sources": [
            "https://github.com/imagine-art/minimax-h3-api",
            "https://docs.imagine.art/ai-models/video-models",
        ],
    },
    "magi-2": {
        "canonical_id": "magi-2",
        "api_model_id": "magi-2.0-frames",
        "display_name": "Magi 2 (Long Single-Take Image-to-Video)",
        "kind": "video",
        "mode": "image-to-video",
        "aliases": ("magi", "magi-2.0", "magi-2.0-frames", "magi2"),
        "max_chars": 2000,
        "max_chars_documented": True,
        "supports_negative_prompt": False,
        "supports_audio": True,
        "duration_min": 4,
        "duration_max": 30,
        "duration_default": 10,
        "duration_type": "string",
        "resolutions": ("1080p",),
        "resolution_default": "1080p",
        "resolution_fixed": True,
        "aspect_ratios": ("16:9", "9:16", "1:1", "4:3", "3:4"),
        "aspect_ratio_follows_start_image": True,
        "formula": "One continuous take -> chronological progression, camera move, and what changes -> Sound: what you hear.",
        "sources": [
            "https://github.com/imagine-art/magi-2-api",
        ],
    },
    "google-veo-3.1": {
        "canonical_id": "google-veo-3.1",
        "api_model_id": "google-veo-3.1",
        "display_name": "Google Veo 3.1 (Video Generation)",
        "kind": "video",
        "mode": "text-to-video",
        "aliases": ("veo", "veo-3.1", "veo-3", "veo-2", "google-veo", "google-veo-3.1-fast", "google-veo-3.1-lite"),
        "max_chars": 2000,
        "max_chars_documented": False,
        "supports_negative_prompt": True,
        "supports_audio": True,
        "duration_min": 4,
        "duration_max": 8,
        "duration_default": 5,
        "duration_type": "integer",
        "resolutions": ("720p", "1080p", "4K"),
        "resolution_default": "1080p",
        "aspect_ratios": ("16:9", "9:16"),
        "aspect_ratio_follows_start_image": False,
        "formula": "Subject + Action + Scene/Context + Camera angle & movement + Visual style & Lighting/Mood + Audio; separate noun-only negative_prompt.",
        "sources": [
            "https://cloud.google.com/vertex-ai/generative-ai/docs/video/video-gen-prompt-guide",
            "https://docs.imagine.art/ai-models/video-models",
        ],
    },
    "flux-3": {
        "canonical_id": "flux-3",
        "api_model_id": "flux-3",
        "display_name": "Flux 3 / Flux 3.1 / FLUX.2 (Black Forest Labs Image Generation)",
        "kind": "image",
        "mode": "text-to-image",
        "aliases": ("flux", "flux-2", "flux-3.1", "flux-2-pro", "flux-2-max", "flux-pro", "flux-max", "flux-klein"),
        "max_chars": 2000,
        "max_chars_documented": False,
        "ideal_words_min": 10,
        "ideal_words_max": 80,
        "long_words_warn": 120,
        "supports_negative_prompt": False,
        "supports_audio": False,
        "resolutions": ("1K", "2K", "4K"),
        "resolution_default": "2K",
        "aspect_ratios": (
            "1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9", "9:21",
            "5:4", "4:5", "2:1", "1:2", "16:10",
        ),
        "formula": "Front-loaded word order: Main subject -> Key action -> Critical style -> Essential context & lighting -> Secondary details (no negative prompts; positive visual framing only).",
        "sources": [
            "https://docs.bfl.ai/guides/prompting_summary",
            "https://docs.bfl.ai/guides/prompting_guide_flux2",
            "https://docs.bfl.ai/guides/prompting_guide_t2i_negative",
            "https://docs.imagine.art/ai-models/image-models",
        ],
    },
    "imagineart-2.0": {
        "canonical_id": "imagineart-2.0",
        "api_model_id": "imagineart-2.0",
        "display_name": "ImagineArt 2.0 (Image Generation)",
        "kind": "image",
        "mode": "text-to-image",
        "aliases": ("imagineart", "imagineart-2", "imagine-2.0", "imagineart-1.5"),
        "max_chars": 2000,
        "max_chars_documented": False,
        "supports_negative_prompt": False,
        "supports_audio": False,
        "resolutions": ("1K", "2K", "4K"),
        "resolution_default": "2K",
        "aspect_ratios": ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9"),
        "formula": "Natural-language scene: Subject + Action/Pose + Setting + Style + Lighting & Composition; tag references with @Image1, @Image2.",
        "sources": [
            "https://docs.imagine.art/ai-models/image-models",
            "https://docs.imagine.art/image-tools/image-prompt",
            "https://github.com/imagine-art/imagine-js",
        ],
    },
    "seedream-5.5": {
        "canonical_id": "seedream-5.5",
        "api_model_id": "seedream-v5.5",
        "display_name": "Seedream 5.5 (Photorealistic Image & Start-Frame Generation)",
        "kind": "image",
        "mode": "text-to-image",
        "aliases": ("seedream", "seedream-v5.5", "seedream5.5", "seedream-v5-pro"),
        "max_chars": 2000,
        "max_chars_documented": False,
        "supports_negative_prompt": False,
        "supports_audio": False,
        "resolutions": ("1K", "2K"),
        "resolution_default": "2K",
        "aspect_ratios": ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3"),
        "formula": "Medium/lens framing + detailed Subject + Setting + Lighting + real surface texture and clean-frame notes.",
        "sources": [
            "https://docs.imagine.art/ai-models/image-models",
            "https://github.com/imagine-art/imagine-js",
            "https://github.com/imagine-art/kling-4-api",
        ],
    },
    "generic": {
        "canonical_id": "generic",
        "api_model_id": "generic",
        "display_name": "Generic AI Image/Video Prompt (Model-Agnostic Fallback)",
        "kind": "generic",
        "mode": "generic",
        "aliases": ("auto", "default"),
        "max_chars": 2000,
        "max_chars_documented": False,
        "supports_negative_prompt": True,
        "supports_audio": True,
        "resolutions": (),
        "resolution_default": "",
        "aspect_ratios": ("1:1", "16:9", "9:16", "4:3", "3:4", "3:2", "2:3", "21:9"),
        "formula": "Subject + Action + Setting + Camera + Style + Lighting (+ optional Audio and Negative list).",
        "sources": [],
    },
}

_ALIAS_MAP: dict[str, str] = {}
for _cid, _spec in MODEL_SPECS.items():
    _ALIAS_MAP[_cid.lower()] = _cid
    for _alias in _spec["aliases"]:
        _ALIAS_MAP[_alias.lower()] = _cid

SUPPORTED_MODELS: tuple[str, ...] = tuple(sorted(MODEL_SPECS.keys()))

# Documented Black Forest Labs positive-framing replacements
# Source: https://docs.bfl.ai/guides/prompting_guide_t2i_negative
_FLUX_POSITIVE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("no people", "empty, solitary scene"),
    ("without people", "empty, solitary scene"),
    ("no crowds", "empty spaces with peaceful solitude"),
    ("without crowds", "empty spaces with peaceful solitude"),
    ("no text", "clean unmarked surfaces"),
    ("without text", "clean unmarked surfaces"),
    ("no logos", "clean unbranded surfaces"),
    ("no watermarks", "clean unmarked frame"),
    ("no watermark", "clean unmarked frame"),
    ("no colors", "monochrome black and white"),
    ("no color", "monochrome black and white"),
    ("no modern elements", "traditional, period-accurate details"),
    ("not dark", "brightly lit"),
    ("not sad", "joyful and content"),
    ("not running", "standing still or walking peacefully"),
    ("no blur", "crisp, sharp focus"),
    ("no blurry", "crisp, sharp focus"),
    ("no glasses", "clear bare face with unobstructed eyes"),
    ("without glasses", "clear bare face with unobstructed eyes"),
)

_CAMERA_MOVE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("locked-off", r"\b(?:locked[- ]off|static|tripod|still camera)\b"),
    ("pan", r"\b(?:pan(?:ning|s)?\s+(?:left|right|across)|whip pan)\b"),
    ("tilt", r"\b(?:tilt(?:ing|s)?\s+(?:up|down))\b"),
    ("dolly", r"\b(?:dolly(?:\s+(?:in|out|left|right|back|forward))?|push(?:ing)?\s+in|pull(?:ing)?\s+(?:back|out))\b"),
    ("tracking", r"\b(?:track(?:ing)?|follow(?:ing)?|chas(?:ing|e)|orbit(?:ing)?|arc(?:ing)?)\b"),
    ("zoom", r"\b(?:zoom(?:ing|s)?\s+(?:in|out)|crash zoom)\b"),
    ("crane", r"\b(?:crane|jib|boom|drone|aerial\s+(?:rise|descend|pull))\b"),
    ("handheld", r"\b(?:handheld|steadicam)\b"),
)

_STRUCTURED_KEYS = {
    "subject": "subject",
    "idea": "subject",
    "action": "action",
    "motion": "action",
    "setting": "setting",
    "scene": "setting",
    "context": "setting",
    "camera": "camera",
    "lens": "camera",
    "style": "style",
    "aesthetic": "style",
    "lighting": "lighting",
    "light": "lighting",
    "mood": "lighting",
    "audio": "audio",
    "sound": "audio",
    "negative": "negative",
    "avoid": "negative",
    "keep_still": "keep_still",
    "static": "keep_still",
}


def resolve_model(raw_model: str) -> dict[str, Any]:
    """Resolve a model name or alias to its canonical spec, or raise ValueError."""
    key = (raw_model or "generic").strip().lower()
    if not key:
        key = "generic"
    canonical = _ALIAS_MAP.get(key)
    if canonical is None:
        supported = ", ".join(SUPPORTED_MODELS)
        raise ValueError(
            f"Unknown model {raw_model!r}. Supported models: {supported}."
        )
    return MODEL_SPECS[canonical]


def _read_text_file(path: str) -> str:
    """Read UTF-8, UTF-8-SIG, or UTF-16 text files cleanly."""
    with open(path, "rb") as f:
        raw = f.read()
    if not raw:
        return ""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = raw.decode("utf-16")
    elif raw.startswith(b"\xef\xbb\xbf"):
        text = raw.decode("utf-8-sig")
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("utf-16")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _clean_phrase(value: str) -> str:
    """Collapse whitespace and strip surrounding spaces."""
    return re.sub(r"\s+", " ", (value or "").strip())


def _split_fragment_ending(value: str) -> tuple[str, str]:
    """Separate trailing punctuation and whitespace from a text fragment."""
    text = _clean_phrase(value)
    end = len(text)
    while end > 0 and (text[end - 1].isspace() or text[end - 1] in ".!?,;:"):
        end -= 1
    return text[:end], text[end:]


def _fragment(value: str) -> str:
    """Strip all terminal punctuation so a fragment can precede another one."""
    return _split_fragment_ending(value)[0]


def _final_fragment(value: str) -> str:
    """Strip terminal punctuation, keeping a final question or exclamation mark."""
    body, ending = _split_fragment_ending(value)
    if not body:
        return ""
    if ending and all(ch in "!?" for ch in ending):
        return body + ending
    expressive = [ch for ch in ending if ch in "!?"]
    return body + expressive[-1] if expressive else body


def _join_fragments(*parts: str, separator: str = ", ") -> str:
    """Join non-empty fragments with a single separator between them."""
    cleaned = [part for part in parts if _fragment(part)]
    if not cleaned:
        return ""
    return separator.join([_fragment(part) for part in cleaned[:-1]] + [_final_fragment(cleaned[-1])])


def _ensure_sentence(text: str) -> str:
    text = _final_fragment(text)
    if not text:
        return ""
    if text[-1] not in ".!?":
        return text + "."
    return text


def _parse_idea(raw_text: str) -> dict[str, str]:
    """Parse plain prose or optional Key: value lines from the input Text file."""
    fields: dict[str, str] = {}
    free_lines: list[str] = []
    for line in raw_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = re.match(r"^([A-Za-z_ ]{2,20})\s*:\s*(.+)$", stripped)
        if match:
            k = match.group(1).strip().lower().replace(" ", "_")
            mapped = _STRUCTURED_KEYS.get(k)
            if mapped:
                val = _clean_phrase(match.group(2))
                if val:
                    fields[mapped] = _join_fragments(fields[mapped], val, separator="; ") if mapped in fields else val
                continue
        free_lines.append(stripped)
    if free_lines:
        joined = _clean_phrase(" ".join(free_lines))
        if "subject" in fields:
            fields["subject"] = _join_fragments(fields["subject"], joined, separator=". ")
        else:
            fields["subject"] = joined
    return fields


def _sanitize_veo_negative(raw_negative: str) -> tuple[str, list[str]]:
    """Apply Google Cloud Veo rule: noun-only negative prompt without 'no'/'don't'."""
    warnings: list[str] = []
    items = [item.strip() for item in re.split(r"[,;\n]+", raw_negative) if item.strip()]
    cleaned: list[str] = []
    stripped_instructive = False
    instructive_re = re.compile(
        r"^(?:do\s+not\s+(?:show|include|add|generate|have)\s+|"
        r"don['’]t\s+(?:show|include|add|generate|have)\s+|"
        r"do\s+not\s+|don['’]t\s+|avoid\s+|without\s+|no\s+)",
        re.IGNORECASE,
    )
    for item in items:
        new_item = _fragment(instructive_re.sub("", item).strip(" ."))
        if new_item.lower() != _fragment(item.strip(" .")).lower():
            stripped_instructive = True
        if new_item:
            cleaned.append(new_item)
    if stripped_instructive:
        warnings.append(
            "Veo negative_prompt should list unwanted elements as nouns without instructive words "
            "like 'no' or 'don't' (Google Cloud Veo prompt guide); instructive prefixes were stripped."
        )
    return ", ".join(cleaned), warnings


def _reframe_flux_negative(raw_negative: str) -> tuple[list[str], list[str]]:
    """Convert negative items to positive framing per Black Forest Labs FLUX guide."""
    warnings: list[str] = []
    positives: list[str] = []
    unmapped: list[str] = []
    items = [item.strip() for item in re.split(r"[,;\n]+", raw_negative) if item.strip()]
    bare_map = {
        "text": "clean unmarked surfaces",
        "logos": "clean unbranded surfaces",
        "logo": "clean unbranded surfaces",
        "watermark": "clean unmarked frame",
        "watermarks": "clean unmarked frame",
        "blur": "crisp, sharp focus",
        "blurry": "crisp, sharp focus",
        "people": "empty, solitary scene",
        "crowds": "empty spaces with peaceful solitude",
        "glasses": "clear bare face with unobstructed eyes",
    }
    for item in items:
        low = _fragment(item.lower().strip(" ."))
        matched = None
        for neg_key, pos_val in _FLUX_POSITIVE_REPLACEMENTS:
            if low == neg_key or low == f"no {neg_key}":
                matched = pos_val
                break
        if matched is None:
            matched = bare_map.get(low)
        if matched:
            if matched not in positives:
                positives.append(matched)
        else:
            unmapped.append(item)
    if positives:
        warnings.append(
            "FLUX does not support negative prompts (Black Forest Labs guide); "
            f"reframed negative terms into positive visual descriptions: {', '.join(positives)}."
        )
    if unmapped:
        warnings.append(
            "FLUX does not support negative prompts and ignores or backfires on negation; "
            f"omitted unmapped negative terms ({', '.join(unmapped)}). Describe what you want to see instead."
        )
    return positives, warnings


def _detect_camera_moves(camera_text: str) -> list[str]:
    found: list[str] = []
    for name, pattern in _CAMERA_MOVE_PATTERNS:
        if re.search(pattern, camera_text, re.IGNORECASE):
            found.append(name)
    return found


def _truncate_to_limit(prompt: str, max_chars: int) -> tuple[str, bool, int]:
    """Deterministically truncate prompt to <= max_chars on a clean boundary."""
    original_len = len(prompt)
    if original_len <= max_chars:
        return prompt, False, original_len
    if max_chars <= 3:
        return prompt[:max_chars], True, original_len
    window = prompt[: max_chars - 1]
    min_sentence_cut = int(max_chars * 0.7)
    last_period = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if last_period >= min_sentence_cut:
        return window[: last_period + 1].rstrip(), True, original_len
    budget = max_chars - 1
    cut = prompt[:budget]
    last_space = cut.rfind(" ")
    if last_space > int(max_chars * 0.5):
        cut = cut[:last_space].rstrip(" ,;:-")
    return (cut + "…")[:max_chars], True, original_len


def _normalize_resolution(requested: str, spec: dict[str, Any], warnings: list[str]) -> str:
    allowed = spec.get("resolutions") or ()
    default_res = spec.get("resolution_default", "")
    req = _clean_phrase(requested)
    if not req:
        return default_res
    if spec.get("resolution_fixed"):
        if req.lower() != default_res.lower():
            warnings.append(
                f"{spec['display_name']} outputs fixed {default_res} (no resolution input parameter); "
                f"ignoring requested resolution {req!r}."
            )
        return default_res
    if not allowed:
        return req
    for cand in allowed:
        if cand.lower() == req.lower():
            return cand
    warnings.append(
        f"Resolution {req!r} is not in {spec['canonical_id']}'s documented options "
        f"({', '.join(allowed)}); using default {default_res!r}."
    )
    return default_res


def _normalize_duration(requested: int, spec: dict[str, Any], warnings: list[str]) -> tuple[int, Any]:
    d_min = spec["duration_min"]
    d_max = spec["duration_max"]
    d_def = spec["duration_default"]
    if requested <= 0:
        dur = d_def
    elif requested < d_min:
        warnings.append(
            f"Requested duration {requested}s is below {spec['canonical_id']}'s documented minimum "
            f"({d_min}s); clamped to {d_min}s."
        )
        dur = d_min
    elif requested > d_max:
        warnings.append(
            f"Requested duration {requested}s exceeds {spec['canonical_id']}'s documented maximum "
            f"({d_max}s); clamped to {d_max}s."
        )
        dur = d_max
    else:
        dur = requested
    api_val: Any = str(dur) if spec.get("duration_type") == "string" else int(dur)
    return dur, api_val


def _normalize_aspect_ratio(requested: str, spec: dict[str, Any], warnings: list[str]) -> str:
    req = _clean_phrase(requested)
    if not req:
        return ""
    if spec.get("aspect_ratio_follows_start_image"):
        warnings.append(
            f"{spec['canonical_id']} is image-to-video and follows the start image's aspect ratio; "
            f"generate your start frame at {req} before animating."
        )
        return req
    allowed = spec.get("aspect_ratios") or ()
    if allowed and req not in allowed:
        warnings.append(
            f"Aspect ratio {req!r} is outside {spec['canonical_id']}'s documented presets "
            f"({', '.join(allowed)})."
        )
    return req


def _build_timed_shots(
    subject: str,
    action: str,
    camera: str,
    duration: int,
    shots: int,
) -> str:
    """Format numbered timed shot sequence: Shot 1 (0-3s): ..."""
    if shots <= 1:
        body = _join_fragments(subject, action, camera)
        return _ensure_sentence(body)
    parts: list[str] = []
    step = duration / shots
    for idx in range(shots):
        t0 = round(idx * step)
        t1 = duration if idx == shots - 1 else round((idx + 1) * step)
        if idx == 0:
            desc = _join_fragments(subject, action or "opening beat", camera)
        elif idx == shots - 1:
            desc = _join_fragments(f"closing beat resolving {action or subject}", camera)
        else:
            desc = f"continuation of {_fragment(action or subject)} from a closer angle"
        parts.append(f"Shot {idx + 1} ({t0}-{t1}s): {_ensure_sentence(desc)}")
    return " ".join(parts)


def compose_prompt(idea_path: str, settings: dict[str, Any], output_dir: str) -> dict[str, Any]:
    """Compose a model-specific prompt package and write both JSON and TXT outputs."""
    raw_text = _read_text_file(idea_path)
    if not raw_text.strip():
        raise ValueError("Input idea text file is empty; provide a scene idea or description.")

    s = settings or {}
    model_input = str(s.get("model", "generic"))
    spec = resolve_model(model_input)
    cid = spec["canonical_id"]

    parsed = _parse_idea(raw_text)
    subject = _clean_phrase(parsed.get("subject", ""))
    action = _clean_phrase(str(s.get("action", "")) or parsed.get("action", ""))
    setting = _clean_phrase(str(s.get("setting", "")) or parsed.get("setting", ""))
    camera = _clean_phrase(str(s.get("camera", "")) or parsed.get("camera", ""))
    style = _clean_phrase(str(s.get("style", "")) or parsed.get("style", ""))
    lighting = _clean_phrase(str(s.get("lighting", "")) or parsed.get("lighting", ""))
    audio = _clean_phrase(str(s.get("audio", "")) or parsed.get("audio", ""))
    negative = _clean_phrase(str(s.get("negative", "")) or parsed.get("negative", ""))
    keep_still = _clean_phrase(str(s.get("keep_still", "")) or parsed.get("keep_still", ""))
    aspect_ratio = _clean_phrase(str(s.get("aspect_ratio", "")))
    duration_req = int(s.get("duration", 0) or 0)
    resolution_req = _clean_phrase(str(s.get("resolution", "")))
    shots = max(1, min(6, int(s.get("shots", 1) or 1)))
    reference_count = max(0, min(9, int(s.get("reference_count", 0) or 0)))

    if not subject:
        raise ValueError("Input idea has no subject or scene description.")

    # Optional fragments that contain only punctuation contribute nothing.
    action, setting, camera, style, lighting, audio, keep_still = (
        value if _fragment(value) else ""
        for value in (action, setting, camera, style, lighting, audio, keep_still)
    )

    warnings: list[str] = []
    rules_applied: list[str] = []
    negative_prompt: str | None = None
    recommended_params: dict[str, Any] = {"model": spec["api_model_id"]}

    if spec["kind"] == "video":
        dur_int, dur_api = _normalize_duration(duration_req, spec, warnings)
        recommended_params["duration"] = dur_api
        recommended_params["duration_seconds"] = dur_int
        res_norm = _normalize_resolution(resolution_req, spec, warnings)
        if not spec.get("resolution_fixed"):
            recommended_params["resolution"] = res_norm
        else:
            recommended_params["output_resolution"] = res_norm
    elif spec["kind"] == "image":
        if duration_req > 0:
            warnings.append(f"{cid} is an image model; ignoring video duration ({duration_req}s).")
        if audio:
            warnings.append(f"{cid} is an image model; ignoring audio description.")
        if shots > 1:
            warnings.append(f"{cid} is an image model; ignoring multi-shot setting (shots={shots}).")
        res_norm = _normalize_resolution(resolution_req, spec, warnings)
        if res_norm:
            recommended_params["resolution"] = res_norm
    else:
        if duration_req > 0:
            recommended_params["duration_seconds"] = duration_req
        if resolution_req:
            recommended_params["resolution"] = resolution_req

    ar_norm = _normalize_aspect_ratio(aspect_ratio, spec, warnings)
    if ar_norm:
        recommended_params["aspect_ratio"] = ar_norm

    ref_prefix = ""
    if reference_count > 0:
        if cid == "imagineart-2.0":
            tags = ", ".join(f"@Image{i}" for i in range(1, reference_count + 1))
            ref_prefix = f"Using {tags} as visual reference: "
            rules_applied.append(f"Tagged {reference_count} reference image(s) with @ImageN syntax (ImagineArt Image Prompt guide).")
        elif cid == "flux-3":
            tags = ", ".join(f"image {i}" for i in range(1, reference_count + 1))
            ref_prefix = f"Referencing {tags}: "
            rules_applied.append(f"Referenced {reference_count} input image(s) by position ('image 1', ...) per Black Forest Labs FLUX guide.")
        else:
            ref_prefix = f"Using {reference_count} reference image(s): "

    sections: list[str] = []

    if cid == "kling-4.0":
        rules_applied.append("Kling 4.0 formula: lead with action and physics, single camera move, Sound: line.")
        if action:
            sections.append(_ensure_sentence(_join_fragments(subject, action)))
        else:
            sections.append(_ensure_sentence(subject))
        if setting:
            sections.append(_ensure_sentence(f"Setting: {setting}"))
        if camera:
            moves = _detect_camera_moves(camera)
            if len(moves) > 1:
                warnings.append(
                    f"Kling 4.0 works best with one camera move per clip (kling-4-api prompt tips); "
                    f"detected multiple moves: {', '.join(moves)}."
                )
            sections.append(_ensure_sentence(camera))
        else:
            sections.append("Smooth single camera move.")
        style_light = _join_fragments(style, lighting)
        if style_light:
            sections.append(_ensure_sentence(style_light))
        if keep_still:
            sections.append(_ensure_sentence(f"{_fragment(keep_still)} stays still"))
        if audio:
            sections.append(_ensure_sentence(f"Sound: {audio}"))
        if negative:
            warnings.append(
                "Kling 4.0 on ImagineArt has no separate negative_prompt parameter; "
                "keep unwanted text, logos, or objects out of the start frame."
            )

    elif cid == "kling-3.0-pro":
        rules_applied.append("Kling 3.0 Pro formula: action & physics, up to 6 planned shots at 60 FPS / 1080p, native Sound:.")
        if setting or style or lighting:
            visual_rule = _join_fragments(style, lighting, setting)
            sections.append(_ensure_sentence(visual_rule))
        dur_int = recommended_params["duration_seconds"]
        if shots > 1:
            sections.append(_build_timed_shots(subject, action, camera, dur_int, shots))
        else:
            lead = _join_fragments(subject, action)
            sections.append(_ensure_sentence(lead))
            if camera:
                sections.append(_ensure_sentence(camera))
        if keep_still:
            sections.append(_ensure_sentence(f"{_fragment(keep_still)} stays still"))
        if audio:
            sections.append(_ensure_sentence(f"Sound: {audio}"))
        if negative:
            warnings.append(
                "Kling 3.0 Pro on ImagineArt has no separate negative_prompt parameter; "
                "keep unwanted elements out of the start frame."
            )

    elif cid == "seedance-2.5":
        rules_applied.append("Seedance 2.5 formula: visual rule first, numbered timed shots, Sound: tied to cuts, integer duration.")
        visual_rule = _join_fragments(style, lighting, setting)
        if visual_rule:
            sections.append(_ensure_sentence(f"Visual style: {visual_rule}"))
        dur_int = recommended_params["duration_seconds"]
        sections.append(_build_timed_shots(subject, action, camera, dur_int, shots))
        if keep_still:
            sections.append(_ensure_sentence(f"{_fragment(keep_still)} stays steady throughout"))
        if audio:
            sections.append(_ensure_sentence(f"Sound: {audio}"))
        if negative:
            warnings.append(
                "Seedance 2.5 on ImagineArt has no separate negative_prompt parameter; "
                "describe clean visual constraints positively in the visual rule."
            )

    elif cid == "minimax-hailuo-h3":
        rules_applied.append("MiniMax Hailuo H3 formula: subject + action, camera move + explicit static elements, stereo Sound: placement, integer duration.")
        lead = _join_fragments(subject, action)
        sections.append(_ensure_sentence(lead))
        if setting:
            sections.append(_ensure_sentence(setting))
        cam_static: list[str] = []
        if camera:
            cam_static.append(camera)
        if keep_still:
            cam_static.append(f"{_fragment(keep_still)} stays perfectly still")
        if cam_static:
            sections.append(_ensure_sentence(_join_fragments(*cam_static)))
        style_light = _join_fragments(style, lighting)
        if style_light:
            sections.append(_ensure_sentence(style_light))
        if audio:
            if not re.search(r"\b(left|right|center|centre|stereo|panning)\b", audio, re.IGNORECASE):
                warnings.append(
                    "MiniMax Hailuo H3 renders native stereo audio (minimax-h3-api prompt tips); "
                    "consider specifying left/right/center placement for key sounds."
                )
            sections.append(_ensure_sentence(f"Sound: {audio}"))
        if negative:
            warnings.append(
                "MiniMax Hailuo H3 on ImagineArt has no separate negative_prompt parameter; "
                "keep unwanted elements out of the start frame."
            )

    elif cid == "magi-2":
        rules_applied.append("Magi 2 formula: 'One continuous take', chronological progression, camera move, native Sound:, fixed 1080p.")
        lead_parts = ["One continuous take"]
        if camera:
            lead_parts.append(camera)
        sections.append(_ensure_sentence(_join_fragments(*lead_parts)))
        scene_parts = [p for p in (subject, action, setting) if p]
        sections.append(_ensure_sentence(_join_fragments(*scene_parts)))
        style_light = _join_fragments(style, lighting)
        if style_light:
            sections.append(_ensure_sentence(style_light))
        if keep_still:
            sections.append(_ensure_sentence(f"{_fragment(keep_still)} remains steady"))
        if audio:
            sections.append(_ensure_sentence(f"Sound: {audio}"))
        if negative:
            warnings.append(
                "Magi 2 on ImagineArt has no separate negative_prompt parameter; "
                "control exclusions through the start frame and positive scene wording."
            )

    elif cid == "google-veo-3.1":
        rules_applied.append("Google Veo 3.1 formula: Subject + Action + Scene/Context + Camera + Visual style & Lighting + Audio + noun-only negative_prompt.")
        main = _join_fragments(subject, action)
        sections.append(_ensure_sentence(main))
        if setting:
            sections.append(_ensure_sentence(f"Scene: {setting}"))
        if camera:
            sections.append(_ensure_sentence(f"Camera: {camera}"))
        style_light = _join_fragments(style, lighting)
        if style_light:
            sections.append(_ensure_sentence(style_light))
        if audio:
            sections.append(_ensure_sentence(f"Audio: {audio}"))
        if negative:
            neg_clean, neg_warns = _sanitize_veo_negative(negative)
            warnings.extend(neg_warns)
            if neg_clean:
                negative_prompt = neg_clean
                recommended_params["negative_prompt"] = neg_clean

    elif cid == "flux-3":
        rules_applied.append("FLUX formula: front-loaded Subject -> Action -> Style -> Context/Lighting; positive visual framing (no negative prompts).")
        ordered = [p for p in (f"{ref_prefix}{subject}" if ref_prefix else subject, action, style, setting, lighting, camera) if p]
        if negative:
            positives, flux_warns = _reframe_flux_negative(negative)
            warnings.extend(flux_warns)
            ordered.extend(positives)
        sections.append(_ensure_sentence(_join_fragments(*ordered)))

    elif cid == "imagineart-2.0":
        rules_applied.append("ImagineArt 2.0 natural-language scene structure with optional @ImageN reference tags.")
        lead = f"{ref_prefix}{subject}" if ref_prefix else subject
        parts = [p for p in (lead, action, setting) if p]
        sections.append(_ensure_sentence(_join_fragments(*parts)))
        finish = [p for p in (style, lighting, camera) if p]
        if finish:
            sections.append(_ensure_sentence(_join_fragments(*finish)))
        if negative:
            warnings.append(
                "ImagineArt 2.0's documented API input takes prompt and aspect_ratio without a separate "
                "negative_prompt field; describe desired clean visuals positively instead."
            )

    elif cid == "seedream-5.5":
        rules_applied.append("Seedream 5.5 photographic/start-frame structure: medium & lens framing + subject + setting + lighting.")
        framing = _join_fragments(style, camera)
        if framing:
            sections.append(_ensure_sentence(framing))
        body = _join_fragments(subject, action, setting)
        sections.append(_ensure_sentence(body))
        if lighting:
            sections.append(_ensure_sentence(lighting))
        if negative:
            warnings.append(
                "Seedream 5.5 on ImagineArt has no separate negative_prompt parameter; "
                "specify clean-frame details directly in the positive prompt."
            )

    else:
        rules_applied.append(
            "Generic model-agnostic fallback structure (no model-specific character or API parameter limits enforced)."
        )
        lead = f"{ref_prefix}{subject}" if ref_prefix else subject
        body = _join_fragments(lead, action, setting)
        sections.append(_ensure_sentence(body))
        details = _join_fragments(camera, style, lighting)
        if details:
            sections.append(_ensure_sentence(details))
        if audio:
            sections.append(_ensure_sentence(f"Sound: {audio}"))
        if negative:
            negative_prompt = negative
            recommended_params["negative_prompt"] = negative

    prompt_text = " ".join(part for part in sections if part).strip()

    max_chars = int(spec["max_chars"])
    prompt_text, truncated, original_chars = _truncate_to_limit(prompt_text, max_chars)
    if truncated:
        limit_kind = "documented" if spec["max_chars_documented"] else "conservative default"
        warnings.append(
            f"Composed prompt ({original_chars} chars) exceeded {cid}'s {limit_kind} limit of "
            f"{max_chars} characters and was truncated cleanly to {len(prompt_text)} characters."
        )

    word_count = len(prompt_text.split())
    if cid == "flux-3":
        if word_count < spec["ideal_words_min"]:
            warnings.append(
                f"FLUX prompt is short ({word_count} words); Black Forest Labs recommends "
                "10-30 words for quick concepts or 30-80 words for most projects."
            )
        elif word_count > spec["long_words_warn"]:
            warnings.append(
                f"FLUX prompt is long ({word_count} words); Black Forest Labs recommends "
                "30-80 words for most projects and keeping the most important elements first."
            )

    payload: dict[str, Any] = {
        "model": cid,
        "api_model_id": spec["api_model_id"],
        "display_name": spec["display_name"],
        "kind": spec["kind"],
        "mode": spec["mode"],
        "prompt": prompt_text,
        "negative_prompt": negative_prompt,
        "recommended_params": recommended_params,
        "char_count": len(prompt_text),
        "word_count": word_count,
        "max_chars": max_chars,
        "max_chars_documented": bool(spec["max_chars_documented"]),
        "truncated": truncated,
        "warnings": warnings,
        "rules_applied": rules_applied,
        "formula": spec["formula"],
        "sources": list(spec["sources"]),
        "supported_models": list(SUPPORTED_MODELS),
    }

    json_path = os.path.join(output_dir, "prompt.json")
    txt_path = os.path.join(output_dir, "prompt.txt")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
        f.write("\n")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(prompt_text + "\n")

    return {
        "result": {
            "path": json_path,
            "format": "json",
            "props": {
                "model": cid,
                "char_count": len(prompt_text),
                "word_count": word_count,
                "truncated": truncated,
                "warning_count": len(warnings),
            },
        },
        "prompt": {
            "path": txt_path,
            "format": "txt",
            "props": {
                "model": cid,
                "char_count": len(prompt_text),
                "word_count": word_count,
            },
        },
    }
