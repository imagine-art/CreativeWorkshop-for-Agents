"""Translate captions by whole sentences, also when a sentence runs over several of them."""
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import language
from captions import TAG, File
from layout import CLOSING, SENTENCE, bare, share_out, width, wrap
from stop import Stop

BATCH = 150                         # texts for one run of the engine; always the same, so that results are too
PAUSE = 2.0                         # seconds of silence that end a sentence without a full stop
DASH = re.compile(r"\s*(?:<[^<>]*>)*\s*([-‐‑–—])\s*(?=\S)")
NOISE = re.compile(r"[♪♫#\s]+")
SHORT = re.compile(r"(?:^|[\s(])(?:Mr|Mrs|Ms|Dr|St|Sr|Jr|Prof|vs|etc|No|[A-ZÀ-Þ]|e\.g|i\.e|z\.B|p\.ej)\.$")
JOINED = ("ja", "zh")               # written without spaces


class Unit:
    """Text that is translated together, and the captions it came from with their share of it."""

    def __init__(self, text, captions):
        self.text, self.captions, self.result = text, captions, ""


def files_dir():
    folder = os.environ.get("CW_FILES_DIR") or os.path.join(sys.prefix, "files")
    if not os.path.isfile(os.path.join(folder, "engine", "bergamot-translator-worker.wasm")):
        raise Stop("provider.missing-model", "the translation models are not downloaded yet", "run: bin/cw add bergamot")
    return folder


def _node():
    import nodejs_wheel
    root = os.path.dirname(nodejs_wheel.__file__)
    return os.path.join(root, "node.exe") if os.name == "nt" else os.path.join(root, "bin", "node")


def _engine(texts, route):
    run = subprocess.run([_node(), os.path.join(os.path.dirname(os.path.abspath(__file__)), "translate.js"), files_dir(), route],
                         input=json.dumps(texts).encode(), capture_output=True)
    try:
        found = json.loads(run.stdout)
    except ValueError:
        found = []
    if run.returncode or len(found) != len(texts):
        raise RuntimeError("the translation engine stopped: " + run.stderr.decode("utf-8", "replace").strip()[-400:])
    return found


def translate(texts, source, target):
    """The same texts in the other language. Languages that have no model together go through English."""
    pairs = [f"{source}-{target}"] if "en" in (source, target) else [f"{source}-en", f"en-{target}"]
    unique = list(dict.fromkeys(texts))
    batches = [unique[i:i + BATCH] for i in range(0, len(unique), BATCH)]
    with ThreadPoolExecutor(max(1, min(4, (os.cpu_count() or 2) // 2))) as pool:
        done = [text for batch in pool.map(lambda batch: _engine(batch, ",".join(pairs)), batches) for text in batch]
    found = dict(zip(unique, done))
    return [found[text] for text in texts]


# ---------------------------------------------------------------- tags

def number_tags(text):
    """Tags as <b id="n">, which the engine moves along with their words, and the list of the real ones. None if they do not match up."""
    real, opened, out = [], [], []
    for part in re.split(f"({TAG.pattern})", text):
        if not TAG.fullmatch(part):
            out.append(part)
        elif part.startswith("</"):
            if not opened or re.match(r"</?([a-zA-Z]+)", real[opened[-1]])[1].lower() != part[2:-1].strip().lower():
                return None
            opened.pop()
            out.append("</b>")
        else:
            opened.append(len(real))
            real.append(part)
            out.append(f'<b id="{len(real) - 1}">')
    return None if opened else ("".join(out), real)


def real_tags(text, real):
    """The real tags again. One that lost its word takes the next."""
    text = re.sub(r'(<b id="\d+">)\s*(</b>)(\s*)([^\s<>]+)', r"\3\1\4\2", text)
    text = re.sub(r'<b id="\d+">\s*</b>', "", text)
    out, opened = [], []
    for part in re.split(r'(<b id="\d+">|</b>)', text):
        if part == "</b>":
            if opened:
                out.append(f"</{re.match(r'<([a-zA-Z]+)', opened.pop())[1]}>")
        elif part.startswith('<b id="'):
            opened.append(real[int(part[7:-2])])
            out.append(opened[-1])
        else:
            out.append(part)
    return "".join(out)


def whole_tags(text):
    """(tags around the whole text, the text inside, closing tags)"""
    before, after = "", ""
    while True:
        found = re.fullmatch(r"\s*(<([a-zA-Z]+)[^<>]*>)(.*)(</\2>)\s*", text, re.S | re.I)
        if not found or re.search(rf"</?{found[2]}\b", found[3], re.I):
            voice = re.match(r"\s*<v[ .][^<>]*>", text)             # <v Name> needs no closing tag
            if voice and not before and "</v" not in text:
                return voice[0].strip(), text[voice.end():], after
            return before, text, after
        before, text, after = before + found[1], found[3], found[4] + after


# ---------------------------------------------------------------- sentences

def sentences(text, joined):
    """(start, end) of every sentence, without breaking after Mr. or 3.5."""
    marks = re.escape("".join(SENTENCE))
    out, start = [], 0
    for found in re.finditer(rf"[{marks}]+(?:[{re.escape(CLOSING)}]|</[^<>]*>)*(\s+|$)" + (r"|[。！？]+[」』）】]*" if joined else ""), text):
        end = found.end()
        after = bare(text[end:]).lstrip()
        if SHORT.search(bare(text[start:found.start() + 1])) or after[:1].islower():
            continue
        out.append((start, end))
        start = end
    if text[start:].strip():
        out.append((start, len(text)))
    return out


def has_words(text):
    return any(char.isalpha() for char in bare(text))


def units_of(cues, joined):
    """What to translate. Every caption gets a list of (before, units and their part, after), one for each speaker."""
    units, plan = [], [[] for _ in cues]
    group = []

    def finish():
        if not group:
            return
        text, starts = "", []
        for _, _, words, _ in group:
            text += (" " if text and not joined else "") + words
            starts.append(len(text))                        # where the part of each caption ends
        for start, end in sentences(text, joined):
            shares, at = [], start
            for n, stop in enumerate(starts):
                if at < min(stop, end):
                    room = width(text[at:min(stop, end)].strip())
                    if room:
                        shares.append((n, room))
                    at = min(stop, end)
            unit = Unit(balance(text, start, end), [group[n][0] for n, _ in shares])
            unit.shares = [room for _, room in shares]
            units.append(unit)
            for part, (n, _) in enumerate(shares):
                group[n][3].append((unit, part))
        group.clear()

    last = None
    for i, cue in enumerate(cues):
        talk = [DASH.match(line) for line in cue.lines]
        lines = cue.lines if len(cue.lines) > 1 and sum(map(bool, talk)) > 1 else [("" if joined else " ").join(cue.lines)]
        if len(lines) > 1:                                  # a new line without a dash goes on with the speaker before
            speakers = []
            for line, dash in zip(cue.lines, talk):
                if dash or not speakers:
                    speakers.append(line)
                else:
                    speakers[-1] += ("" if joined else " ") + line
            lines = speakers
        for line in lines:
            before, words, after = whole_tags(line)
            edge = NOISE.match(words)
            lead, words = (edge[0], words[edge.end():]) if edge else ("", words)
            edge = re.search(r"[♪♫#\s]+$", words)
            tail, words = (edge[0], words[:edge.start()]) if edge else ("", words)
            dash = DASH.match(words) if len(lines) > 1 or not lead else None
            if dash:
                lead, words = lead + dash[1] + " ", words[dash.end():]
            parts = []
            plan[i].append((before + lead, parts, tail + after))
            if not has_words(words):
                finish()
                parts.append((words, 0))
                last = None
                continue
            key = (before, cue.style, lead.strip(), len(lines) > 1)
            ended = last is None or bare(last[2]).rstrip().rstrip(CLOSING).endswith(SENTENCE) or bare(last[2]).rstrip().endswith((")", "]"))
            if (last is None or ended or last[1] != key or len(lines) > 1 or lead.strip() or words.lstrip().startswith(("[", "("))
                    or not -0.1 <= cue.start - last[0].end <= PAUSE or len(group) >= 8):
                finish()
            group.append((i, before, words.strip(), parts))
            last = cue, key, words
    finish()
    return units, plan


def balance(text, start, end):
    """A piece of the text, with the tags that are open around it."""
    opened = []
    for tag in TAG.findall(text[:start]):
        if tag.startswith("</"):
            opened and opened.pop()
        else:
            opened.append(tag)
    piece, closing = "".join(opened) + text[start:end].strip(), list(opened)
    for tag in TAG.findall(text[start:end]):
        if tag.startswith("</"):
            closing and closing.pop()
        else:
            closing.append(tag)
    return piece + "".join(f"</{re.match(r'<([a-zA-Z]+)', tag)[1]}>" for tag in reversed(closing))


def _digits(text):
    return sorted(str(int(found)) for found in re.findall(r"\d+", bare(text)))


def run(path, source, target, longest, out_dir):
    file = File(path)
    everything = "\n".join(line for cue in file.cues for line in cue.lines)
    found = source
    if source == "auto":
        found = language.guess(everything)
        if not found:
            raise Stop("language.unclear", "it is not clear which language these subtitles are in", "say it with from, such as from: es. Languages: " + ", ".join(language.NAMES))
    if found == target:
        raise Stop("language.same", f"the subtitles are already in {language.NAMES[target]}", "choose another language with to")
    units, plan = units_of(file.cues, found in JOINED)
    if not units:
        raise Stop("subtitle.no-words", "the captions have no words", "give subtitles with text")
    lost = {cue.at for cue in file.cues if cue.lost}
    sources = []
    for unit in units:
        numbered = number_tags(unit.text)
        if numbered is None:
            lost.update(file.cues[i].at for i in unit.captions)
            numbered = TAG.sub("", unit.text), []
        unit.tags = numbered[1]
        sources.append(numbered[0])
    check = set()
    for unit, text in zip(units, translate(sources, found, target)):
        text = real_tags(text, unit.tags).strip()
        unit.parts = share_out(text, unit.shares)
        ratio = max(1, width(text)) / max(1, width(unit.text))
        if not has_words(text) or _digits(text) != _digits(unit.text) or (width(unit.text) > 12 and not 0.3 < ratio < 3):
            check.update(unit.captions)
    glue = "" if target in JOINED else " "
    for cue, speakers in zip(file.cues, plan):
        lines = []
        for before, parts, after in speakers:
            words = glue.join(filter(None, (part if isinstance(part, str) else part.parts[n] for part, n in parts)))
            words = re.sub(r"</(\w+)>(\s*)<\1>", r"\2", words)
            if words:
                voice = "" if after.lower().count("</v") else re.match(r"(?:<v[ .][^<>]*>)?", before)[0]
                shown = wrap(before[len(voice):] + words + after, longest)
                lines.extend([voice + shown[0], *shown[1:]])
        cue.lines = lines
    for n, cue in enumerate(file.cues):                     # a sentence with fewer words than captions stays on screen
        if not cue.lines and n and plan[n]:
            cue.lines = file.cues[n - 1].lines
    out = os.path.join(out_dir, "subtitle." + file.kind)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        f.write(file.text())
    props = {"format": file.kind, "from": found, "to": target, "captions": len(file.cues), "sentences": len(units)}
    if check:
        props["captions_to_check"] = [n + 1 for n in sorted(check)]
    if lost:
        props["styles_left_out"] = len(lost)
    return {"subtitle": {"path": out, "format": file.kind, "props": props}}
