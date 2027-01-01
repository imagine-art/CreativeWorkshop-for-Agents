"""Find the words of a cloud and how much each of them counts."""
import collections
import csv
import io
import re
import unicodedata

from wordcloud import STOPWORDS

import common
from stop import Stop

MARKS = "\u0300-\u036f\u0591-\u05c7\u0610-\u061a\u064b-\u065f\u0670\u200c"
WORD = re.compile(rf"[^\W\d_][^\W\d_{MARKS}]*(?:[{MARKS}]+[^\W\d_]*)*(?:[-'][^\W\d_](?:[^\W\d_]|[{MARKS}])*)*")
NO_SPACES = re.compile(r"[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
NUMBER = r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?|(?:\d+|\d{1,3}(?:\.\d{3})+),\d+"
THOUSANDS = r"[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?"         # 1,200 is twelve hundred, unless another amount shows that the comma is for decimals
LINE = re.compile(rf"(.*\S)\s*[:=;\t]\s*({NUMBER})|(.*[^\s,])\s*,\s*({NUMBER})")
# Words with an s at their end that mean something else without it.
NOT_PLURAL = {"goods", "means", "arms", "customs", "thanks", "always", "perhaps", "sometimes", "besides", "afterwards", "towards", "series", "species", "mathematics", "physics", "politics",
              "economics", "statistics", "graphics", "athletics", "ethics", "christmas", "texas", "paris", "james", "wales"}


def read(path, settings):
    """(weights by word, what we did with them)"""
    with open(path, "rb") as f:
        data = f.read(20_000_001)
    if len(data) > 20_000_000:
        raise Stop("words.too-large", "the text is larger than 20 MB", "give a part of it")
    try:
        text = data.decode("utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig")
    except UnicodeDecodeError as exc:
        raise Stop("words.not-text", "this is not a text in UTF-8", "give a TXT, Markdown or CSV file in UTF-8; for a PDF or a web page use document.extract.markdown first") from exc
    if "\0" in text or text.startswith("%PDF"):
        raise Stop("words.not-text", "this is not a text", "give a TXT, Markdown or CSV file; for a PDF or a web page use document.extract.markdown first")
    text = unicodedata.normalize("NFC", text)
    pairs = _table(text) if path.lower().endswith(".csv") else _lines(text)
    if pairs is None:
        return _count(text, settings)
    weights = collections.Counter()
    for word, amount in pairs:
        weights[word] += amount
    zero = [word for word, amount in weights.items() if not amount]
    weights = {word: amount for word, amount in weights.items() if amount}
    if not weights:
        raise Stop("words.none", "every word in the list has the amount 0", "give some words an amount above 0")
    return weights, {"from": "list"} | ({"without_amount": zero[:20]} if zero else {})


def _is_amount(text):
    return re.fullmatch(NUMBER, text.strip()) is not None


def _amounts(texts):
    """The numbers, with a decimal point or a decimal comma. One that can only be read in one way decides for all."""
    texts = [text.strip() for text in texts]
    comma = next((text for text in texts if "," in text and not re.fullmatch(THOUSANDS, text)), None)
    point = next((text for text in texts if "." in text and not re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+(?:,\d+)?", text)), None)
    if comma and point:
        raise Stop("amounts.mixed", f"{comma!r} has a decimal comma and {point!r} a decimal point", "write all amounts in the same way, such as 1200 or 12.5")
    return [float(text.replace(".", "").replace(",", ".") if comma else text.replace(",", "")) for text in texts]


def _pair(line):
    """(word, amount) of a line, or None."""
    found = LINE.fullmatch(line)
    word, amount = (found[1] or found[3], found[2] or found[4]) if found else ("", "")
    if not word or found[3] and re.search(r",\s*\d+$", word):       # bread, 1,200 could be two things
        return None
    return word.strip().strip('"'), amount


def _lines(text):
    """Lines such as bread: 12, or None when the text is not a list."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    found = [_pair(line) for line in lines]
    if len(lines) < 2 or sum(map(bool, found)) * 2 < len(lines):
        return None
    if not found[0] and not re.search(r"\d", lines[0]) and re.search(r"[:=,;\t]", lines[0]):
        lines, found = lines[1:], found[1:]             # headings
    wrong = next((line for line, match in zip(lines, found) if not match), None)
    if wrong is not None:
        raise Stop("list.unclear", f"most lines are a word with an amount, but not {wrong[:80]!r}", "write every line as word: 12, with amounts such as 1200 or 12.5")
    return list(zip((word for word, _ in found), _amounts(amount for _, amount in found)))


def _table(text):
    def split(mark):
        rows = [[cell.strip() for cell in row] for row in csv.reader(io.StringIO(text), delimiter=mark, skipinitialspace=mark != "\t")]
        return [row for row in rows if any(row)]

    def fits(sign):
        pairs = [row for row in split(sign) if len(row) == 2]
        return sum(_is_amount(row[1]) for row in pairs), len(pairs)

    # The sign between the columns is the one that cuts the most rows into a word and an amount. In brot;12,5 that is not the comma.
    mark = max(";\t,", key=fits)
    if not any(len(row) == 2 for row in split(mark)):
        mark = max(",;\t", key=text.count)
    rows = split(mark)
    if not rows or all(len(row) == 1 for row in rows):
        return None                                     # one column, such as the answers of a survey
    wrong = next((row for row in rows if len(row) != 2), None)
    if wrong:
        raise Stop("table.columns", f"the row {mark.join(wrong)[:80]!r} has {len(wrong)} columns, not a word and an amount", "keep only the column of words and the column of amounts")
    if not _is_amount(rows[0][1]) and not re.search(r"\d", rows[0][1]):
        rows = rows[1:]                                 # headings
    for row in rows:
        if not row[0] or not _is_amount(row[1]):
            raise Stop("table.unclear", f"the row {mark.join(row)[:80]!r} is not a word and an amount", "write amounts such as 1200 or 12.5, none below zero")
    return list(zip((row[0] for row in rows), _amounts(row[1] for row in rows)))


def _names(text):
    return [part.strip() for part in str(text).split(",") if part.strip()]


def _count(text, settings):
    text = re.sub(r"<!--.*?-->|<(script|style)\b.*?</\1>|</?[a-zA-Z][^<>]*>", " ", text, flags=re.S)
    text = re.sub(r"(?:https?://|www\.)[^\s)>\]]+|[\w.+-]+@[\w-]+\.[\w.]+", " ", text)
    text = text.replace("\u2019", "'").replace("\u00ad", "").replace("\u2011", "-")
    letters = sum(map(str.isalpha, text))
    if len(NO_SPACES.findall(text)) * 5 > letters > 0:
        raise Stop("words.no-spaces", "this text is in a language that writes without spaces between words", "give a list with a word and an amount in each line, such as 東京: 12, and a font with its letters")
    seen = collections.defaultdict(collections.Counter)
    phrases = _names(settings.get("keep", ""))
    if phrases:
        forms = {" ".join(phrase.casefold().split()): phrase for phrase in phrases}
        pattern = "|".join(r"\s+".join(map(re.escape, phrase.replace("\u2019", "'").split())) for phrase in sorted(phrases, key=len, reverse=True))

        def take(found):
            name = " ".join(found[0].casefold().split())
            seen[name][forms.get(name, found[0])] += 1
            return " . "
        text = re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", take, text, flags=re.I)
    kept = set(seen)
    for word in WORD.findall(text):
        word = re.sub(r"'s$", "", word, flags=re.I)
        seen[word.casefold()][word] += 1
    if not seen:
        raise Stop("words.none", "there are no words in this text", "give a text, or a list with lines such as bread: 12")

    known, language = common.lists(STOPWORDS), settings.get("language", "auto")
    if language == "auto":
        cover = {name: sum(sum(seen[word].values()) for word in words if word in seen) for name, words in known.items()}
        best = max(cover, key=cover.get)
        language = best if cover[best] * 8 >= sum(sum(forms.values()) for forms in seen.values()) else "none"
    out = set(known.get(language, ())) | {word.casefold() for word in _names(settings.get("leave_out", ""))}
    shortest = 1 if language == "none" else 2
    seen = {word: forms for word, forms in seen.items() if word in kept or word not in out and len(word) >= shortest}
    if language == "en" and settings.get("plurals", True):
        for word in [w for w in seen if len(w) > 4 and w.endswith("s") and not w.endswith("ss") and w not in NOT_PLURAL and w not in kept]:
            if word[:-1] in seen:
                total = sum(seen.pop(word).values())
                seen[word[:-1]][seen[word[:-1]].most_common(1)[0][0]] += total
    if not seen:
        raise Stop("words.none", "only little words such as the and and are left", "give more text, or set language to none")
    weights = {}
    for word, forms in seen.items():
        # A capital letter at the start of a sentence is not a part of the word, but that of a name is.
        name = word if word in forms and word not in kept else max(forms, key=lambda form: (forms[form], form))
        weights[name] = weights.get(name, 0) + sum(forms.values())
    return weights, {"from": "text", "language": language}
