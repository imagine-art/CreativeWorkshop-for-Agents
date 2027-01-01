"""Counting the words of a page."""
import re

# Chinese and Japanese put no spaces between words, so each character counts, as word processors do.
UNSPACED = re.compile("[\u3041-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff]")


def count(text):
    """(words, characters with single spaces, characters without spaces) of the text of a page."""
    text = text.replace("-\r\n", "").replace("-\n", "")          # a word broken at the end of a line is one word
    pieces = text.split()
    single = sum(c.isalnum() for c in UNSPACED.findall(text))
    spaced = sum(1 for piece in UNSPACED.sub(" ", text).split() if any(c.isalnum() for c in piece))
    solid = sum(len(piece) for piece in pieces)
    return single + spaced, solid + max(len(pieces) - 1, 0), solid


def report(texts, numbers, reading, speaking):
    """texts: the text of each chosen page. numbers: their page numbers, from 1."""
    per_page = [dict(zip(("page", "words", "characters", "characters_without_spaces"), (number, *count(text))))
                for number, text in zip(numbers, texts)]
    total = {key: sum(page[key] for page in per_page) for key in ("words", "characters", "characters_without_spaces")}
    return {**total, "pages": len(per_page),
            "reading_minutes": round(total["words"] / reading, 1),
            "speaking_minutes": round(total["words"] / speaking, 1),
            "pages_without_text": [page["page"] for page in per_page if not page["characters"]],
            "per_page": per_page}
