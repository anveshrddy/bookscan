"""Decides which spines could be the book someone is looking for.

Spine text is often misread, so this compares letters approximately and never
needs an exact match.
"""
import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from .models import Book

FOUND = 0.8  # at least this similar to be the book
POSSIBLE = 0.6  # at least this similar to be worth showing
CLEAR_LEAD = 0.1  # how far ahead of the runner-up a found book must be
MAX_POSSIBLE = 4
WORD_MATCH = 0.7  # a single word less similar than this doesn't count at all

# Spelled the way split_words returns them, with zeros for the letter o.
SMALL_WORDS = {
    word.replace("o", "0")
    for word in "a an and at by for from in is it of on or the to with".split()
}


@dataclass(frozen=True)
class Match:
    wanted: str
    status: Literal["found", "possible", "not_seen"]
    spine_ids: list[int]  # best first; exactly one when found


def find(wanted: list[str], books: list[Book]) -> list[Match]:
    """Look for each wanted title or author among the books on a shelf."""
    return [find_one(item, books) for item in wanted]


def find_one(wanted: str, books: list[Book]) -> Match:
    scored = sorted(
        ((similarity(wanted, book.reading.text or ""), book.spine.id) for book in books),
        key=lambda item: -item[0],
    )
    close = [item for item in scored if item[0] >= POSSIBLE]
    if not close:
        return Match(wanted, "not_seen", [])
    best = close[0][0]
    runner_up = close[1][0] if len(close) > 1 else 0
    if best >= FOUND and best - runner_up >= CLEAR_LEAD:
        return Match(wanted, "found", [close[0][1]])
    return Match(wanted, "possible", [spine_id for _, spine_id in close[:MAX_POSSIBLE]])


def similarity(wanted: str, text: str) -> float:
    """How well the wanted words appear somewhere in the text, from 0 to 1."""
    words = split_words(wanted)
    target = "".join(split_words(text))
    if not words or not target:
        return 0.0
    whole = contained("".join(words), target)

    # Also score word by word, so "author title" matches a "title author" spine.
    # Small words appear by chance, so they only count if there is nothing else.
    main = [word for word in words if word not in SMALL_WORDS] or words
    total = 0.0
    for word in main:
        score = contained(word, target)
        total += len(word) * (score if score >= WORD_MATCH else 0)
    return max(whole, total / sum(map(len, main)))


def split_words(text: str) -> list[str]:
    """Lower-case words without accents or punctuation.

    The letter o becomes a zero, because OCR often confuses the two.
    """
    text = unicodedata.normalize("NFKD", text.casefold().replace("&", " and "))
    text = "".join(c for c in text if not unicodedata.combining(c)).replace("'", "").replace("’", "")
    return re.findall(r"[^\W_]+", text.replace("o", "0"))


def contained(needle: str, text: str) -> float:
    """1 minus the share of letters to change so that needle appears in text."""
    # Edit distance, except that needle may start and end anywhere in text.
    previous = [0] * (len(text) + 1)
    for row, a in enumerate(needle, start=1):
        current = [row]
        for column, b in enumerate(text, start=1):
            current.append(
                min(previous[column] + 1, current[-1] + 1, previous[column - 1] + (a != b))
            )
        previous = current
    return 1 - min(previous) / len(needle)
