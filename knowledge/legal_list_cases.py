"""The points of a law that apply some items of a list, with what their letters mean.

A law lists the documents that a participant needs in one paragraph, and says in a
later one that participants „გ" and „დ" of paragraph 2 need only items „ა", „ბ" and
„გ" of paragraph 4. Both lists are often in other passages, so whoever reads that
point alone learns neither whom it covers nor what it asks for.
"""
from __future__ import annotations

import re
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass

from contracts.vector_knowledge import VectorChunkRecord
from knowledge.vector_reference_parser import (
    ITEM_LETTER,
    PARAGRAPH_START_RE,
    canonical_item_letter,
    canonical_paragraph_number,
    own_article_items,
)

LIST_CASES_HEADING = "LIST_CASES"

# Enough for the name of a group and for what a document is. The full text of the
# item is in the passages.
ITEM_MAX_CHARS = 130

_ITEM_RE = re.compile(rf"(?P<letter>{ITEM_LETTER})\)\s*(?P<text>.*)")


@dataclass(frozen=True)
class ListCase:
    chunk: VectorChunkRecord
    # ``4.1``, or ``4 „ა“`` for an item of a paragraph.
    point: str
    # Each paragraph that the point cites, with the letters and texts of its items.
    # The text is empty when the passages do not have the item.
    uses: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]


def _short(text: str) -> str:
    text = text.strip(" ;:.,-–−—")
    if len(text) <= ITEM_MAX_CHARS:
        return text
    return text[: ITEM_MAX_CHARS - 1].rpartition(" ")[0].rstrip(" ;:.,-–−—") + "…"


def _lines(chunk: VectorChunkRecord) -> list[str]:
    return [line.strip() for line in chunk.text_content.splitlines() if line.strip()]


def _repeated(lines: list[str], before: list[str]) -> int:
    """Return how many lines at the start of a chunk repeat the end of the one before."""
    for count in range(min(len(lines), len(before)), 0, -1):
        if before[-count].endswith(lines[0]) and before[len(before) - count + 1 :] == lines[1:count]:
            return count
    return 0


def _places(chunks: list[VectorChunkRecord]) -> Iterator[tuple[VectorChunkRecord, str, str, str | None, str]]:
    """Each new line of an article with its chunk, its point, the letter of its item, and the item's text if one starts here."""
    point = letter = ""
    before: VectorChunkRecord | None = None
    for chunk in chunks:
        lines = _lines(chunk)
        if before is not None and chunk.chunk_index == before.chunk_index + 1:
            lines = lines[_repeated(lines, _lines(before)) :]
        else:
            point = letter = ""  # the passage in between is not here
        before = chunk
        for line in lines:
            start = PARAGRAPH_START_RE.match(line)
            item = _ITEM_RE.match(line)
            if start is not None:
                point, letter = start.group(1), ""
            elif item is not None:
                letter = canonical_item_letter(item["letter"])
            if point:
                yield chunk, point, letter, item["text"] if start is None and item is not None else None, line


def paragraphs_with_items(article: list[VectorChunkRecord], held: Collection[str]) -> set[str]:
    """Return the paragraphs that list items in the chunks with the ids ``held``, given the whole article in order."""
    return {
        canonical_paragraph_number(point) for chunk, point, _, text, _ in _places(article) if text is not None and chunk.id in held
    }


def _cases_in_article(chunks: list[VectorChunkRecord]) -> list[ListCase]:
    items: dict[str, dict[str, str]] = {}
    cited: dict[str, tuple[VectorChunkRecord, list[tuple[str, list[str]]]]] = {}
    for chunk, point, letter, text, line in _places(chunks):
        if text is not None:
            known = items.setdefault(canonical_paragraph_number(point), {})
            if len(text) > len(known.get(letter, "")):
                known[letter] = text
        found = own_article_items(line)
        if found:
            cited.setdefault(f"{point} „{letter}“" if letter else point, (chunk, []))[1].extend(found)

    cases = []
    for name, (chunk, found) in cited.items():
        uses: dict[str, dict[str, str]] = {}
        for paragraph, letters in found:
            known = items.get(paragraph, {})
            uses.setdefault(paragraph, {}).update((letter, _short(known.get(letter, ""))) for letter in letters)
        if any(text for texts in uses.values() for text in texts.values()):
            cases.append(ListCase(chunk, name, tuple((paragraph, tuple(texts.items())) for paragraph, texts in uses.items())))
    return cases


def parse_list_cases(chunks: Sequence[VectorChunkRecord]) -> list[ListCase]:
    """Return the points in ``chunks`` that cite items of a list in their own article.

    The articles come in the order in which ``chunks`` first has them. A point is
    left out when the passages have none of the items that it cites.
    """
    articles: dict[tuple[str, str], dict[int, VectorChunkRecord]] = {}
    for chunk in chunks:
        if chunk.article_number:
            articles.setdefault((chunk.document_id, chunk.article_number), {})[chunk.chunk_index] = chunk
    return [
        case for parts in articles.values() for case in _cases_in_article([parts[index] for index in sorted(parts)])
    ]


__all__ = ["ITEM_MAX_CHARS", "LIST_CASES_HEADING", "ListCase", "paragraphs_with_items", "parse_list_cases"]
