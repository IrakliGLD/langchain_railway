"""The terms that the laws define, and which of them a text uses.

A law gives its terms a meaning in one article and uses them in all the others.
Names that differ by one word, such as the intraday market („დღიური ბაზარი") and
the day-ahead market („დღით ადრე ბაზარი"), are told apart only by that article.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

from contracts.vector_knowledge import VectorChunkRecord

# The heading of the article with the definitions, in every law of the library.
DEFINITIONS_HEADING = "ტერმინთა განმარტებ"

_MARK = r"(?:(?P<mark>[ა-ჰ]{1,2}[\d^]*)\)\s*)?"
_TERM = r"[„“\"]?(?P<term>[ა-ჰ][^–−—:;„“”\"\n]{2,90}?)[“”\"]?"
_DEFINITION_RE = re.compile(rf"{_MARK}{_TERM}\s+[–−—-]\s+(?P<definition>\S.{{14,}})")
_TERM_ALONE_RE = re.compile(rf"(?P<mark>[ა-ჰ]{{1,2}}[\d^]*)\)\s*{_TERM}\s*:")
_SUB_ITEM_RE = re.compile(r"(?P<mark>[ა-ჰ]{1,2}[\d^]*)\.[ა-ჰ\d.^]+\)")
# The laws leave this word out where they mean electricity.
_SECTOR = "ელექტროენერგიის "
# More names before a noun that they share: „დღით ადრე/დღიური ბაზრის".
_MORE_NAMES = r"(?:(?:\s*[/,]\s*|\s+(?:და|ან|ან/და)\s+)[ა-ჰ]+(?:\s+(?!(?:და|ან)\b)[ა-ჰ]+)?){0,3}?"


@dataclass(frozen=True)
class LegalTerm:
    term: str
    definition: str
    chunk: VectorChunkRecord


def _definitions_in(text: str) -> Iterable[tuple[str, str]]:
    """Yield each term with its definition and the sub-items that belong to it."""
    current: tuple[str, str, list[str]] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        item = _SUB_ITEM_RE.match(line)
        if item is not None:
            if current is not None and item["mark"] == current[0]:
                current[2].append(line)
            continue
        match = _DEFINITION_RE.fullmatch(line) or _TERM_ALONE_RE.fullmatch(line)
        if match is None:
            continue
        if current is not None and current[2]:
            yield current[1], " ".join(current[2])
        start = match.groupdict().get("definition")
        current = (match["mark"] or "", match["term"].strip(), [start] if start else [])
    if current is not None and current[2]:
        yield current[1], " ".join(current[2])


def parse_definitions(chunks: Sequence[VectorChunkRecord]) -> list[LegalTerm]:
    """Return the definitions in ``chunks``, one for each term of a document.

    Chunks repeat the end of the one before them, and a definition can be cut
    where a chunk ends, so the longest text of a definition is the whole one.
    """
    found: dict[tuple[str, str], LegalTerm] = {}
    for chunk in chunks:
        for term, definition in _definitions_in(chunk.text_content):
            key = (chunk.document_id, term)
            if key not in found or len(definition) > len(found[key].definition):
                found[key] = LegalTerm(term, definition.rstrip(" ;."), chunk)
    return list(found.values())


def _word_pattern(word: str) -> str:
    """Match a Georgian word in every case form: ბაზარი, ბაზრის, ბაზრებზე."""
    stem = re.escape(re.sub(r"[აეიოუ]$", "", word) if len(word) > 3 else word)
    # The last vowel of the stem drops out before რ, ლ, ნ and მ.
    return re.sub(r"([აეო])([რლნმ])$", r"\1?\2", stem) + "[ა-ჰ]*"


def _short_name(term: str) -> str:
    short = term.removeprefix(_SECTOR)
    return short if " " in short else term


def _term_pattern(term: str) -> re.Pattern[str]:
    *names, noun = map(_word_pattern, _short_name(term).split())
    before = r"\s+".join(names) + _MORE_NAMES + r"\s+" if names else ""
    return re.compile(rf"(?<![ა-ჰ]){before}{noun}")


def _likeness(name: str, others: Iterable[str]) -> float:
    """Return how close ``name`` is to the closest other name of the same noun."""
    noun = name.split()[-1]
    return max(
        (SequenceMatcher(None, name, other).ratio() for other in others if other != name and other.split()[-1] == noun),
        default=0.0,
    )


def terms_used(text: str, terms: Sequence[LegalTerm]) -> list[LegalTerm]:
    """Return the ``terms`` that ``text`` uses, the easiest to mix up first.

    Those are the names most like another name that the text uses. Among equals
    the most used comes first. Single words come last: they are close to their
    everyday meaning. A term that several documents define is given once.
    """
    used: dict[str, tuple[int, LegalTerm]] = {}
    for item in terms:
        name = _short_name(item.term)
        if name not in used and (count := len(_term_pattern(item.term).findall(text))):
            used[name] = (count, item)
    ordered = sorted(
        used, key=lambda name: (" " not in name, -round(_likeness(name, used), 2), -used[name][0])
    )
    return [used[name][1] for name in ordered]


__all__ = ["DEFINITIONS_HEADING", "LegalTerm", "parse_definitions", "terms_used"]
