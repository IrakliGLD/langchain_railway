"""Cross-reference parser for vector-knowledge chunking.

Phase B.2 of the cross-reference rollout. Two responsibilities:

1. :func:`parse_section_heading` — extract structural metadata
   (``section_kind``, ``article_number``, ``chapter_number``) from a chunk's
   heading text. Used by the chunker to populate ``ChunkIngestRecord``'s
   canonical fields at ingest time.

2. :func:`parse_outgoing_references` — extract outbound cross-references
   from chunk body text and return them as a list of
   :class:`ChunkReference` tuples. Used by the chunker to populate
   ``ChunkIngestRecord.outgoing_refs``; the retrieval-side resolver
   (Phase B.3) consumes the same tuples for one-hop expansion.

Catalog scope and rejection policy were validated against the actual
corpus in ``docs_to_ingest/``. See
``docs/active/VECTOR_KNOWLEDGE_ROLLOUT.md`` for the rollout plan.

Patterns covered (Georgian unless noted):

- Suffix-ordinal: ``N-ე მუხლი[case-suffix]`` (e.g. ``24-ე მუხლის``)
- Prefix-ordinal: ``მე-N მუხლი[case-suffix]`` (e.g. ``მე-14 მუხლის``)
- Decimal article: ``N.M მუხლი`` / ``N.M.K მუხლი`` (e.g. ``14.7 მუხლი``)
- Lists and ranges of articles: ``57-ე, 58-ე და 66-ე მუხლების``. Each article
  gives a reference, also those inside a range.
- Compound article+paragraph: any article form followed by the numbers of
  one or more paragraphs (``მე-14 მუხლის მე-2, 7.1 და მე-9 პუნქტებით``).
  Each of them gives a reference, also those inside a range.
- Roman chapter: ``თავი ROMAN`` (e.g. ``თავი XI``)
- Self-article: ``ამ მუხლის`` / ``წინამდებარე მუხლის`` → emitted as
  ``ChunkReferenceKind.self_article``, without the paragraphs. Those are read
  from the text during a search, by :func:`own_article_paragraphs`
- English/Russian forms for foreign-language regulations

Rejection rule:
- ``კოდექსი`` references within ~60 chars before an article ref are
  dropped — the corpus's external code references (Civil, Tax, Admin,
  Labor) are not in our ingestion set and would generate false
  positives if resolved against the citing document.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, List, Optional

from contracts.vector_knowledge import ChunkReference, ChunkReferenceKind

# ---------------------------------------------------------------------------
# Canonical-number helpers
# ---------------------------------------------------------------------------

# Georgian ordinal-word → integer string. Used in body-text parsing to
# normalise ``პირველი პუნქტი`` ("first paragraph") to ``paragraph=1``.
# Bounded list — paragraph numbers above ~12 are written numerically in
# the corpus.
_GEORGIAN_ORDINAL_WORDS: dict[str, str] = {
    "პირველი": "1",
    "პირველ": "1",  # dative: ``პირველ პუნქტში``
    "მეორე": "2",
    "მესამე": "3",
    "მეოთხე": "4",
    "მეხუთე": "5",
    "მეექვსე": "6",
    "მეშვიდე": "7",
    "მერვე": "8",
    "მეცხრე": "9",
    "მეათე": "10",
    "მეთერთმეტე": "11",
    "მეთორმეტე": "12",
}

# Same idea for Russian, used by the foreign-language patterns. Bounded.
_RUSSIAN_ORDINAL_WORDS: dict[str, str] = {
    "первый": "1", "первая": "1", "первое": "1",
    "второй": "2", "вторая": "2", "второе": "2",
    "третий": "3", "третья": "3", "третье": "3",
    "четвёртый": "4", "четвертый": "4",
    "пятый": "5",
    "шестой": "6",
    "седьмой": "7",
    "восьмой": "8",
    "девятый": "9",
    "десятый": "10",
}


def _normalize_ordinal_word_ka(word: str) -> Optional[str]:
    return _GEORGIAN_ORDINAL_WORDS.get(str(word or "").strip().lower())


def _normalize_ordinal_word_ru(word: str) -> Optional[str]:
    return _RUSSIAN_ORDINAL_WORDS.get(str(word or "").strip().lower())


# Number forms we accept for an article, in headings and in body text:
#   * ``14``       → ``14``        (plain integer)
#   * ``14(9)``    → ``14(9)``     (sub-article: "Article 14¹" Georgian notation)
#   * ``15¹``      → ``15(1)``     (the same, written as a superscript or ``15^1``)
#   * ``14.7``     → ``14.7``      (legacy decimal article — kept for forward compat)
#   * ``14.7.3``   → ``14.7.3``    (rare but valid legacy form)
#   * ``14(9).2``  → ``14(9).2``   (combined; unusual but accepted)
#
# Note: the ``M(N)`` parens notation is the canonical Georgian regulatory
# form. ``M.N`` is being migrated to ``M(N)`` across the corpus; both
# forms are accepted here for a smooth migration.
_SUPERSCRIPT = r"(?:\^\d+|[⁰¹²³⁴-⁹]+)"
_NUMBER_DECIMAL = rf"\d+(?:\(\d+\)|{_SUPERSCRIPT})?(?:\.\d+){{0,2}}"


def _canonical_article_number(text: str) -> str:
    """Return the one form that a heading and the references to it share."""
    number = re.search(_NUMBER_DECIMAL, text).group(0)
    return re.sub(
        _SUPERSCRIPT, lambda match: f"({unicodedata.normalize('NFKC', match.group(0).lstrip('^'))})", number
    )


# A paragraph number. The paragraph that an amendment inserts after the 7th is
# written ``7.1``, ``7(1)``, ``7^1`` or ``7¹`` in the documents.
_INSERTED = rf"(?:\.\d+|\(\d+\)|{_SUPERSCRIPT})"
PARAGRAPH_NUMBER = rf"\d+{_INSERTED}?"


def canonical_paragraph_number(text: str) -> str:
    """Return ``7`` or ``7(1)`` for any way to write that paragraph number."""
    digits = [unicodedata.normalize("NFKC", part) for part in re.findall(r"\d+|[⁰¹²³⁴-⁹]+", text)]
    return f"{digits[0]}({digits[1]})" if len(digits) > 1 else "".join(digits)


# Georgian case-suffix character class on ``მუხლი``. Lists every suffix
# letter the corpus shows: ``-ის`` (gen), ``-ით`` (instr), ``-ში`` (loc),
# ``-ზე`` (postp), ``-სა`` (gen-conjoined), ``-ად`` (transformative),
# ``-დან`` (ablative), plus the bare nominative. Order in the class is
# irrelevant; presence matters.
_KA_NOUN_SUFFIX = r"[ისითზებაადან]*"


# ---------------------------------------------------------------------------
# Section-heading parser (chunker-side)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SectionHeadingInfo:
    section_kind: str = ""
    article_number: str = ""
    chapter_number: str = ""


# Roman-numeral set bounded at 30 (XXX). Chapters in the corpus rarely
# exceed XII; XXX leaves headroom without admitting nonsense like
# ``MMXIV``.
_ROMAN_NUMERAL = r"(?:XX[IVX]*|X[IVX]*|VIII|VII|VI|V|IV|III|II|I)"

# Terminator after a heading article/chapter number.  ``\b`` is unsuitable
# because Python ``\b`` is a transition between word and non-word chars,
# and a number ending in ``)`` (like ``14(9)``) followed by ``.`` is two
# non-word chars in a row — no word boundary, so ``\b`` fails.  We accept
# any common terminator (period, whitespace, punctuation) or end-of-string.
_HEADING_NUM_END = r"(?=[.\s,;:!?\-]|$)"

# Heading patterns. Each captures the canonical number into group(1).
_HEADING_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = [
    # Georgian article: "მუხლი 14" / "მუხლი 14.7" / "მუხლი 14(9). Title".
    (
        "article",
        "article_number",
        re.compile(rf"^\s*მუხლი\s+({_NUMBER_DECIMAL}){_HEADING_NUM_END}"),
    ),
    # Georgian chapter: "თავი IV" / "თავი IV.1 Title". Roman numerals,
    # optionally with a decimal sub-chapter ("IV.1").
    (
        "chapter",
        "chapter_number",
        re.compile(rf"^\s*თავი\s+({_ROMAN_NUMERAL}(?:\.\d+)?){_HEADING_NUM_END}"),
    ),
    # English article: "Article 14" / "Article 14(9). Title".
    (
        "article",
        "article_number",
        re.compile(rf"^\s*Article\s+({_NUMBER_DECIMAL}){_HEADING_NUM_END}", re.IGNORECASE),
    ),
    # English chapter: "Chapter IV" / "Chapter 4".
    (
        "chapter",
        "chapter_number",
        re.compile(
            rf"^\s*Chapter\s+({_ROMAN_NUMERAL}(?:\.\d+)?|\d+(?:\.\d+)?){_HEADING_NUM_END}",
            re.IGNORECASE,
        ),
    ),
    # Russian article: "Статья 14" / "Статья 14(9)".
    (
        "article",
        "article_number",
        re.compile(rf"^\s*Статья\s+({_NUMBER_DECIMAL}){_HEADING_NUM_END}", re.IGNORECASE),
    ),
    # Russian chapter: "Глава IV" / "Глава 4".
    (
        "chapter",
        "chapter_number",
        re.compile(
            rf"^\s*Глава\s+({_ROMAN_NUMERAL}(?:\.\d+)?|\d+(?:\.\d+)?){_HEADING_NUM_END}",
            re.IGNORECASE,
        ),
    ),
]


def parse_section_heading(title: str) -> SectionHeadingInfo:
    """Extract canonical structural fields from a markdown section heading.

    Returns empty fields when the heading doesn't match a known
    article/chapter shape (intro paragraphs, free-form titles).
    """
    s = str(title or "").strip()
    if not s:
        return SectionHeadingInfo()
    for kind, field, pattern in _HEADING_PATTERNS:
        match = pattern.match(s)
        if match:
            number = match.group(1)
            if field == "article_number":
                return SectionHeadingInfo(section_kind=kind, article_number=_canonical_article_number(number))
            return SectionHeadingInfo(section_kind=kind, chapter_number=number)
    return SectionHeadingInfo()


# ---------------------------------------------------------------------------
# Body-text reference parser
# ---------------------------------------------------------------------------

# Detect ``კოდექსი`` (Civil/Tax/Admin/Labor codes — external, not in our
# corpus). When the parser sees this within REJECTION_WINDOW chars BEFORE
# an article reference, the article ref is dropped — the cited article
# is not in any of our ingested documents, and resolving against the
# citing document would produce a false-positive match on a same-numbered
# article that means something completely different.
_REJECTION_NOUN_RE = re.compile(rf"\bკოდექს{_KA_NOUN_SUFFIX}\b")
# English ``Code`` (Civil/Tax/Admin/Labor) and Russian ``кодекс`` —
# same idea, foreign-language analogues. Word-boundary anchored to
# avoid matching ``Code Red`` or ``codec``.
_REJECTION_NOUN_EN_RE = re.compile(r"\bCode\b")
_REJECTION_NOUN_RU_RE = re.compile(r"\bкодекс[аеуом]?\b", re.IGNORECASE)
REJECTION_WINDOW = 60  # chars before the article ref to scan for "კოდექსი"

# Self-document anchors. Treated as "same document" when found in the
# preamble of an article reference. They don't change resolution
# semantics (all article refs resolve same-doc by default) but the
# parser exposes them for trace observability later.
# - ``ამ კანონის`` / ``ამ წესების`` / ``ბაზრის წესების`` — explicit
#   same-document signal in the citing text.
_SELF_DOC_ANCHOR_RE = re.compile(
    r"ამ\s+(კანონ|წეს)" + _KA_NOUN_SUFFIX
    + r"|ბაზრის\s+წეს" + _KA_NOUN_SUFFIX
)

# Self-article anchors. ``ამ მუხლის`` / ``წინამდებარე მუხლის`` mean
# "this article" — the citing chunk itself. Emitted as a
# :data:`ChunkReferenceKind.self_article`, which the resolver does not
# follow; see :func:`own_article_paragraphs` for the paragraphs named after it.
_SELF_ARTICLE_RE = re.compile(
    r"(?:ამ|წინამდებარე)\s+მუხლ" + _KA_NOUN_SUFFIX
)

# Article-reference patterns. Each must capture the article number into
# group ``num`` and (when present) sub-references into ``sub_num`` plus
# ``sub_kind`` (paragraph/part) into group ``sub_unit``.
#
# Ordering matters: longer/more-specific patterns are tried first so a
# compound ``მე-14 მუხლის მე-7 პუნქტი`` is captured whole and not
# truncated to ``მე-14 მუხლი`` by a less specific pattern.
#
# The ``num`` capture is a Python regex group name; the helper iterates
# all matches and converts each to a :class:`ChunkReference`.

# The paragraphs named after an article, shared across all article patterns:
# one, or several in a list or a range. Each is a prefix-ordinal (``მე-7``), a
# suffix-ordinal (``7-ე``), an ordinal word (``მეშვიდე``) or an inserted
# paragraph (``7.1``). A bare ``11`` is none of these: where the documents have
# it, a superscript was lost and ``1¹`` is meant.
_KA_PARAGRAPH = (
    rf"(?:მე-{PARAGRAPH_NUMBER}|{PARAGRAPH_NUMBER}-ე|\d+{_INSERTED}|"
    + "|".join(_GEORGIAN_ORDINAL_WORDS) + ")"
)
_DASH = "[-–−—]"
_LIST_SEPARATOR = rf"(?:\s*,\s*|\s+(?:და|ან)\s+|\s*{_DASH}\s*)"
_PARAGRAPH_SUB_GROUP = (
    rf"(?:\s+(?P<paragraphs>{_KA_PARAGRAPH}(?:{_LIST_SEPARATOR}{_KA_PARAGRAPH})*)"
    rf"\s+(?P<sub_unit>პუნქტ|ნაწილ){_KA_NOUN_SUFFIX})?"
)

# Georgian article: "24-ე მუხლი[suffix]" (suffix-ordinal), "მე-14 მუხლი"
# (prefix-ordinal), "14(9) მუხლი" (sub-article) or "14.7 მუხლი" (legacy
# decimal), one or several in a list or a range, possibly followed by the
# paragraphs of the last one. As with paragraphs, a bare "361" is no article:
# "36¹" is meant.
#
# "მუხლი" is optional so that a run of numbers which is no list of articles is
# passed over at once, not tried again from each number in it.
# :func:`_ka_article_matches` drops those.
_KA_COMPOUND_NUMBER = rf"\d+(?:(?:\(\d+\)|{_SUPERSCRIPT})(?:\.\d+){{0,2}}|(?:\.\d+){{1,2}})"
_KA_ORDINAL_NUMBER = rf"(?:მე-{_NUMBER_DECIMAL}|{_NUMBER_DECIMAL}-ე)"
_KA_ARTICLE_NUMBER = rf"(?:{_KA_ORDINAL_NUMBER}|{_KA_COMPOUND_NUMBER})"
_KA_ARTICLE = re.compile(
    rf"(?P<articles>{_KA_ARTICLE_NUMBER}(?:{_LIST_SEPARATOR}{_KA_ARTICLE_NUMBER})*)"
    rf"(?:\s+(?P<noun>მუხლ){_KA_NOUN_SUFFIX}{_PARAGRAPH_SUB_GROUP})?"
)
_ENDS_WITH_ARTICLE_RE = re.compile(rf"მუხლ{_KA_NOUN_SUFFIX}\s+$")


def _ka_article_matches(text: str) -> list[re.Match[str]]:
    return [match for match in _KA_ARTICLE.finditer(text) if match.group("noun")]


# Georgian forward article (rare in body, common in target headers but
# we don't parse from headings here): "მუხლი 14" / "მუხლი 14(9)" /
# "მუხლი 14.7".  Word-boundary on ``მუხლი`` is the start anchor; the
# trailing terminator is implicit (greedy ``_NUMBER_DECIMAL`` stops at
# first non-matching char).
_KA_FORWARD_ARTICLE = re.compile(
    rf"\bმუხლი\s+(?P<full_num>{_NUMBER_DECIMAL})(?=[.\s,;:!?\-)]|$)"
)

# Georgian standalone paragraph reference: "1(1) პუნქტი", "3(6) პუნქტი".
# Used when body text references a paragraph of the current article
# without preceding article reference.  Negative lookbehind prevents
# capturing the digits inside a parenthesised group like ``(9)``.
# Emitted as :data:`ChunkReferenceKind.self_article` (current article) with
# ``sub_kind=paragraph`` and ``sub_number=<paren-form>``.
_KA_SELF_PARAGRAPH = re.compile(
    rf"(?<![-\d(])(?P<para_num>\d+\(\d+\))\s+(?P<sub_unit>პუნქტ|ნაწილ){_KA_NOUN_SUFFIX}"
)

# Georgian chapter: "თავი XI" / "XI თავი" / "XI და XII თავებით".
_KA_CHAPTER = re.compile(
    rf"\b(?P<roman>{_ROMAN_NUMERAL})\s+თავ{_KA_NOUN_SUFFIX}|"
    rf"\bთავი\s+(?P<roman2>{_ROMAN_NUMERAL})\b"
)

# English article: "Article 14" / "Article 14.7" / "Article 14, paragraph 7".
_EN_ARTICLE = re.compile(
    rf"\bArticle\s+(?P<full_num>{_NUMBER_DECIMAL})\b"
    rf"(?:[,\s]+(?:paragraph|para\.?|section)\s+(?P<sub_num>{PARAGRAPH_NUMBER}))?",
    re.IGNORECASE,
)

# Russian article: "Статья 14" / "статьи 14" / "по статье 14" /
# "статьёй 14, пункт 7". The noun's case suffix is 1-3 letters; the
# character class admits ``й`` so instrumental ``статьёй`` matches.
_RU_ARTICLE = re.compile(
    rf"\bстать[аяёеиуюй]{{1,3}}\s+(?P<full_num>{_NUMBER_DECIMAL})\b"
    rf"(?:[,\s]+(?:пункт|часть)\s+(?P<sub_num>{PARAGRAPH_NUMBER}))?",
    re.IGNORECASE,
)


def _numbers_between(first: str, last: str) -> list[str]:
    """Return what a range leaves out: 3 and 4 for ``2-5``, 14.13 for ``14.12-14.14``.

    Nothing between numbers of different series, such as ``3-3(6)``.
    """
    start, stop = (re.fullmatch(r"(.*?)(\d+)(\)?)", number) for number in (first, last))
    if start.group(1, 3) != stop.group(1, 3):
        return []
    before, after = start.group(1, 3)
    return [f"{before}{number}{after}" for number in range(int(start.group(2)) + 1, int(stop.group(2)))]


def _listed_numbers(text: str, pattern: str, canonical: Callable[[str], str]) -> list[str]:
    """Return every number in a list such as ``მე-2, 7.1 და მე-9-მე-11``."""
    numbers: list[str] = []
    end = 0
    for match in re.finditer(pattern, text):
        number = canonical(match.group(0))
        if re.search(_DASH, text[end : match.start()]):
            numbers.extend(_numbers_between(numbers[-1], number))
        numbers.append(number)
        end = match.end()
    return numbers


def _canonical_paragraph_ka(text: str) -> str:
    return _normalize_ordinal_word_ka(text) or canonical_paragraph_number(text)


def _is_inside_rejection_window(
    text: str,
    article_start: int,
    rejection_positions: list[int],
) -> bool:
    """``True`` when any ``კოდექსი`` token sits within
    :data:`REJECTION_WINDOW` chars before this article reference."""
    window_start = article_start - REJECTION_WINDOW
    return any(window_start <= pos < article_start for pos in rejection_positions)


def _collect_rejection_positions(text: str) -> list[int]:
    positions: list[int] = []
    for rgx in (_REJECTION_NOUN_RE, _REJECTION_NOUN_EN_RE, _REJECTION_NOUN_RU_RE):
        for match in rgx.finditer(text):
            positions.append(match.start())
    return positions


def _make_article_ref(
    *,
    number: str,
    raw_text: str,
    sub_kind: Optional[str] = None,
    sub_number: Optional[str] = None,
) -> Optional[ChunkReference]:
    try:
        return ChunkReference(
            kind=ChunkReferenceKind.article,
            number=number,
            sub_kind=sub_kind,
            sub_number=sub_number,
            raw_text=raw_text,
        )
    except (TypeError, ValueError):
        return None


def reference_spans(text: str) -> list[tuple[int, int]]:
    """Return where each reference in ``text`` starts and ends, so a chunker can keep it whole."""
    patterns = (
        _SELF_ARTICLE_RE,
        _KA_FORWARD_ARTICLE,
        _KA_SELF_PARAGRAPH,
        _KA_CHAPTER,
        _EN_ARTICLE,
        _RU_ARTICLE,
    )
    matches = _ka_article_matches(text)
    matches += [match for pattern in patterns for match in pattern.finditer(text)]
    return [match.span() for match in matches]


def parse_outgoing_references(text: str, *, preceding: str = "") -> List[ChunkReference]:
    """Parse outbound cross-references from a chunk's body text.

    Returns a deduplicated list of :class:`ChunkReference` tuples. Each
    morphological surface form collapses to the canonical
    ``(kind, number, sub_kind, sub_number)`` tuple — the resolver
    (Phase B.3) treats them identically.

    Same-document is implicit. The corpus's ``კოდექსი`` references
    (Civil/Tax/Admin/Labor codes) are rejected here because resolving
    them against the citing document would generate false positives.
    ``preceding`` is the document text just before ``text``: a code named
    there still counts, so the result does not depend on where a chunk starts.
    """
    body = str(text or "")
    if not body:
        return []

    refs: List[ChunkReference] = []
    seen_keys: set[tuple] = set()
    consumed_ranges: list[tuple[int, int]] = []  # (start, end) of already-matched spans

    def _add_ref(ref: Optional[ChunkReference], start: int, end: int) -> None:
        if ref is None:
            return
        # Dedup by canonical tuple regardless of surface form.
        key = (ref.kind, ref.number, ref.sub_kind, ref.sub_number)
        if key in seen_keys:
            return
        seen_keys.add(key)
        consumed_ranges.append((start, end))
        refs.append(ref)

    def _overlaps_consumed(start: int, end: int) -> bool:
        for (cstart, cend) in consumed_ranges:
            # Half-open intervals: [start, end) overlaps [cstart, cend)
            # when start < cend and cstart < end.
            if start < cend and cstart < end:
                return True
        return False

    preceding = preceding[-2 * REJECTION_WINDOW :]
    rejection_positions = [
        position - len(preceding) for position in _collect_rejection_positions(preceding + body)
    ]

    # Self-article anchors first — they need to be tagged before any
    # other pattern consumes the same span.
    for match in _SELF_ARTICLE_RE.finditer(body):
        try:
            ref = ChunkReference(
                kind=ChunkReferenceKind.self_article,
                number="self",
                raw_text=match.group(0),
            )
        except (TypeError, ValueError):
            continue
        _add_ref(ref, match.start(), match.end())

    for match in _ka_article_matches(body):
        if _overlaps_consumed(match.start(), match.end()):
            continue
        if _is_inside_rejection_window(body, match.start(), rejection_positions):
            continue
        articles = _listed_numbers(match.group("articles"), _KA_ARTICLE_NUMBER, _canonical_article_number)
        if _ENDS_WITH_ARTICLE_RE.search(body, 0, match.start()):
            # ``ამ მუხლის მე-2 და 14-ე მუხლის``: only the last number is an article.
            articles = articles[-1:]
        sub_unit = match.group("sub_unit") or ""
        sub_kind = "paragraph" if sub_unit.startswith("პუნქტ") else "part"
        paragraphs = _listed_numbers(match.group("paragraphs") or "", _KA_PARAGRAPH, _canonical_paragraph_ka)
        cited = [(article, None) for article in articles[:-1]]
        cited += [(articles[-1], paragraph) for paragraph in paragraphs or [None]]
        for article, paragraph in cited:
            _add_ref(
                _make_article_ref(
                    number=article,
                    raw_text=match.group(0),
                    sub_kind=sub_kind if paragraph else None,
                    sub_number=paragraph,
                ),
                match.start(),
                match.end(),
            )

    # "მუხლი N" names no paragraph.
    for match in _KA_FORWARD_ARTICLE.finditer(body):
        if _overlaps_consumed(match.start(), match.end()):
            continue
        if _is_inside_rejection_window(body, match.start(), rejection_positions):
            continue
        _add_ref(
            _make_article_ref(
                number=_canonical_article_number(match.group("full_num")),
                raw_text=match.group(0),
            ),
            match.start(),
            match.end(),
        )

    # Georgian standalone paragraph references: "1(1) პუნქტი" /
    # "3(6) პუნქტი" — paragraphs of the current article without an
    # article prefix.  Emitted as self_article so the resolver does NOT
    # follow them (the paragraph is in the same article and reachable
    # via adjacency).  Captured for trace observability and future
    # same-article paragraph lookup.
    for match in _KA_SELF_PARAGRAPH.finditer(body):
        if _overlaps_consumed(match.start(), match.end()):
            continue
        if _is_inside_rejection_window(body, match.start(), rejection_positions):
            continue
        sub_unit_raw = match.group("sub_unit")
        sub_kind = "paragraph" if sub_unit_raw.startswith("პუნქტ") else "part"
        try:
            ref = ChunkReference(
                kind=ChunkReferenceKind.self_article,
                number="self",
                sub_kind=sub_kind,
                sub_number=match.group("para_num"),
                raw_text=match.group(0),
            )
        except (TypeError, ValueError):
            continue
        _add_ref(ref, match.start(), match.end())

    # Georgian Roman-numeral chapter references.
    for match in _KA_CHAPTER.finditer(body):
        if _overlaps_consumed(match.start(), match.end()):
            continue
        if _is_inside_rejection_window(body, match.start(), rejection_positions):
            continue
        roman = match.group("roman") or match.group("roman2")
        if not roman:
            continue
        try:
            ref = ChunkReference(
                kind=ChunkReferenceKind.chapter,
                number=roman,
                raw_text=match.group(0),
            )
        except (TypeError, ValueError):
            continue
        _add_ref(ref, match.start(), match.end())

    # English / Russian article references.
    for pattern in (_EN_ARTICLE, _RU_ARTICLE):
        for match in pattern.finditer(body):
            if _overlaps_consumed(match.start(), match.end()):
                continue
            if _is_inside_rejection_window(body, match.start(), rejection_positions):
                continue
            number = _canonical_article_number(match.group("full_num"))
            sub_num = match.groupdict().get("sub_num")
            sub_kind = "paragraph" if sub_num else None
            _add_ref(
                _make_article_ref(
                    number=number,
                    raw_text=match.group(0),
                    sub_kind=sub_kind,
                    sub_number=canonical_paragraph_number(sub_num) if sub_num else None,
                ),
                match.start(),
                match.end(),
            )

    return refs


_KA_FIRST = "1-ლი"
_KA_OWN_PARAGRAPH = rf"(?:{_KA_PARAGRAPH}|{_KA_FIRST})"
_KA_OWN_PARAGRAPHS_RE = re.compile(
    rf"{_SELF_ARTICLE_RE.pattern}"
    rf"\s+(?P<paragraphs>{_KA_OWN_PARAGRAPH}(?:{_LIST_SEPARATOR}{_KA_OWN_PARAGRAPH})*)"
    rf"\s+(?:პუნქტ|ნაწილ){_KA_NOUN_SUFFIX}"
)


# The line that starts a paragraph: ``**პუნქტი 7.** ...``.
PARAGRAPH_START_RE = re.compile(rf"^[^\w\n]*პუნქტი\s+({PARAGRAPH_NUMBER})", re.MULTILINE)

# The letter of an item in a list: ``ა``, ``ბ.დ`` or, for an inserted one, ``ვ1``.
ITEM_LETTER = rf"[ა-ჰ](?:\.[ა-ჰ])*(?:\d+|{_SUPERSCRIPT})?"
_QUOTED_LETTER = rf"[„“”\"]?{ITEM_LETTER}[„“”\"]?"
_ITEM_SEPARATOR = r"\s*,\s*|\s+(?:და|ან)\s+"
# ``ამ მუხლის მე-4 პუნქტის „ა“, „ბ“ და „გ“ ქვეპუნქტებით``. No ranges: the letters
# between the two would be missing.
_KA_OWN_ITEMS_RE = re.compile(
    rf"{_SELF_ARTICLE_RE.pattern}\s+(?P<paragraph>{_KA_OWN_PARAGRAPH})\s+(?:პუნქტ|ნაწილ){_KA_NOUN_SUFFIX}"
    rf"\s+(?P<items>{_QUOTED_LETTER}(?:(?:{_ITEM_SEPARATOR}){_QUOTED_LETTER})*)\s+ქვეპუნქტ"
)


def canonical_item_letter(text: str) -> str:
    """Return ``ვ1`` for any way to write that letter: ``„ვ^1“``, ``ვ¹``."""
    return unicodedata.normalize("NFKC", text.strip("„“”\"")).replace("^", "")


def _canonical_own_paragraph(number: str) -> str:
    return "1" if number == _KA_FIRST else _canonical_paragraph_ka(number)


def own_article_items(text: str) -> list[tuple[str, list[str]]]:
    """Return the items that ``text`` cites by letter, under their paragraph.

    ``[("4", ["ა", "ბ"])]`` for ``ამ მუხლის მე-4 პუნქტის „ა“ და „ბ“ ქვეპუნქტებით``.
    """
    return [
        (
            _canonical_own_paragraph(match.group("paragraph")),
            [canonical_item_letter(letter) for letter in re.split(_ITEM_SEPARATOR, match.group("items"))],
        )
        for match in _KA_OWN_ITEMS_RE.finditer(text)
    ]


def own_article_paragraphs(text: str) -> list[str]:
    """Return the paragraphs that ``text`` cites of its own article: 6 and 7 for
    ``ამ მუხლის მე-6 და მე-7 პუნქტებში``.

    Read during a search and not stored with the other references, so that the
    index does not have to be built again for them.
    """

    return list(
        dict.fromkeys(
            paragraph
            for match in _KA_OWN_PARAGRAPHS_RE.finditer(text)
            for paragraph in _listed_numbers(match.group("paragraphs"), _KA_OWN_PARAGRAPH, _canonical_own_paragraph)
        )
    )


_CONCEPT = "market_concept_design"
_LAWS = {"ენერგეტიკისა და წყალმომარაგების შესახებ": "law_on_energy_and_water_supply"}

# The documents that others cite by name, as the ingestion register calls them.
LIBRARY_DOCUMENTS = (_CONCEPT, *_LAWS.values())

# ``კონცეფციის``, ``„...“ საქართველოს კანონის`` or ``„...“ კომისიის N58 დადგენილების``, just before a reference.
# The library has no resolutions, orders, directives or agreements.
_OWN = r"\b(?:ამ|ამავე|წინამდებარე)\s+"
_NAMED_DOCUMENT_RE = re.compile(
    rf"(?P<own>{_OWN})?"
    rf"(?:\bკონცეფცი{_KA_NOUN_SUFFIX}"
    rf"|[„“\"](?P<law>[^„“”\"]+)[“”\"]\s+საქართველოს\s+კანონ{_KA_NOUN_SUFFIX}"
    rf"|(?P<other>[“”\"](?:(?!{_OWN})[^„“”\",;.]){{0,120}}?"
    rf"\b(?:დადგენილებ|ბრძანებ|დირექტივ|შეთანხმებ){_KA_NOUN_SUFFIX}))\s+$"
)
_NAME_WINDOW = 250  # chars before a reference that can hold the name of a law


def cited_document(text: str, start: int) -> Optional[str]:
    """Return the document that the reference at ``start`` points into.

    ``""`` is the citing document itself. ``None`` is a law or other act that the
    library does not have, where the number would lead to an unrelated article.
    """
    named = _NAMED_DOCUMENT_RE.search(text[max(0, start - _NAME_WINDOW) : start])
    if named is None or named.group("own"):
        return ""
    if named.group("other"):
        return None
    if named.group("law") is None:
        return _CONCEPT
    return _LAWS.get(" ".join(named.group("law").split()))


# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------

__all__ = [
    "ITEM_LETTER",
    "LIBRARY_DOCUMENTS",
    "PARAGRAPH_NUMBER",
    "PARAGRAPH_START_RE",
    "REJECTION_WINDOW",
    "SectionHeadingInfo",
    "canonical_item_letter",
    "canonical_paragraph_number",
    "cited_document",
    "own_article_items",
    "own_article_paragraphs",
    "parse_outgoing_references",
    "parse_section_heading",
    "reference_spans",
]
