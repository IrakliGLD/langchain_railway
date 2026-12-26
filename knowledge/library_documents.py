"""The names of the laws in the library.

The index holds an English title that was made for each Georgian text. An answer
in Georgian then translated it back into the name of a law that does not exist,
so passages show the official title instead. A new law needs an entry here;
``tests/test_official_titles.py`` fails until it has one.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from contracts.vector_knowledge import VectorChunkRecord


class OfficialTitle(NamedTuple):
    georgian: str  # as the text itself carries it
    english: str  # as the background notes call it


# By the key of the ingestion register, which is the key in the index.
OFFICIAL_TITLES = {
    "Electricity_retail_market_runes_______only_net_metering_and_net_billing_sections_20250731": OfficialTitle(
        "ელექტროენერგიის საცალო ბაზრის წესები",
        "Electricity Retail Market Rules",
    ),
    "GNERC_electricity_market_rules_excerpt_ka": OfficialTitle(
        "ელექტროენერგიის დღით ადრე და დღიური ბაზრების წესები",
        "Electricity Day-Ahead and Intraday Market Rules",
    ),
    "law_on_energy_and_water_supply": OfficialTitle(
        "საქართველოს კანონი ენერგეტიკისა და წყალმომარაგების შესახებ",
        "Law of Georgia on Energy and Water Supply",
    ),
    "market_concept_design": OfficialTitle(
        "ელექტროენერგიის ბაზრის მოდელის კონცეფცია",
        "Electricity Market Model Concept",
    ),
    "transitory_market_rules": OfficialTitle(
        "ელექტროენერგიის (სიმძლავრის) ბაზრის წესები",
        "Electricity (Capacity) Market Rules",
    ),
}


def document_label(chunk: "VectorChunkRecord") -> str:
    """Return how a passage names its document: the official title in both languages."""
    title = OFFICIAL_TITLES.get(chunk.source_key)
    if title is None:
        return chunk.document_title or chunk.source_key
    return f"{title.georgian} / {title.english}"


__all__ = ["OFFICIAL_TITLES", "OfficialTitle", "document_label"]
