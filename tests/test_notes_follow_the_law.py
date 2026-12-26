"""The background notes must know every suspension that the laws give dates for.

The amended laws suspend the intraday market from 1 October 2026 to 1 July 2027.
No note said so, and answers that relied on the notes left it out (2026-12-26).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_MONTHS = dict(zip(
    "იანვ თებერვ მარტ აპრილ მაის ივნის ივლის აგვისტ სექტემბ ოქტომბ ნოემბ დეკემბ".split(),
    "January February March April May June July August September October November December".split(),
))
_DATE = re.compile(rf"(20\d\d)\s+წლის\s+(პირველ\w*|1-ლ\w*|\d{{1,2}})\s+({'|'.join(_MONTHS)})\w*")
_SUSPENDED = re.compile(r"ჩერდება|მოქმედება\s+შეჩერებულია")
AMENDED = (
    "2024 წლის პირველი ივლისიდან 2026 წლის პირველ ოქტომბრამდე ბირჟის ოპერატორი უზრუნველყოფს დღიური ბაზრის "
    "ოპერირებას, ხოლო 2026 წლის პირველი ოქტომბრიდან 2027 წლის პირველ ივლისამდე დღიური ბაზრის ოპერირება ჩერდება."
)


def suspensions(text: str) -> set[tuple[str, str]]:
    """The period in front of each suspension, in the way the notes write dates."""
    found = set()
    for sentence in re.split(r"\n+|(?<=[;.])\s", text):
        for match in _SUSPENDED.finditer(sentence):
            after = _DATE.findall(sentence[match.end():])[:2]
            dates = after if "შეჩერებულია" in match[0] else _DATE.findall(sentence[: match.start()])[-2:]
            if len(dates) == 2:
                found.add(tuple(
                    f"{_MONTHS[month]} {day if day.isdigit() else 1}, {year}" for year, day, month in dates
                ))
    return found


def test_reads_the_period_of_a_suspension():
    period = {("October 1, 2026", "July 1, 2027")}
    assert suspensions(AMENDED) == period
    assert suspensions("ამ პუნქტის მოქმედება შეჩერებულია 2026 წლის 1 ოქტომბრიდან 2027 წლის 1 ივლისამდე.") == period
    assert suspensions("მონაწილეს ვაჭრობა შეჩერებული აქვს 6 თვით.") == set()


def test_the_notes_mention_every_dated_suspension():
    # The amended texts are in the live index; the files here may be older.
    laws = [AMENDED, *(p.read_text(encoding="utf-8") for p in (ROOT / "docs_to_ingest").glob("*.md"))]
    paragraphs = [
        line for p in (ROOT / "knowledge").glob("*.md") for line in p.read_text(encoding="utf-8").splitlines()
        if "suspend" in line
    ]
    for start, end in set().union(*map(suspensions, laws)):
        assert any(start in line and end in line for line in paragraphs), (start, end)


def test_the_notes_name_the_suspended_market_in_both_languages():
    note = (ROOT / "knowledge" / "exchange_transition.md").read_text(encoding="utf-8")
    line = next(line for line in note.splitlines() if "suspended" in line)
    assert "intraday market („დღიური ბაზარი“)" in line
    assert "day-ahead market („დღით ადრე ბაზარი“)" in note
