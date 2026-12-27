"""Points of a law that apply some items of a list, with what their letters mean.

Article 3 of the market rules asks for eleven documents in point 4. Points 4.1 to
4.3 ask some participants for a part of them only, and name both the participants
and the documents by letter. Two real answers in three left these points out, and
the third left out 4.1 (2026-12-26).
"""
from __future__ import annotations

import os

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import pytest

from contracts.vector_knowledge import RetrievalStrategy, VectorChunkRecord, VectorKnowledgeBundle, VectorKnowledgeMode
from knowledge import legal_list_cases, vector_retrieval

PARTICIPANTS = """**პუნქტი 2.** ვაჭრობაში მონაწილეებს წარმოადგენენ შემდეგი პირები:
ბ) შემდეგი კვალიფიციური საწარმოები:
ბ.დ) ექსპორტიორი;
ბ.ე) იმპორტიორი;"""
MORE_PARTICIPANTS = """ბ.ე) იმპორტიორი;
გ) დისპეტჩერიზაციის ლიცენზიატი:
გ.ა) დანაკარგების დაფარვის მიზნით;
დ) განაწილების ლიცენზიატი.
**პუნქტი 4.** მაძიებელმა უნდა წარუდგინოს შემდეგი დოკუმენტაცია:
ა) განაცხადი დამტკიცებული ფორმით;
ბ) ამონაწერი სამეწარმეო რეესტრიდან;"""
DOCUMENTS = """გ) ლიცენზიის დამოწმებული ასლი;
ვ1) განაწილების ხელშეკრულება;
**პუნქტი 4.1.** ამ მუხლის მე-2 პუნქტის „გ“ და „დ“ ქვეპუნქტით გათვალისწინებულ შემთხვევაში, მაძიებელმა უნდა წარუდგინოს ამ მუხლის მე-4 პუნქტის „ა“, „ბ“ და „გ“ ქვეპუნქტებით გათვალისწინებული დოკუმენტაცია.
**პუნქტი 4.2.** ამ მუხლის მე-2 პუნქტის „ბ.დ“ და „ბ.ე“ ქვეპუნქტებით გათვალისწინებულ შემთხვევაში, მაძიებელმა უნდა წარუდგინოს ამ მუხლის მე-4 პუნქტის „ა“ და „ბ“ ქვეპუნქტებით გათვალისწინებული დოკუმენტაცია."""


def _chunk(text, index, *, article="3", document="transitory_market_rules"):
    return VectorChunkRecord(
        id=f"{document}-{article}-{index}", document_id=document, source_key=document, document_title=document,
        article_number=article, section_title=f"მუხლი {article}. რეგისტრაცია", chunk_index=index, text_content=text,
    )


ARTICLE = [_chunk(PARTICIPANTS, 50), _chunk(MORE_PARTICIPANTS, 51), _chunk(DOCUMENTS, 52)]


def _bundle(chunks):
    return VectorKnowledgeBundle(
        query="q", retrieval_mode=VectorKnowledgeMode.active, strategy=RetrievalStrategy.hybrid,
        top_k=1, chunk_count=1, chunks=chunks,
    )


def _cases(chunks):
    return {case.point: {point: dict(items) for point, items in case.uses} for case in legal_list_cases.parse_list_cases(chunks)}


def test_reads_whom_a_point_covers_and_which_items_it_applies():
    assert _cases(ARTICLE) == {
        "4.1": {
            "2": {"გ": "დისპეტჩერიზაციის ლიცენზიატი", "დ": "განაწილების ლიცენზიატი"},
            "4": {"ა": "განაცხადი დამტკიცებული ფორმით", "ბ": "ამონაწერი სამეწარმეო რეესტრიდან", "გ": "ლიცენზიის დამოწმებული ასლი"},
        },
        "4.2": {
            "2": {"ბ.დ": "ექსპორტიორი", "ბ.ე": "იმპორტიორი"},
            "4": {"ა": "განაცხადი დამტკიცებული ფორმით", "ბ": "ამონაწერი სამეწარმეო რეესტრიდან"},
        },
    }


def test_the_order_of_the_passages_does_not_matter():
    assert _cases(ARTICLE[::-1]) == _cases(ARTICLE)


@pytest.mark.parametrize("marks", ["„ვ1”", "„ვ^1“", "„ვ¹\"", "ვ1"])
def test_reads_every_way_to_write_a_letter(marks):
    point = _chunk(f"**პუნქტი 5.** საჭიროა ამ მუხლის მე-4 პუნქტის {marks} ქვეპუნქტით დადგენილი დოკუმენტი.", 53)
    assert _cases([*ARTICLE, point])["5"] == {"4": {"ვ1": "განაწილების ხელშეკრულება"}}


def test_an_item_after_a_gap_is_not_given_to_the_wrong_point():
    """Without the chunk between them, „გ" could belong to any point."""
    cases = _cases([ARTICLE[0], ARTICLE[2]])
    assert "4.1" not in cases  # nothing is known about its letters
    assert cases["4.2"] == {"2": {"ბ.დ": "ექსპორტიორი", "ბ.ე": "იმპორტიორი"}, "4": {"ა": "", "ბ": ""}}


def test_letters_of_another_article_are_not_mixed_in():
    other = _chunk("**პუნქტი 2.** სხვა სია:\nბ.დ) სხვა პირი;", 90, article="7")
    assert _cases([*ARTICLE, other])["4.2"]["2"]["ბ.დ"] == "ექსპორტიორი"


def test_a_range_of_letters_is_left_to_the_text():
    """„ა"-„გ" read as two letters would leave out the one between them."""
    point = _chunk("**პუნქტი 5.** საჭიროა ამ მუხლის მე-4 პუნქტის „ა“-„გ“ ქვეპუნქტებით დადგენილი დოკუმენტი.", 53)
    assert "5" not in _cases([*ARTICLE, point])


def test_a_long_item_is_shortened_at_a_word():
    point = _chunk("**პუნქტი 4.** სია:\nა) " + "სიტყვა " * 60 + ";\n**პუნქტი 5.** ამ მუხლის მე-4 პუნქტის „ა“ ქვეპუნქტის შემთხვევაში.", 60)
    text = _cases([point])["5"]["4"]["ა"]
    assert text.endswith("სიტყვა…") and len(text) <= legal_list_cases.ITEM_MAX_CHARS


def test_the_prompt_gives_the_cases_after_the_passages(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    packed = vector_retrieval.pack_vector_knowledge_for_prompt(_bundle(ARTICLE), max_chars=9000)

    section = packed.prompt.partition(legal_list_cases.LIST_CASES_HEADING)[2]
    (line,) = [line for line in section.splitlines() if line.startswith("- პუნქტი 4.1 ")]
    assert "„გ“ დისპეტჩერიზაციის ლიცენზიატი" in line and "„დ“ განაწილების ლიცენზიატი" in line
    assert "მუხლი 3" in section
    assert packed.list_cases == ("3: 4.1", "3: 4.2")


def test_only_passages_in_the_prompt_are_read(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    only_first = len(vector_retrieval.pack_vector_knowledge_for_prompt(_bundle(ARTICLE[:1]), max_chars=9000).prompt)
    packed = vector_retrieval.pack_vector_knowledge_for_prompt(_bundle(ARTICLE), max_chars=only_first + 5)
    assert legal_list_cases.LIST_CASES_HEADING not in packed.prompt and packed.list_cases == ()


def test_the_cases_have_their_own_limited_space(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    points = "\n".join(
        f"**პუნქტი {n}.** ამ მუხლის მე-4 პუნქტის „ა“, „ბ“ და „გ“ ქვეპუნქტების შემთხვევაში." for n in range(5, 60)
    )
    packed = vector_retrieval.pack_vector_knowledge_for_prompt(_bundle([*ARTICLE, _chunk(points, 53)]), max_chars=20_000)
    section = packed.prompt[packed.prompt.index(legal_list_cases.LIST_CASES_HEADING):]
    limit = vector_retrieval.LIST_CASES_MAX_CHARS
    assert limit * 0.8 < len(section) <= limit


def test_no_section_without_such_points(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    packed = vector_retrieval.pack_vector_knowledge_for_prompt(_bundle(ARTICLE[:2]), max_chars=9000)
    assert legal_list_cases.LIST_CASES_HEADING not in packed.prompt
