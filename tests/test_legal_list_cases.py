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


# A search that finds the list of documents. The points that change it are further on in an article that is too long to
# come whole, and arrived only when the wording of the question happened to find them (live answers, 2026-12-27).
def _long_article(*, filler=9_000):
    texts = {
        50: "**პუნქტი 2.** მონაწილეები არიან:\nბ.დ) ექსპორტიორი;\nგ) დისპეტჩერიზაციის ლიცენზიატი;\nდ) განაწილების ლიცენზიატი.",
        51: "**პუნქტი 4.** მაძიებელმა უნდა წარადგინოს:\nა) განაცხადი;\nბ) ამონაწერი;",
        52: "გ) ლიცენზიის ასლი;\nდ) საკუთრების დოკუმენტი.",
        53: "**პუნქტი 4.1.** ამ მუხლის მე-2 პუნქტის „გ“ და „დ“ ქვეპუნქტების შემთხვევაში საჭიროა ამ მუხლის მე-4 პუნქტის „ა“ და „ბ“ ქვეპუნქტებით "
            "გათვალისწინებული დოკუმენტაცია.",
        54: "**პუნქტი 5.** ოპერატორი ათვალიერებს განაცხადს.",
        55: "**პუნქტი 7.** მცირე ელექტროსადგურის შემთხვევაში",
        56: "საჭიროა ამ მუხლის მე-4 პუნქტის „ა“ ქვეპუნქტით გათვალისწინებული დოკუმენტი.",
        57: "**პუნქტი 8.** " + "ვადა " * (filler // 5),
    }
    return {index: _chunk(text, index) for index, text in texts.items()}


class _Store:
    def __init__(self, chunks):
        self.chunks, self.reads = list(chunks), []

    def fetch_chunks_by_article(self, pairs):
        self.reads.append(list(pairs))
        return [chunk for chunk in reversed(self.chunks) if (chunk.document_id, chunk.article_number) in pairs]


def _points_for(found, article, **known):
    bundle = _bundle([article[index] for index in found])
    for name, indexes in known.items():
        setattr(bundle, name, [article[index] for index in indexes])
    return [chunk.chunk_index for chunk in vector_retrieval.resolve_list_point_chunks(bundle, store=_Store(article.values()))]


@pytest.mark.parametrize("found, known", [
    ([51], {"paragraph_chunks": [52]}),
    ([52], {"paragraph_chunks": [51]}),
    ([54], {"reference_chunks": [51, 52]}),
])
def test_a_list_in_the_prompt_brings_the_points_that_change_it(found, known):
    """Then what else those points cite: point 4.1 names the participants by the letters of point 2."""
    assert _points_for(found, _long_article(), **known) == [53, 55, 56, 50]


def test_the_rest_of_the_list_comes_when_nothing_else_brought_it():
    assert _points_for([51], _long_article()) == [53, 55, 56, 50, 52]


def test_what_is_in_the_prompt_does_not_come_again():
    assert _points_for([51, 53], _long_article(), paragraph_chunks=[52, 50]) == [55, 56]


def test_a_found_passage_without_a_list_brings_no_points():
    assert _points_for([54, 57], _long_article()) == []


def test_only_the_points_that_change_the_found_list_come():
    """Point 7 cites the documents and not the participants. The documents come with point 4.1, which cites both."""
    assert _points_for([50], _long_article()) == [53, 51, 52]


def test_a_very_long_point_brings_only_the_passage_that_cites_the_list():
    """Article 16.1 of the market rules: a point of eight passages cites a list of thirteen, 17,000 characters together."""
    limit = vector_retrieval.WHOLE_PARAGRAPH_LIMIT
    texts = ["**პუნქტი 1.** სია:\nა) პირველი " + "სიტყვა " * 90 + ";"]
    texts += [f"{chr(0x10D1 + n)}) " + f"სიტყვა{n} " * 90 + ";" for n in range(limit)]
    texts += ["**პუნქტი 2.** " + "შესავალი " * 90]
    texts += [f"გაგრძელება{n} " * 60 for n in range(limit)]
    texts[-2] = "ამ მუხლის პირველი პუნქტის „ა“ ქვეპუნქტის შემთხვევაში. " + texts[-2]
    article = {index: _chunk(text, index) for index, text in enumerate(texts)}
    assert _points_for([1], article) == [len(texts) - 2]


def test_a_short_article_comes_whole_anyway():
    article = _long_article(filler=100)
    assert _points_for([51], article) == []


def test_letters_of_a_list_in_another_article_bring_nothing():
    article = _long_article()
    article[90] = _chunk("**პუნქტი 1.** სია:\nა) სხვა;", 90, article="7")
    assert _points_for([90], article) == []


def test_without_the_database_the_answer_has_what_was_found():
    class _Down:
        def fetch_chunks_by_article(self, _pairs):
            raise RuntimeError("db down")

    assert vector_retrieval.resolve_list_point_chunks(_bundle([_long_article()[51]]), store=_Down()) == []
    assert vector_retrieval.resolve_list_point_chunks(None, store=_Down()) == []


def test_the_points_are_packed_before_what_is_cited_or_near(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "on")
    article = _long_article()
    bundle = _bundle([article[51]])
    bundle.paragraph_chunks, bundle.list_point_chunks = [article[52]], [article[53]]
    bundle.reference_chunks = [_chunk("სხვა მუხლი " * 30, 200, article="20")]
    bundle.adjacent_chunks = [_chunk("მეზობელი " * 30, 201, article="21")]

    whole = vector_retrieval.pack_vector_knowledge_for_prompt(bundle, max_chars=9000)
    places = [whole.prompt.index(text) for text in ("ბ) ამონაწერი", "ლიცენზიის ასლი", "პუნქტი 4.1", "სხვა მუხლი", "მეზობელი")]
    assert places == sorted(places)

    tight = vector_retrieval.pack_vector_knowledge_for_prompt(bundle, max_chars=700)
    assert "**პუნქტი 4.1.**" in tight.prompt and "სხვა მუხლი" not in tight.prompt
    assert tight.dropped == {"transitory_market_rules 20": [200], "transitory_market_rules 21": [201]}


@pytest.mark.parametrize("mode, brought", [("on", [53, 55, 56, 50, 52]), ("off", [])])
def test_a_search_reads_each_article_once(mode, brought, monkeypatch):
    from tests.test_vector_retrieval import FakeEmbeddingProvider

    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", mode)
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "off")
    article = _long_article()

    class _Search(_Store):
        def search_chunks(self, **_kwargs):
            return [article[51].model_copy(update={"similarity_score": 0.9})]

        def fetch_chunks_by_index(self, _pairs):
            return []

    store = _Search(article.values())
    bundle = vector_retrieval.retrieve_vector_knowledge(
        "documents", retrieval_mode=VectorKnowledgeMode.active, store=store, embedding_provider=FakeEmbeddingProvider())
    assert [chunk.chunk_index for chunk in bundle.list_point_chunks] == brought
    assert len(store.reads) == (1 if brought else 0)
