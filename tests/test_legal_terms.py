"""The laws define their terms; the terms that the passages use go with them.

A real prompt had „დღიური ბაზრის ოპერირება ჩერდება" (the intraday market is
suspended) and neither market's definition. Two answers of two said that the
day-ahead market is suspended (2026-12-25 and 26).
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
from knowledge import legal_terms, vector_retrieval

LAW_DEFINITIONS = """ამ კანონში გამოყენებულ ტერმინებს აქვს შემდეგი მნიშვნელობა:
თ) ელექტროენერგიის დღიური ბაზარი − ორგანიზებული ბაზარი, სადაც ვაჭრობა ხორციელდება დღით ადრე ბაზრის დახურვის შემდეგ;
უ) დღით ადრე ბაზარი:
უ.ა) ელექტროენერგეტიკის სექტორში − ბაზარი, სადაც ვაჭრობა ხორციელდება ფიზიკური მიწოდების წინა დღეს;
უ.ბ) ბუნებრივი გაზის სექტორში − ბუნებრივი გაზის ბაზარი, რომელიც მუშაობს წინა დღეს;
ფ) მიწოდება − ელექტროენერგიის ან ბუნებრივი გაზის მიყიდვა მომხმარებლისთვის;
ქ) ბოლო ალტერნატივის მიმწოდებელი − მიმწოდებელი, რომელიც ენერგიას აწვდის სხვა მიმწოდებლის არარსებობისას."""


def _chunk(id_, text, *, document="law_on_energy_and_water_supply", article="16", title="მუხლი 16. ბაზრები", index=0):
    return VectorChunkRecord(
        id=id_, document_id=document, source_key=document, document_title=document,
        article_number=article, section_title=title, chunk_index=index, text_content=text,
    )


def _definitions(text=LAW_DEFINITIONS, id_="def", **kw):
    return _chunk(id_, text, article="3", title="მუხლი 3. ტერმინთა განმარტება", **kw)


def _bundle(text, definitions):
    found = text if isinstance(text, VectorChunkRecord) else _chunk("found", text, document="market_concept_design")
    return VectorKnowledgeBundle(
        query="q", retrieval_mode=VectorKnowledgeMode.active, strategy=RetrievalStrategy.hybrid,
        top_k=1, chunk_count=1, chunks=[found], definition_chunks=definitions,
    )


def test_reads_a_definition_and_one_given_per_sector():
    terms = {item.term: item.definition for item in legal_terms.parse_definitions([_definitions()])}

    assert terms["ელექტროენერგიის დღიური ბაზარი"].endswith("დღით ადრე ბაზრის დახურვის შემდეგ")
    assert "ფიზიკური მიწოდების წინა დღეს" in terms["დღით ადრე ბაზარი"]
    assert "მიწოდება" in terms and len(terms) == 4


def test_a_definition_cut_at_the_end_of_a_chunk_gives_way_to_the_whole_one():
    cut = _definitions("ქ) ბოლო ალტერნატივის მიმწოდებელი − მიმწოდებელი, რომელიც ენერგიას", "cut", index=1)

    (term,) = [t for t in legal_terms.parse_definitions([cut, _definitions(index=2)]) if t.term.startswith("ბოლო")]
    assert term.definition.endswith("არარსებობისას")


@pytest.mark.parametrize(
    "text, term",
    [
        ("დღიური ბაზრის ოპერირება ჩერდება", "ელექტროენერგიის დღიური ბაზარი"),
        ("ყიდულობს დღიურ ბაზარზე", "ელექტროენერგიის დღიური ბაზარი"),
        ("დღით ადრე ბაზრებზე ვაჭრობა", "დღით ადრე ბაზარი"),
        ("დღით ადრე ან საბალანსო ბაზრის წესებით", "დღით ადრე ბაზარი"),
        ("მიეწოდება ბოლო ალტერნატივის მიმწოდებლის მიერ", "ბოლო ალტერნატივის მიმწოდებელი"),
    ],
)
def test_finds_a_term_in_every_case_form(text, term):
    used = legal_terms.terms_used(text, legal_terms.parse_definitions([_definitions()]))
    assert [item.term for item in used] == [term]


@pytest.mark.parametrize("text", ["დღით ადრე/დღიური ბაზრის წესებით", "ყიდულობს დღით ადრე და დღიურ ბაზრებზე"])
def test_finds_both_terms_that_share_their_noun(text):
    used = legal_terms.terms_used(text, legal_terms.parse_definitions([_definitions()]))
    assert {item.term for item in used} == {"დღით ადრე ბაზარი", "ელექტროენერგიის დღიური ბაზარი"}


def test_names_that_look_alike_come_first_and_single_words_last():
    """Ordered by use alone, the market that was mixed up did not fit (2026-12-26)."""
    text = (
        "მიწოდება მიწოდება მიწოდება. ბოლო ალტერნატივის მიმწოდებელი, ბოლო ალტერნატივის მიმწოდებლის. "
        "დღიური ბაზარი. დღით ადრე ბაზარი, დღით ადრე ბაზარი."
    )
    used = legal_terms.terms_used(text, legal_terms.parse_definitions([_definitions()]))
    assert [item.term for item in used] == [
        "დღით ადრე ბაზარი", "ელექტროენერგიის დღიური ბაზარი", "ბოლო ალტერნატივის მიმწოდებელი", "მიწოდება"
    ]


def test_a_term_that_two_laws_define_is_given_once():
    rules = _definitions("თ) დღიური ბაზარი − ბაზარი, რომელიც ამ წესებით იმართება;", "rules", document="rules")
    terms = legal_terms.parse_definitions([_definitions(), rules])
    assert len(legal_terms.terms_used("დღიური ბაზარი", terms)) == 1


def test_the_prompt_defines_the_terms_that_its_passages_use(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    packed = vector_retrieval.pack_vector_knowledge_for_prompt(
        _bundle("დღიური ბაზრის ოპერირება ჩერდება.", [_definitions()]), max_chars=9000
    )

    section = packed.prompt.partition("LEGAL_DEFINITIONS")[2]
    assert "- ელექტროენერგიის დღიური ბაზარი − ორგანიზებული ბაზარი" in section
    assert "ბოლო ალტერნატივის" not in section
    assert "მუხლი 3" in section
    assert packed.defined_terms == ("ელექტროენერგიის დღიური ბაზარი",)


def test_definitions_have_their_own_space(monkeypatch):
    """Inside the space of the passages they pushed out a paragraph that was needed."""
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    long = "\n".join(f"ა{i}) ტესტური ტერმინი {chr(0x10D0 + i) * 4} − {'სიტყვა ' * 40}" for i in range(20))
    text = " ".join(f"ტესტური ტერმინი {chr(0x10D0 + i) * 4}" for i in range(20))
    bundle = _bundle(text, [_definitions(long)])
    alone = vector_retrieval.pack_vector_knowledge_for_prompt(bundle.model_copy(update={"definition_chunks": []}), max_chars=1000)
    packed = vector_retrieval.pack_vector_knowledge_for_prompt(bundle, max_chars=1000)

    assert packed.prompt.startswith(alone.prompt)
    added = len(packed.prompt) - len(alone.prompt)
    assert vector_retrieval.DEFINITIONS_MAX_CHARS * 0.8 < added <= vector_retrieval.DEFINITIONS_MAX_CHARS + 2


def test_a_definition_that_was_found_is_not_repeated(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "on")
    bundle = _bundle(_definitions(), [_definitions()])
    assert "LEGAL_DEFINITIONS" not in vector_retrieval.pack_vector_knowledge_for_prompt(bundle, max_chars=9000).prompt


def test_no_definitions_when_references_are_off(monkeypatch):
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", "off")
    bundle = _bundle("დღიური ბაზრის ოპერირება ჩერდება.", [_definitions()])
    assert "LEGAL_DEFINITIONS" not in vector_retrieval.pack_vector_knowledge_for_prompt(bundle, max_chars=9000).prompt


def test_a_failed_read_leaves_the_search_working():
    class Store:
        def fetch_definition_chunks(self):
            raise RuntimeError("down")

    assert vector_retrieval.resolve_definition_chunks(_bundle("ტექსტი", []), store=Store()) == []


@pytest.mark.parametrize("mode, read", [("on", True), ("off", False)])
def test_a_search_reads_the_definitions_when_references_are_on(monkeypatch, mode, read):
    monkeypatch.setenv("VECTOR_ADJACENCY_MODE", "off")
    monkeypatch.setenv("VECTOR_REFERENCE_EXPANSION_MODE", mode)

    class Embedding:
        def embed_query(self, _text):
            return [0.1] * 1536

    class Store:
        def search_chunks(self, **_kwargs):
            return [_chunk("found", "დღიური ბაზრის ოპერირება ჩერდება.").model_copy(update={"similarity_score": 0.9})]

        def fetch_chunks_by_article(self, _pairs):
            return []

        def fetch_definition_chunks(self):
            return [_definitions()]

    bundle = vector_retrieval.retrieve_vector_knowledge(
        "market", retrieval_mode=VectorKnowledgeMode.active, store=Store(), embedding_provider=Embedding()
    )
    assert [chunk.id for chunk in bundle.definition_chunks] == (["def"] if read else [])
