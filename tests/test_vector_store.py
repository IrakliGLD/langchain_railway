import os

import pytest
import sqlalchemy

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")


class _DummyResult:
    def fetchall(self):
        return []

    def keys(self):
        return []


class _DummyConnection:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, *args, **kwargs):
        return _DummyResult()


class _DummyEngine:
    def connect(self):
        return _DummyConnection()


sqlalchemy.create_engine = lambda *args, **kwargs: _DummyEngine()  # type: ignore[assignment]

from contracts.vector_knowledge import VectorRetrievalFilters  # noqa: E402
from knowledge import vector_store  # noqa: E402


class _FakeMappingResult:
    def __init__(self, rows):
        self._rows = rows

    def mappings(self):
        return self

    def all(self):
        return self._rows


class _FakeConnection:
    def __init__(self, *, rows, captured):
        self._rows = rows
        self._captured = captured

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def execute(self, sql, params):
        self._captured["sql"] = str(sql)
        self._captured["params"] = dict(params)
        return _FakeMappingResult(self._rows)


class _FakeEngine:
    def __init__(self, *, rows, captured):
        self._rows = rows
        self._captured = captured

    def begin(self):
        return _FakeConnection(rows=self._rows, captured=self._captured)


def _chunk(
    chunk_id: str,
    document_id: str,
    section_path: str,
    *,
    similarity: float,
    chunk_index: int = 0,
    section_title: str = "",
):
    return vector_store.VectorChunkRecord(
        id=chunk_id,
        document_id=document_id,
        document_title=f"Doc {document_id}",
        document_type="regulation",
        document_issuer=f"Issuer {document_id}",
        source_key=document_id,
        chunk_index=chunk_index,
        section_title=section_title,
        section_path=section_path,
        page_start=1,
        page_end=1,
        text_content=chunk_id,
        token_count=10,
        language="ka",
        topics=["market_structure"],
        metadata={},
        similarity_score=similarity,
    )


def _raw_candidate_scores(candidates):
    return {
        candidate.id: float(candidate.similarity_score or 0.0)
        for candidate in candidates
    }


def test_search_chunks_pushes_filters_into_sql(monkeypatch):
    captured = {}
    rows = [
        {
            "id": "chunk-1",
            "document_id": "doc-1",
            "document_title": "Electricity Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "rules-1",
            "chunk_index": 0,
            "section_title": "Settlement",
            "section_path": "Settlement",
            "page_start": 2,
            "page_end": 2,
            "text_content": "Specific balancing settlement rule.",
            "token_count": 10,
            "language": "en",
            "topics": ["balancing_price"],
            "metadata": {"source_key": "rules-1"},
            "similarity_score": 0.91,
        }
    ]
    monkeypatch.setattr(vector_store, "ENGINE", _FakeEngine(rows=rows, captured=captured))
    store = vector_store.KnowledgeVectorStore()

    results = store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(
            preferred_topics=["balancing_price"],
            languages=["en", "ka"],
            document_types=["regulation"],
            issuers=["GNERC"],
        ),
        top_k=2,
        candidate_k=6,
        embedding_identity="embedding-v1:test",
    )

    sql = captured["sql"].lower()
    # preferred_topics are now a soft scoring boost, NOT a hard SQL filter
    assert "jsonb_array_elements_text" not in sql
    assert "c.language in" in sql
    assert "d.document_type in" in sql
    assert "d.issuer in" in sql
    assert "vector_embedding_identity" in sql
    assert (
        captured["params"]["embedding_identity"]
        == "embedding-v1:test"
    )
    assert results[0].document_issuer == "GNERC"


def test_search_chunks_rejects_wrong_embedding_dimension():
    store = vector_store.KnowledgeVectorStore()
    with pytest.raises(ValueError):
        store.search_chunks(query_embedding=[0.1, 0.2, 0.3])


def test_search_lexical_chunks_uses_bound_full_text_query_and_filters(
    monkeypatch,
):
    captured = {}
    rows = [
        {
            "id": "chunk-lexical",
            "document_id": "doc-capacity",
            "document_title": "Capacity Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "capacity-market-rules",
            "chunk_index": 0,
            "section_title": "Capacity market participants",
            "section_path": "Capacity market participants",
            "page_start": 1,
            "page_end": 1,
            "text_content": "Capacity market obligations.",
            "token_count": 10,
            "language": "en",
            "topics": ["market_structure"],
            "metadata": {},
            "lexical_score": 0.72,
        }
    ]
    monkeypatch.setattr(
        vector_store,
        "ENGINE",
        _FakeEngine(rows=rows, captured=captured),
    )
    query_text = (
        '"capacity market" OR "export"); '
        "drop table knowledge.documents; --"
    )

    results = vector_store.KnowledgeVectorStore().search_lexical_chunks(
        query_text=query_text,
        filters=VectorRetrievalFilters(
            languages=["en"],
            document_types=["regulation"],
            issuers=["GNERC"],
        ),
        candidate_k=7,
        embedding_identity="embedding-v1:test",
    )

    sql = captured["sql"].lower()
    assert "websearch_to_tsquery" in sql
    assert "'pg_catalog.simple'" in sql
    assert "ts_rank_cd" in sql
    assert "@@" in sql
    assert "c.language in" in sql
    assert "d.document_type in" in sql
    assert "d.issuer in" in sql
    assert "vector_embedding_identity" in sql
    assert query_text not in captured["sql"]
    assert captured["params"]["lexical_query"] == query_text
    assert captured["params"]["candidate_k"] == 7
    assert (
        captured["params"]["embedding_identity"]
        == "embedding-v1:test"
    )
    assert [result.id for result in results] == ["chunk-lexical"]
    assert results[0].similarity_score is None


def test_search_lexical_chunks_skips_blank_query_without_database_access(
    monkeypatch,
):
    class _ExplosiveEngine:
        def begin(self):
            raise AssertionError("blank lexical query must not touch database")

    monkeypatch.setattr(vector_store, "ENGINE", _ExplosiveEngine())

    results = vector_store.KnowledgeVectorStore().search_lexical_chunks(
        query_text="  ",
        candidate_k=4,
    )

    assert results == []


def test_search_chunks_applies_minimum_similarity_to_raw_cosine(monkeypatch):
    rows = [
        {
            "id": "chunk-weak-keyword",
            "document_id": "doc-capacity",
            "document_title": "Capacity Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "capacity-market-rules",
            "chunk_index": 0,
            "section_title": "Capacity market participants",
            "section_path": "Capacity market participants",
            "page_start": 1,
            "page_end": 1,
            "text_content": "Capacity market obligations.",
            "token_count": 10,
            "language": "en",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.15,
        }
    ]
    monkeypatch.setattr(
        vector_store,
        "ENGINE",
        _FakeEngine(rows=rows, captured={}),
    )

    results = vector_store.KnowledgeVectorStore().search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(
            preferred_topics=["market_structure"],
            boost_terms=["capacity market", "capacity"],
        ),
        top_k=1,
        candidate_k=4,
        min_similarity=0.2,
    )

    assert results == []


def test_candidate_retrieval_score_keeps_lexical_reranking_bounded():
    semantic_match = _chunk(
        "semantic-match",
        "doc-semantic",
        "Unrelated heading",
        similarity=0.80,
    )
    lexical_match = _chunk(
        "capacity",
        "capacity-market-rules",
        "Capacity market rules",
        similarity=0.40,
        section_title="Capacity market rules",
    )
    filters = VectorRetrievalFilters(
        boost_terms=["capacity", "rules"],
    )

    semantic_score = vector_store._candidate_retrieval_score(
        semantic_match,
        filters=filters,
    )
    lexical_score = vector_store._candidate_retrieval_score(
        lexical_match,
        filters=filters,
    )

    assert lexical_score == pytest.approx(0.40 * 1.30)
    assert semantic_score > lexical_score


def test_search_chunks_computes_each_candidate_score_once(monkeypatch):
    rows = [
        {
            "id": f"chunk-{index}",
            "document_id": f"doc-{index}",
            "document_title": f"Document {index}",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": f"document-{index}",
            "chunk_index": 0,
            "section_title": f"Section {index}",
            "section_path": f"Section {index}",
            "page_start": 1,
            "page_end": 1,
            "text_content": "Capacity market obligations.",
            "token_count": 10,
            "language": "en",
            "topics": ["market_structure"],
            "metadata": {"index": index},
            "similarity_score": 0.80 - (index * 0.05),
        }
        for index in range(3)
    ]
    monkeypatch.setattr(
        vector_store,
        "ENGINE",
        _FakeEngine(rows=rows, captured={}),
    )
    original_score = vector_store._candidate_retrieval_score
    score_calls: list[str] = []

    def _counted_score(candidate, *, filters):
        score_calls.append(candidate.id)
        return original_score(candidate, filters=filters)

    monkeypatch.setattr(
        vector_store,
        "_candidate_retrieval_score",
        _counted_score,
    )

    vector_store.KnowledgeVectorStore().search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(
            preferred_topics=["market_structure"],
            boost_terms=["capacity"],
        ),
        top_k=2,
        candidate_k=3,
    )

    assert sorted(score_calls) == ["chunk-0", "chunk-1", "chunk-2"]


def test_search_chunks_prefers_document_diversity_for_competitive_candidates(monkeypatch):
    captured = {}
    rows = [
        {
            "id": "chunk-1",
            "document_id": "doc-a",
            "document_title": "Doc A",
            "document_type": "regulation",
            "document_issuer": "Issuer A",
            "source_key": "doc-a",
            "chunk_index": 0,
            "section_title": "A1",
            "section_path": "A1",
            "page_start": 1,
            "page_end": 1,
            "text_content": "A1",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.93,
        },
        {
            "id": "chunk-2",
            "document_id": "doc-a",
            "document_title": "Doc A",
            "document_type": "regulation",
            "document_issuer": "Issuer A",
            "source_key": "doc-a",
            "chunk_index": 1,
            "section_title": "A2",
            "section_path": "A2",
            "page_start": 2,
            "page_end": 2,
            "text_content": "A2",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.91,
        },
        {
            "id": "chunk-3",
            "document_id": "doc-a",
            "document_title": "Doc A",
            "document_type": "regulation",
            "document_issuer": "Issuer A",
            "source_key": "doc-a",
            "chunk_index": 2,
            "section_title": "A3",
            "section_path": "A3",
            "page_start": 3,
            "page_end": 3,
            "text_content": "A3",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.90,
        },
        {
            "id": "chunk-4",
            "document_id": "doc-b",
            "document_title": "Doc B",
            "document_type": "regulation",
            "document_issuer": "Issuer B",
            "source_key": "doc-b",
            "chunk_index": 0,
            "section_title": "B1",
            "section_path": "B1",
            "page_start": 1,
            "page_end": 1,
            "text_content": "B1",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.89,
        },
    ]
    monkeypatch.setattr(vector_store, "ENGINE", _FakeEngine(rows=rows, captured=captured))
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_DOCUMENT", 2)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_DIVERSITY_SCORE_TOLERANCE", 0.08)
    store = vector_store.KnowledgeVectorStore()

    results = store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(preferred_topics=["market_structure"]),
        top_k=4,
        candidate_k=8,
    )

    assert [result.document_id for result in results] == ["doc-a", "doc-a", "doc-b", "doc-a"]


def test_search_chunks_keeps_single_document_when_other_candidates_are_weak(monkeypatch):
    captured = {}
    rows = [
        {
            "id": "chunk-1",
            "document_id": "doc-a",
            "document_title": "Doc A",
            "document_type": "regulation",
            "document_issuer": "Issuer A",
            "source_key": "doc-a",
            "chunk_index": 0,
            "section_title": "A1",
            "section_path": "A1",
            "page_start": 1,
            "page_end": 1,
            "text_content": "A1",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.95,
        },
        {
            "id": "chunk-2",
            "document_id": "doc-a",
            "document_title": "Doc A",
            "document_type": "regulation",
            "document_issuer": "Issuer A",
            "source_key": "doc-a",
            "chunk_index": 1,
            "section_title": "A2",
            "section_path": "A2",
            "page_start": 2,
            "page_end": 2,
            "text_content": "A2",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.94,
        },
        {
            "id": "chunk-3",
            "document_id": "doc-a",
            "document_title": "Doc A",
            "document_type": "regulation",
            "document_issuer": "Issuer A",
            "source_key": "doc-a",
            "chunk_index": 2,
            "section_title": "A3",
            "section_path": "A3",
            "page_start": 3,
            "page_end": 3,
            "text_content": "A3",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.93,
        },
        {
            "id": "chunk-4",
            "document_id": "doc-b",
            "document_title": "Doc B",
            "document_type": "regulation",
            "document_issuer": "Issuer B",
            "source_key": "doc-b",
            "chunk_index": 0,
            "section_title": "B1",
            "section_path": "B1",
            "page_start": 1,
            "page_end": 1,
            "text_content": "B1",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.30,
        },
    ]
    monkeypatch.setattr(vector_store, "ENGINE", _FakeEngine(rows=rows, captured=captured))
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_DOCUMENT", 2)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_DIVERSITY_SCORE_TOLERANCE", 0.08)
    store = vector_store.KnowledgeVectorStore()

    results = store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(preferred_topics=["market_structure"]),
        top_k=4,
        candidate_k=8,
    )

    assert [result.document_id for result in results] == ["doc-a", "doc-a", "doc-a"]


def test_apply_document_diversity_caps_same_section_in_competitive_selection(monkeypatch):
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_DOCUMENT", 3)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_SECTION", 1)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_DIVERSITY_SCORE_TOLERANCE", 0.08)

    candidates = [
        _chunk("chunk-1", "doc-a", "Section A", similarity=0.95, chunk_index=0, section_title="Section A"),
        _chunk("chunk-2", "doc-a", "Section A", similarity=0.94, chunk_index=1, section_title="Section A"),
        _chunk("chunk-3", "doc-a", "Section B", similarity=0.93, chunk_index=2, section_title="Section B"),
        _chunk("chunk-4", "doc-b", "Section C", similarity=0.92, chunk_index=0, section_title="Section C"),
    ]

    results = vector_store.apply_document_diversity(
        candidates,
        top_k=4,
        candidate_scores=_raw_candidate_scores(candidates),
    )

    assert [result.id for result in results[:3]] == ["chunk-1", "chunk-3", "chunk-4"]
    assert results[3].id == "chunk-2"


def test_apply_document_diversity_allows_multiple_sections_in_dominant_document(monkeypatch):
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_DOCUMENT", 2)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_SECTION", 1)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_DIVERSITY_SCORE_TOLERANCE", 0.08)

    candidates = [
        _chunk("chunk-1", "doc-a", "Section A", similarity=0.95, chunk_index=0, section_title="Section A"),
        _chunk("chunk-2", "doc-a", "Section B", similarity=0.94, chunk_index=1, section_title="Section B"),
        _chunk("chunk-3", "doc-a", "Section C", similarity=0.93, chunk_index=2, section_title="Section C"),
        _chunk("chunk-4", "doc-b", "Section D", similarity=0.30, chunk_index=0, section_title="Section D"),
    ]

    results = vector_store.apply_document_diversity(
        candidates,
        top_k=4,
        candidate_scores=_raw_candidate_scores(candidates),
    )

    assert [result.id for result in results] == ["chunk-1", "chunk-2", "chunk-3"]


@pytest.mark.parametrize("top_k, expected", [
    (4, ["law", "rules-3", "rules-4", "concept"]),
    # "far" is ranked high too, but it is not as close to the question as the law.
    (7, ["law", "rules-3", "rules-3b", "rules-4", "rules-5", "concept"]),
])
def test_the_places_a_dominant_document_leaves_empty_go_to_the_others(monkeypatch, top_k, expected):
    """"Georgia" in a question matches the title "Law of Georgia". One passage of that law then came first, its document
    counted as the dominant one, and the 53 others were left out: the answer said that there are no rules."""
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_DOCUMENT", 2)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_SECTION", 1)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_DIVERSITY_SCORE_TOLERANCE", 0.08)

    candidates = [
        _chunk("law", "law", "16", similarity=0.699),
        _chunk("rules-3", "rules", "3", similarity=0.771),
        _chunk("rules-3b", "rules", "3", similarity=0.766),
        _chunk("rules-4", "rules", "4", similarity=0.764),
        _chunk("rules-5", "rules", "5", similarity=0.763),
        _chunk("concept", "concept", "17", similarity=0.713),
        _chunk("far", "notes", "1", similarity=0.5),
    ]
    scores = dict(zip([c.id for c in candidates], (1.013, 0.886, 0.881, 0.879, 0.878, 0.873, 0.87)))

    results = vector_store.apply_document_diversity(candidates, top_k=top_k, candidate_scores=scores)

    # The others are chosen by the usual limits per document and article.
    assert [chunk.id for chunk in results] == expected


def test_apply_document_diversity_missing_section_metadata_uses_unique_chunk_key(monkeypatch):
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_DOCUMENT", 3)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_SECTION", 1)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_DIVERSITY_SCORE_TOLERANCE", 0.08)

    candidates = [
        _chunk("chunk-1", "doc-a", "", similarity=0.95, chunk_index=0),
        _chunk("chunk-2", "doc-a", "", similarity=0.94, chunk_index=1),
        _chunk("chunk-3", "doc-a", "", similarity=0.93, chunk_index=2),
    ]

    results = vector_store.apply_document_diversity(
        candidates,
        top_k=3,
        candidate_scores=_raw_candidate_scores(candidates),
    )

    assert [result.id for result in results] == ["chunk-1", "chunk-2", "chunk-3"]


def test_apply_document_diversity_backfill_prefers_unseen_sections_before_repeats(monkeypatch):
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_DOCUMENT", 3)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_MAX_CHUNKS_PER_SECTION", 1)
    monkeypatch.setattr(vector_store, "VECTOR_KNOWLEDGE_DIVERSITY_SCORE_TOLERANCE", 0.08)

    candidates = [
        _chunk("chunk-1", "doc-a", "Section A", similarity=0.95, chunk_index=0, section_title="Section A"),
        _chunk("chunk-2", "doc-a", "Section A", similarity=0.94, chunk_index=1, section_title="Section A"),
        _chunk("chunk-3", "doc-b", "Section B", similarity=0.93, chunk_index=0, section_title="Section B"),
        _chunk("chunk-4", "doc-a", "Section C", similarity=0.70, chunk_index=2, section_title="Section C"),
    ]

    results = vector_store.apply_document_diversity(
        candidates,
        top_k=4,
        candidate_scores=_raw_candidate_scores(candidates),
    )

    assert [result.id for result in results] == ["chunk-1", "chunk-3", "chunk-4", "chunk-2"]


def test_search_chunks_reranks_capacity_market_title_match(monkeypatch):
    captured = {}
    rows = [
        {
            "id": "chunk-1",
            "document_id": "doc-day-ahead",
            "document_title": "Electricity Day-Ahead and Intraday Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "day-ahead-rules",
            "chunk_index": 0,
            "section_title": "Trading procedures",
            "section_path": "Trading procedures",
            "page_start": 1,
            "page_end": 1,
            "text_content": "Day-ahead trading procedures.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.89,
        },
        {
            "id": "chunk-2",
            "document_id": "doc-capacity",
            "document_title": "Electricity Capacity Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "capacity-market-rules",
            "chunk_index": 0,
            "section_title": "Market participants",
            "section_path": "Market participants",
            "page_start": 1,
            "page_end": 1,
            "text_content": "Capacity market participants and obligations.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.84,
        },
    ]
    monkeypatch.setattr(vector_store, "ENGINE", _FakeEngine(rows=rows, captured=captured))
    store = vector_store.KnowledgeVectorStore()

    results = store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(
            preferred_topics=["market_structure"],
            boost_terms=["capacity market", "capacity"],
        ),
        top_k=2,
        candidate_k=4,
    )

    assert results[0].document_id == "doc-capacity"


def test_search_chunks_reranks_export_section_match(monkeypatch):
    captured = {}
    rows = [
        {
            "id": "chunk-1",
            "document_id": "doc-day-ahead",
            "document_title": "Electricity Day-Ahead and Intraday Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "day-ahead-rules",
            "chunk_index": 0,
            "section_title": "General market operations",
            "section_path": "General market operations",
            "page_start": 1,
            "page_end": 1,
            "text_content": "General market operations.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.87,
        },
        {
            "id": "chunk-2",
            "document_id": "doc-transitory",
            "document_title": "Transitory Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "transitory-market-rules",
            "chunk_index": 0,
            "section_title": "Export procedures and cross-border trade",
            "section_path": "Export procedures and cross-border trade",
            "page_start": 3,
            "page_end": 3,
            "text_content": "Electricity export requires defined cross-border procedures.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.82,
        },
    ]
    monkeypatch.setattr(vector_store, "ENGINE", _FakeEngine(rows=rows, captured=captured))
    store = vector_store.KnowledgeVectorStore()

    results = store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(
            preferred_topics=["market_structure"],
            boost_terms=["export", "cross-border", "interconnection"],
        ),
        top_k=2,
        candidate_k=4,
    )

    assert results[0].document_id == "doc-transitory"


def test_search_chunks_reranks_balancing_buyers_match(monkeypatch):
    captured = {}
    rows = [
        {
            "id": "chunk-1",
            "document_id": "doc-day-ahead",
            "document_title": "Electricity Day-Ahead and Intraday Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "day-ahead-rules",
            "chunk_index": 0,
            "section_title": "Exchange registration",
            "section_path": "Exchange registration",
            "page_start": 1,
            "page_end": 1,
            "text_content": "Registration and exchange trading rules.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.88,
        },
        {
            "id": "chunk-2",
            "document_id": "doc-capacity",
            "document_title": "Electricity Capacity Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "capacity-market-rules",
            "chunk_index": 0,
            "section_title": "Buyers of balancing electricity",
            "section_path": "Buyers of balancing electricity",
            "page_start": 2,
            "page_end": 2,
            "text_content": "The buyers of balancing electricity are defined in this section.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.81,
        },
    ]
    monkeypatch.setattr(vector_store, "ENGINE", _FakeEngine(rows=rows, captured=captured))
    store = vector_store.KnowledgeVectorStore()

    results = store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(
            preferred_topics=["market_structure"],
            boost_terms=["balancing", "buyers", "buyer"],
        ),
        top_k=2,
        candidate_k=4,
    )

    assert results[0].document_id == "doc-capacity"


def test_search_chunks_reranks_market_concept_reference_for_market_design_queries(monkeypatch):
    captured = {}
    rows = [
        {
            "id": "chunk-1",
            "document_id": "doc-transitory",
            "document_title": "General Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "general-market-rules",
            "chunk_index": 0,
            "section_title": "General market operation",
            "section_path": "General market operation",
            "page_start": 1,
            "page_end": 1,
            "text_content": "General market rules.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.87,
        },
        {
            "id": "chunk-2",
            "document_id": "doc-rules",
            "document_title": "Electricity (Capacity) Market Rules",
            "document_type": "regulation",
            "document_issuer": "GNERC",
            "source_key": "capacity-market-rules",
            "chunk_index": 0,
            "section_title": "Scope of regulation",
            "section_path": "Scope of regulation",
            "page_start": 1,
            "page_end": 1,
            "text_content": "Trading is regulated by the approved market model concept.",
            "token_count": 10,
            "language": "ka",
            "topics": ["market_structure"],
            "metadata": {},
            "similarity_score": 0.81,
        },
    ]
    monkeypatch.setattr(vector_store, "ENGINE", _FakeEngine(rows=rows, captured=captured))
    store = vector_store.KnowledgeVectorStore()

    results = store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(
            preferred_topics=["market_design", "electricity_market_transitory_model"],
            boost_terms=["transitory"],
        ),
        top_k=2,
        candidate_k=4,
    )

    assert results[0].document_id == "doc-rules"


# ---------------------------------------------------------------------------
# Phase B.1 — cross-reference contract + row materialiser
# ---------------------------------------------------------------------------


def test_chunk_reference_validates_minimum_fields():
    """``ChunkReference`` is strict: empty number rejected, unknown kinds
    rejected. The parser (Phase B.2) is the only intended producer; the
    contract pin protects against silent corruption from other writers."""
    from contracts.vector_knowledge import ChunkReference, ChunkReferenceKind

    ok = ChunkReference(
        kind=ChunkReferenceKind.article,
        number="14",
        sub_kind="paragraph",
        sub_number="7",
        raw_text="მე-14 მუხლის მე-7 პუნქტი",
    )
    assert ok.kind == ChunkReferenceKind.article
    assert ok.number == "14"

    # Empty number is rejected.
    with pytest.raises(ValueError):
        ChunkReference(kind=ChunkReferenceKind.article, number="")

    # Unknown kind is rejected (pydantic enum coercion).
    with pytest.raises(ValueError):
        ChunkReference(kind="paragraph", number="7")  # type: ignore[arg-type]


def test_chunk_reference_serialises_to_json_safe_dict():
    """``outgoing_refs`` is stored as JSONB; the round-trip via
    ``model_dump(mode="json")`` must produce dicts the store can write
    with ``json.dumps``."""
    import json as _json

    from contracts.vector_knowledge import ChunkReference, ChunkReferenceKind

    ref = ChunkReference(
        kind=ChunkReferenceKind.article,
        number="14.7",
        raw_text="14.7 მუხლი",
    )
    dumped = ref.model_dump(mode="json")
    # Must serialise without raising.
    _json.dumps([dumped])
    assert dumped["kind"] == "article"
    assert dumped["number"] == "14.7"


def test_row_to_chunk_record_populates_new_fields():
    """The helper that materialises SELECT rows must surface the Phase B.1
    columns onto the record. Without this, downstream consumers (Phase B.3
    resolver) can't see article_number / outgoing_refs."""
    row = {
        "id": "c-1",
        "document_id": "doc-A",
        "document_title": "Electricity (Capacity) Market Rules",
        "document_type": "regulation",
        "document_issuer": "GNERC",
        "source_key": "ecmr",
        "chunk_index": 5,
        "section_title": "მუხლი 14",
        "section_path": "თავი IV / მუხლი 14",
        "article_number": "14",
        "chapter_number": "IV",
        "parent_chapter": "IV",
        "section_kind": "article",
        "outgoing_refs": [
            {"kind": "article", "number": "8.1", "raw_text": "მე-8.1 მუხლი"},
        ],
        "page_start": None,
        "page_end": None,
        "text_content": "Body of article 14.",
        "token_count": 12,
        "language": "ka",
        "topics": ["market_structure"],
        "metadata": {},
    }
    out = vector_store._row_to_chunk_record(row, similarity_score=0.87)

    assert out.article_number == "14"
    assert out.chapter_number == "IV"
    assert out.parent_chapter == "IV"
    assert out.section_kind == "article"
    assert len(out.outgoing_refs) == 1
    assert out.outgoing_refs[0].number == "8.1"
    assert out.similarity_score == 0.87


def test_row_to_chunk_record_tolerates_legacy_pre_migration_rows():
    """Rows produced before the B.1 ALTER TABLE landed will not have the new
    keys. The materialiser must produce a valid record with empty defaults
    — never raise — so existing deployments keep retrieving while the
    migration rolls out."""
    legacy_row = {
        "id": "c-legacy",
        "document_id": "doc-A",
        "document_title": "Old Doc",
        "document_type": "regulation",
        "document_issuer": "",
        "source_key": "old",
        "chunk_index": 0,
        "section_title": "Intro",
        "section_path": "Intro",
        # article_number, chapter_number, parent_chapter, section_kind,
        # outgoing_refs all absent.
        "page_start": None,
        "page_end": None,
        "text_content": "Pre-migration chunk text.",
        "token_count": 5,
        "language": "ka",
        "topics": [],
        "metadata": {},
    }
    out = vector_store._row_to_chunk_record(legacy_row, similarity_score=None)

    assert out.article_number == ""
    assert out.chapter_number == ""
    assert out.parent_chapter == ""
    assert out.section_kind == ""
    assert out.outgoing_refs == []
    assert out.similarity_score is None


def test_parse_outgoing_refs_handles_none_string_and_malformed():
    """The JSONB column may arrive as None (legacy), a JSON string (some
    drivers), or a malformed list (operator error in a manual update).
    Round-trip semantics must stay forgiving — drop bad entries, return
    the good ones."""
    from contracts.vector_knowledge import ChunkReferenceKind

    assert vector_store._parse_outgoing_refs(None) == []
    assert vector_store._parse_outgoing_refs([]) == []
    # JSON-string form (some drivers return this for jsonb columns).
    refs = vector_store._parse_outgoing_refs(
        '[{"kind": "article", "number": "14", "raw_text": "მუხლი 14"}]'
    )
    assert len(refs) == 1
    assert refs[0].kind == ChunkReferenceKind.article
    # Malformed entry mixed with a valid one — drop the bad, keep the good.
    refs = vector_store._parse_outgoing_refs(
        [
            {"this": "is", "garbage": True},  # missing required fields
            {"kind": "chapter", "number": "IV", "raw_text": "თავი IV"},
        ]
    )
    assert len(refs) == 1
    assert refs[0].kind == ChunkReferenceKind.chapter
    assert refs[0].number == "IV"


def test_document_upsert_preserves_vector_identity_metadata(monkeypatch):
    captured = {}

    class _ScalarResult:
        def scalar_one(self):
            return "11111111-1111-1111-1111-111111111111"

    class _CapturingConnection(_FakeConnection):
        def execute(self, sql, params):
            captured["sql"] = str(sql)
            captured["params"] = dict(params)
            return _ScalarResult()

    class _CapturingEngine(_FakeEngine):
        def begin(self):
            return _CapturingConnection(
                rows=self._rows,
                captured=self._captured,
            )

    monkeypatch.setattr(
        vector_store,
        "ENGINE",
        _CapturingEngine(rows=[], captured={}),
    )
    store = vector_store.KnowledgeVectorStore()

    store.upsert_document(
        vector_store.DocumentRegistration(
            source_key="rules",
            title="Rules",
            metadata={"country": "georgia"},
        )
    )

    sql = captured["sql"]
    assert "vector_embedding_identity" in sql
    assert "vector_embedding_profile" in sql
    assert "documents.metadata" in sql


def test_replace_document_chunks_emits_new_columns_in_insert(monkeypatch):
    """The INSERT path must wire the new Phase B.1 columns through with the
    structural defaults filled in. Capturing the SQL statement and one set
    of params is enough — the rest is plain templating."""
    captured = {"sql": "", "params": {}}

    class _CapturingConnection(_FakeConnection):
        def execute(self, sql, params):
            # First call is the DELETE (no params dict for our purposes),
            # second is the first INSERT. We capture the INSERT.
            if "insert into" in str(sql).lower():
                captured["sql"] = str(sql)
                captured["params"] = dict(params)
            return _FakeMappingResult([])

    class _CapturingEngine(_FakeEngine):
        def begin(self):
            return _CapturingConnection(rows=self._rows, captured=self._captured)

    monkeypatch.setattr(vector_store, "ENGINE", _CapturingEngine(rows=[], captured=captured))
    # Force the column-presence probe to True so the test exercises the
    # post-migration INSERT shape. (Tests for the legacy-shape fallback
    # live below.)
    monkeypatch.setattr(vector_store, "_phase_b1_columns_present", True)

    store = vector_store.KnowledgeVectorStore()
    chunk = vector_store.ChunkIngestRecord(
        chunk_index=0,
        text_content="Article 14 body.",
        section_title="მუხლი 14",
        article_number="14",
        chapter_number="IV",
        parent_chapter="IV",
        section_kind="article",
        outgoing_refs=[],
    )
    store.replace_document_chunks(
        document_id="11111111-1111-1111-1111-111111111111",
        source_key="src",
        chunks=[chunk],
        embeddings=[[0.0] * 1536],
        embedding_identity="embedding-v1:test",
        embedding_profile="retrieval_document_query_v1",
    )

    assert "article_number" in captured["sql"]
    assert "chapter_number" in captured["sql"]
    assert "outgoing_refs" in captured["sql"]
    assert captured["params"]["article_number"] == "14"
    assert captured["params"]["chapter_number"] == "IV"
    assert captured["params"]["section_kind"] == "article"
    # outgoing_refs serialised as a JSON string (cast(:outgoing_refs as jsonb)).
    assert captured["params"]["outgoing_refs"] == "[]"


def test_replace_document_chunks_marks_embedding_identity_atomically(
    monkeypatch,
):
    statements = []

    class _CapturingConnection(_FakeConnection):
        def execute(self, sql, params):
            statements.append((str(sql), dict(params)))
            return _FakeMappingResult([])

    class _CapturingEngine(_FakeEngine):
        def begin(self):
            return _CapturingConnection(
                rows=self._rows,
                captured=self._captured,
            )

    monkeypatch.setattr(
        vector_store,
        "ENGINE",
        _CapturingEngine(rows=[], captured={}),
    )
    monkeypatch.setattr(
        vector_store,
        "_phase_b1_columns_present",
        True,
    )
    store = vector_store.KnowledgeVectorStore()

    store.replace_document_chunks(
        document_id="11111111-1111-1111-1111-111111111111",
        source_key="src",
        chunks=[
            vector_store.ChunkIngestRecord(
                chunk_index=0,
                text_content="Article body.",
            )
        ],
        embeddings=[[0.0] * 1536],
        embedding_identity="embedding-v1:test",
        embedding_profile="retrieval_document_query_v1",
    )

    identity_sql, identity_params = statements[-1]
    assert "update knowledge.documents" in identity_sql.lower()
    assert "vector_embedding_identity" in identity_sql
    assert identity_params == {
        "document_id": "11111111-1111-1111-1111-111111111111",
        "embedding_identity": "embedding-v1:test",
        "embedding_profile": "retrieval_document_query_v1",
    }


def test_select_omits_phase_b1_columns_when_migration_not_applied(monkeypatch):
    """When the Phase B.1 columns are absent (migration not yet applied),
    the SELECT must NOT reference them — otherwise the SQL crashes with
    ``column c.article_number does not exist`` and every vector retrieval
    returns an empty error bundle.  Regression pin for the 2026-05-14
    production incident."""
    captured = {"sql": "", "params": {}}

    class _CapturingConnection(_FakeConnection):
        def execute(self, sql, params):
            captured["sql"] = str(sql)
            captured["params"] = dict(params)
            return _FakeMappingResult([])

    class _CapturingEngine(_FakeEngine):
        def begin(self):
            return _CapturingConnection(rows=self._rows, captured=self._captured)

    monkeypatch.setattr(vector_store, "ENGINE", _CapturingEngine(rows=[], captured=captured))
    # Force the column-presence cache to False (simulating an un-migrated DB).
    monkeypatch.setattr(vector_store, "_phase_b1_columns_present", False)

    store = vector_store.KnowledgeVectorStore()
    store.search_chunks(
        query_embedding=[0.1] * 1536,
        filters=VectorRetrievalFilters(),
        top_k=2,
        candidate_k=4,
    )

    # None of the Phase B.1 columns appear in the SELECT.
    assert "article_number" not in captured["sql"]
    assert "chapter_number" not in captured["sql"]
    assert "parent_chapter" not in captured["sql"]
    assert "section_kind" not in captured["sql"]
    assert "outgoing_refs" not in captured["sql"]
    # Existing columns still selected.
    assert "section_title" in captured["sql"]
    assert "embedding <=> cast" in captured["sql"]


def test_fetch_chunks_by_article_returns_empty_when_migration_not_applied(monkeypatch):
    """``fetch_chunks_by_article`` is meaningless without the article_number
    column.  Must short-circuit to ``[]`` so the Phase B.3 resolver
    degrades gracefully to pre-Phase-B behaviour."""
    monkeypatch.setattr(vector_store, "_phase_b1_columns_present", False)

    store = vector_store.KnowledgeVectorStore()
    result = store.fetch_chunks_by_article([("doc-A", "14")])
    assert result == []


def test_insert_uses_legacy_shape_when_migration_not_applied(monkeypatch):
    """Re-ingestion against an un-migrated DB must use the pre-Phase-B
    INSERT shape so the chunk lands without crashing.  Phase B.2
    structural fields aren't persisted in this case — acceptable degraded
    behaviour while the migration is still pending."""
    captured = {"sql": "", "params": {}}

    class _CapturingConnection(_FakeConnection):
        def execute(self, sql, params):
            sql_str = str(sql)
            if "insert into" in sql_str.lower():
                captured["sql"] = sql_str
                captured["params"] = dict(params)
            return _FakeMappingResult([])

    class _CapturingEngine(_FakeEngine):
        def begin(self):
            return _CapturingConnection(rows=self._rows, captured=self._captured)

    monkeypatch.setattr(vector_store, "ENGINE", _CapturingEngine(rows=[], captured=captured))
    monkeypatch.setattr(vector_store, "_phase_b1_columns_present", False)

    store = vector_store.KnowledgeVectorStore()
    chunk = vector_store.ChunkIngestRecord(
        chunk_index=0,
        text_content="Body of article 14.",
        section_title="მუხლი 14",
        article_number="14",
        outgoing_refs=[],
    )
    store.replace_document_chunks(
        document_id="11111111-1111-1111-1111-111111111111",
        source_key="src",
        chunks=[chunk],
        embeddings=[[0.0] * 1536],
    )

    # New columns absent from the INSERT.
    assert "article_number" not in captured["sql"]
    assert "outgoing_refs" not in captured["sql"]
    # Required pre-Phase-B fields still present.
    assert "chunk_index" in captured["sql"]
    assert "text_content" in captured["sql"]
    assert "embedding" in captured["sql"]
