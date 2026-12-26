"""The service answers only from sealed legal texts that are in force today.

Production also holds the texts from before sealed revisions. They stay stored
so that the previous release can still be restored, and must not be mixed in.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from datetime import date
from types import SimpleNamespace

import pytest

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from knowledge import revisions, vector_store  # noqa: E402
from knowledge.vector_embeddings import embedding_index_identity  # noqa: E402

#: The mark that production's five texts carry (published on 2026-12-24).
PUBLISHED = "embedding-v1:2bede418d26b9e"


class _Result:
    def mappings(self):
        return self

    def all(self):
        return []

    def scalar_one(self):
        return 5


@pytest.fixture
def statements(monkeypatch):
    sent = []

    class Connection:
        def execute(self, sql, params=None):
            sent.append((sql, dict(params or {})))
            return _Result()

    @contextmanager
    def connection(*args, **kwargs):
        yield Connection()

    monkeypatch.setattr(vector_store, "database_connection", connection)
    monkeypatch.setattr(vector_store, "_resolve_engine", lambda: None)
    monkeypatch.setattr(vector_store, "_check_phase_b1_columns_present", lambda: True)
    monkeypatch.setattr(revisions, "today", lambda: date(2026, 12, 24))
    return sent


READS = {
    "by meaning": lambda s: s.search_chunks(query_embedding=[0.1] * 1536, embedding_identity=PUBLISHED),
    "by words": lambda s: s.search_lexical_chunks(query_text="ბაზრის ოპერატორი", candidate_k=5, embedding_identity=PUBLISHED),
    "neighbours": lambda s: s.fetch_chunks_by_index([("00000000-0000-0000-0000-000000000001", 1)]),
    "cited articles": lambda s: s.fetch_chunks_by_article([("00000000-0000-0000-0000-000000000001", "5")]),
    "definitions": lambda s: s.fetch_definition_chunks(),
    "count": lambda s: s.count_active_documents(),
}


@pytest.mark.parametrize("read", READS.values(), ids=READS.keys())
def test_every_read_admits_only_sealed_texts_in_force_today(statements, read):
    read(vector_store.KnowledgeVectorStore())

    (sql, params), = [(s, p) for s, p in statements if "documents d" in str(s)]
    assert revisions.VISIBLE in str(sql)
    assert params["revision_start"] == params["revision_end"] == date(2026, 12, 24)
    assert {"revision_start", "revision_end"} <= set(sql.compile().params)


@pytest.mark.parametrize("name", ["by meaning", "by words", "neighbours", "cited articles", "definitions"])
def test_the_source_is_the_stable_name_and_not_the_revision_number(statements, name):
    READS[name](vector_store.KnowledgeVectorStore())

    sql = next(str(s) for s, _ in statements if "documents d" in str(s))
    assert "d.logical_key as source_key" in sql
    assert "d.source_key as source_key" not in sql


def test_the_live_settings_look_for_the_mark_of_the_published_texts():
    live = SimpleNamespace(
        _provider_name="gemini", _model="gemini-embedding-001", _expected_dimension=1536,
        _normalization_version="v1", _corpus_version="v1", _task_profile="legacy",
    )

    assert embedding_index_identity(live) == PUBLISHED
