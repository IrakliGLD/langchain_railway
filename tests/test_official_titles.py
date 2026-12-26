"""A law is called by its official name in every answer.

The index holds an English title made for the Georgian texts. Georgian answers
translated it back: „გარდამავალი ელექტროენერგიის ბაზრის წესები", a law that
does not exist (2026-12-26).
"""
from __future__ import annotations

import os

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import re
from pathlib import Path

import pytest

import ingest_all_documents
from contracts.vector_knowledge import VectorChunkRecord
from knowledge.library_documents import OFFICIAL_TITLES, document_label
from knowledge.vector_retrieval import _format_chunk_header

DOCS = Path(ingest_all_documents.DOCS_DIR)


@pytest.mark.parametrize("spec", ingest_all_documents.DOCUMENTS, ids=lambda spec: spec.source_key)
def test_every_registered_law_has_the_title_its_own_text_carries(spec):
    title = OFFICIAL_TITLES[spec.source_key]
    headings = [
        re.sub(r"^#+\s*", "", line).strip()
        for line in (DOCS / spec.filename).read_text(encoding="utf-8").splitlines()[:12]
        if line.startswith("#")
    ]
    assert title.georgian in headings
    assert title.english and title.english.isascii()


def _chunk(source_key, title):
    return VectorChunkRecord(id="1", document_id="d", source_key=source_key, document_title=title, text_content="x")


def test_a_passage_shows_the_official_title_in_both_languages():
    header = _format_chunk_header(_chunk("transitory_market_rules", "Transitory Electricity Market Rules"), index=1)
    assert header.startswith("[1] ელექტროენერგიის (სიმძლავრის) ბაზრის წესები / Electricity (Capacity) Market Rules")
    assert "Transitory" not in header


def test_a_document_outside_the_register_keeps_its_own_title():
    assert document_label(_chunk("uploaded", "Annual report")) == "Annual report"
    assert document_label(_chunk("uploaded", "")) == "uploaded"


def test_the_notes_use_the_same_english_names():
    notes = "\n".join(p.read_text(encoding="utf-8") for p in (DOCS.parent / "knowledge").glob("*.md"))
    for key in ("market_concept_design", "transitory_market_rules"):
        assert OFFICIAL_TITLES[key].english in notes
