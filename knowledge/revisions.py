"""Which stored legal texts the service may use."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone


def today():
    """The date in Georgia, where the rules take effect."""
    return datetime.now(timezone(timedelta(hours=4))).date()


def read_params():
    day = today()
    return dict(revision_start=day, revision_end=day)


# Every branch including sparse, adjacent and cross-reference reads uses this gate.
VISIBLE = """
    d.is_active = true AND NOT d.abolished
    AND d.metadata ->> 'review_status' = 'approved'
    AND d.metadata ->> 'access_scope' = 'public'
    AND d.metadata ->> 'sealed' = 'true'
    AND d.metadata ->> 'content_digest' ~ '^[a-f0-9]{64}$'
    AND d.source_key = ('revision:' || (d.metadata ->> 'revision_id'))
    AND d.metadata ->> 'vector_embedding_identity' LIKE 'embedding-v1:%'
    AND btrim(d.issuer) <> '' AND d.source_url LIKE 'https://_%'
    AND d.effective_date <= :revision_start
    AND (d.effective_end_date IS NULL OR :revision_end < d.effective_end_date)
    AND (d.metadata ->> 'retired_on' IS NULL OR :revision_end < CAST(d.metadata ->> 'retired_on' AS date))
"""
