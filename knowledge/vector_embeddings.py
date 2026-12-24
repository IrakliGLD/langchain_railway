"""Embedding providers for vector-backed knowledge retrieval."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from typing import Any, Callable, List, Literal, Protocol

from knowledge.embedding_service import resolve_gemini_embedding_backend
from utils.provider_attempts import (
    ProviderDeliveryDisposition,
    claim_provider_attempt,
    classify_provider_failure,
    extract_failure_reason,
    finish_provider_attempt,
    wrap_provider_failure,
)
from utils.request_deadline import current_request_execution_scope

log = logging.getLogger("Enai")


def _read_api_key(name: str) -> str:
    """Read an API key while tolerating quotes copied into deployment envs."""
    value = os.getenv(name, "").strip()
    if (
        len(value) >= 2
        and value[0] == value[-1]
        and value[0] in {"'", '"'}
    ):
        value = value[1:-1].strip()
    return value


def _credential_fingerprint(value: str) -> str:
    """Return a safe identifier for comparing configured credentials."""
    if not value:
        return "missing"
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


def _log_provider_identity(
    *,
    provider: str,
    model: str,
    dimension: int,
    credential_source: str,
    credential: str,
) -> None:
    log.info(
        "embedding_provider_initialized provider=%s model=%s dimension=%d "
        "credential_source=%s credential_fingerprint=%s",
        provider,
        model,
        dimension,
        credential_source,
        _credential_fingerprint(credential),
    )


def _positive_float_env(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)).strip())
    except ValueError:
        return default
    return value if value > 0 else default


def _bounded_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)).strip())
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _embedding_timeout_seconds(provider: str, stage: str) -> float:
    timeout_env = "GEMINI_TIMEOUT_SECONDS" if provider == "gemini" else "OPENAI_TIMEOUT_SECONDS"
    configured_seconds = _positive_float_env(timeout_env, 120.0)
    scope = current_request_execution_scope()
    if scope is None or scope.deadline is None:
        return configured_seconds
    return scope.deadline.bounded_timeout_seconds(
        f"provider_{provider}_{stage}",
        configured_timeout_seconds=configured_seconds,
        cleanup_allowance_ms=_bounded_int_env("ENAI_REQUEST_CLEANUP_ALLOWANCE_MS", 3000, 250, 15000),
        minimum_start_ms=_bounded_int_env("ENAI_PROVIDER_MINIMUM_START_BUDGET_MS", 500, 100, 5000),
    )


def _execute_embedding_call(provider: str, stage: str, call: Callable[[], Any]) -> Any:
    token = claim_provider_attempt(provider, stage)
    try:
        result = call()
    except Exception as error:
        disposition = classify_provider_failure(error)
        finish_provider_attempt(
            token, disposition, failure_reason=extract_failure_reason(error),
        )
        raise wrap_provider_failure(
            error,
            provider=provider,
            stage=stage,
            disposition=disposition,
        ) from error
    finish_provider_attempt(token, ProviderDeliveryDisposition.COMPLETED)
    return result


class EmbeddingProvider(Protocol):
    """Minimal embedding interface used by ingestion and retrieval."""

    def embed_documents(
        self,
        texts: List[str],
        *,
        title: str | None = None,
    ) -> List[List[float]]: ...

    def embed_query(self, text: str) -> List[float]: ...


def _expected_dimension() -> int:
    raw = os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_DIMENSION", "1536").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 1536


def _batch_size() -> int:
    raw = os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_BATCH_SIZE", "100").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 100


def _resolved_provider(value: str | None = None) -> Literal["openai", "gemini"]:
    raw = (value or os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_PROVIDER", "openai")).strip().lower()
    if raw in {"google", "gemini"}:
        return "gemini"
    if raw in {"openai", ""}:
        return "openai"
    raise RuntimeError("Unsupported VECTOR_KNOWLEDGE_EMBEDDING_PROVIDER. Expected 'openai' or 'gemini'.")


_LEGACY_TASK_PROFILE = "legacy"
_GEMINI_RETRIEVAL_TASK_PROFILE = "retrieval_document_query_v1"
_SUPPORTED_TASK_PROFILES = frozenset(
    {_LEGACY_TASK_PROFILE, _GEMINI_RETRIEVAL_TASK_PROFILE}
)


def _resolved_task_profile(
    *,
    provider: str,
    model: str,
    value: str | None = None,
) -> str:
    raw = (
        value
        or os.getenv(
            "VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE",
            _LEGACY_TASK_PROFILE,
        )
    ).strip().lower() or _LEGACY_TASK_PROFILE
    if raw not in _SUPPORTED_TASK_PROFILES:
        raise RuntimeError(
            "VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE must be "
            "'legacy' or 'retrieval_document_query_v1'"
        )
    if raw == _GEMINI_RETRIEVAL_TASK_PROFILE:
        if provider != "gemini":
            raise RuntimeError(
                "VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE="
                "retrieval_document_query_v1 requires Gemini"
            )
        if model.removeprefix("models/") != "gemini-embedding-001":
            raise RuntimeError(
                "retrieval_document_query_v1 requires "
                "gemini-embedding-001"
            )
    return raw


def _validate_embedding_dimensions(
    vectors: List[List[float]],
    *,
    expected_dimension: int,
    label: str,
) -> List[List[float]]:
    for idx, vector in enumerate(vectors):
        actual_dimension = len(vector)
        if actual_dimension != expected_dimension:
            raise RuntimeError(
                f"{label}[{idx}] dimension mismatch: expected {expected_dimension}, got {actual_dimension}"
            )
    return vectors


# OpenAI refuses a longer text, or more tokens than this in one request.
_OPENAI_TEXT_TOKENS = 8191
_OPENAI_REQUEST_TOKENS = 300_000


def _openai_pieces(texts: List[str]) -> list[tuple[int, int, Any]]:
    """Split texts that are too long into (text number, tokens at most, input)."""
    sizes = [len(text.encode()) for text in texts]
    if max(sizes, default=0) <= _OPENAI_TEXT_TOKENS:
        # A text never has more tokens than bytes, so none of these needs counting.
        return list(zip(range(len(texts)), sizes, texts))
    import tiktoken

    encoding = tiktoken.get_encoding("cl100k_base")
    pieces = []
    for number, text in enumerate(texts):
        tokens = encoding.encode_ordinary(text)
        for start in range(0, len(tokens), _OPENAI_TEXT_TOKENS):
            part = tokens[start : start + _OPENAI_TEXT_TOKENS]
            pieces.append((number, len(part), part))
    return pieces


def _weighted_unit_vector(vectors: List[List[float]], weights: List[int]) -> List[float]:
    total = [sum(value * weight for value, weight in zip(column, weights)) for column in zip(*vectors)]
    length = math.sqrt(sum(value * value for value in total))
    return [value / length for value in total] if length else total


class OpenAIEmbeddingProvider:
    """OpenAI-backed embedding provider for 1536-dimensional vectors."""

    def __init__(self, model: str | None = None) -> None:
        api_key = _read_api_key("OPENAI_API_KEY")
        resolved_model = (model or os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_MODEL", "text-embedding-3-small")).strip()
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is required for vector embeddings")
        from openai import OpenAI

        self._expected_dimension = _expected_dimension()
        self._provider_name = "openai"
        self._model = resolved_model
        self._task_profile = _resolved_task_profile(
            provider=self._provider_name,
            model=self._model,
        )
        self._normalization_version = os.getenv("VECTOR_KNOWLEDGE_NORMALIZATION_VERSION", "v1").strip() or "v1"
        self._corpus_version = os.getenv("VECTOR_KNOWLEDGE_CORPUS_VERSION", "v1").strip() or "v1"
        self._batch_size = _batch_size()
        self._client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENAI_API_BASE") or None,
            max_retries=0,
            timeout=_positive_float_env("OPENAI_TIMEOUT_SECONDS", 120.0),
        )
        _log_provider_identity(
            provider=self._provider_name,
            model=self._model,
            dimension=self._expected_dimension,
            credential_source="OPENAI_API_KEY",
            credential=api_key,
        )

    def _embed(self, texts: List[str], timeout: float) -> List[List[float]]:
        # Older models return one fixed size and reject the argument.
        size = {"dimensions": self._expected_dimension} if self._model.startswith("text-embedding-3") else {}
        pieces = _openai_pieces(texts)
        vectors: List[List[float]] = []
        while len(vectors) < len(pieces):
            batch, tokens = [], 0
            for _, count, piece in pieces[len(vectors) : len(vectors) + self._batch_size]:
                if batch and tokens + count > _OPENAI_REQUEST_TOKENS:
                    break
                batch.append(piece)
                tokens += count
            result = self._client.embeddings.create(model=self._model, input=batch, timeout=timeout, **size)
            if len(result.data) != len(batch):
                raise RuntimeError(f"OpenAI returned {len(result.data)} embeddings for {len(batch)} texts")
            vectors.extend(item.embedding for item in result.data)
        parts: dict[int, tuple[List[List[float]], List[int]]] = {}
        for (number, count, _), vector in zip(pieces, vectors):
            found, weights = parts.setdefault(number, ([], []))
            found.append(vector)
            weights.append(count)
        return [
            found[0] if len(found) == 1 else _weighted_unit_vector(found, weights) for found, weights in parts.values()
        ]

    def embed_documents(
        self,
        texts: List[str],
        *,
        title: str | None = None,
    ) -> List[List[float]]:
        del title
        timeout = _embedding_timeout_seconds("openai", "document_embedding")
        embeddings = _execute_embedding_call(
            "openai",
            "document_embedding",
            lambda: self._embed(list(texts), timeout),
        )
        return _validate_embedding_dimensions(
            embeddings,
            expected_dimension=self._expected_dimension,
            label="document_embedding",
        )

    def embed_query(self, text: str) -> List[float]:
        timeout = _embedding_timeout_seconds("openai", "query_embedding")
        embedding = _execute_embedding_call(
            "openai",
            "query_embedding",
            lambda: self._embed([text], timeout)[0],
        )
        return _validate_embedding_dimensions(
            [embedding],
            expected_dimension=self._expected_dimension,
            label="query_embedding",
        )[0]


class GeminiEmbeddingProvider:
    """Gemini-backed embedding provider using the available Google SDK."""

    def __init__(self, model: str | None = None) -> None:
        backend = resolve_gemini_embedding_backend()
        api_key = backend.api_key
        resolved_model = (model or os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_MODEL", "gemini-embedding-001")).strip()

        self._expected_dimension = _expected_dimension()
        self._batch_size = _batch_size()
        self._provider_name = "gemini"
        self._model = resolved_model
        self._api_mode = backend.api_mode.value
        self._task_profile = _resolved_task_profile(
            provider=self._provider_name,
            model=self._model,
        )
        self._normalization_version = os.getenv("VECTOR_KNOWLEDGE_NORMALIZATION_VERSION", "v1").strip() or "v1"
        self._corpus_version = os.getenv("VECTOR_KNOWLEDGE_CORPUS_VERSION", "v1").strip() or "v1"
        # google-genai is a hard production dependency (the legacy
        # google-generativeai SDK was removed in F10 B2.A.5); there is no
        # fallback backend.
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Gemini vector embeddings require google-genai"
            ) from exc
        self._types = types
        if hasattr(types, "HttpOptions") and hasattr(types, "HttpRetryOptions"):
            self._client = genai.Client(
                api_key=api_key,
                vertexai=False,
                http_options=types.HttpOptions(
                    timeout=max(
                        1,
                        int(_positive_float_env("GEMINI_TIMEOUT_SECONDS", 120.0) * 1000),
                    ),
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        else:
            self._client = genai.Client(api_key=api_key, vertexai=False)
        self._config = types.EmbedContentConfig(
            output_dimensionality=self._expected_dimension,
        )
        _log_provider_identity(
            provider=self._provider_name,
            model=self._model,
            dimension=self._expected_dimension,
            credential_source=backend.credential_source,
            credential=api_key,
        )

    def _request_config(
        self,
        *,
        task_type: str | None,
        title: str | None,
        timeout: float,
    ):
        updates: dict[str, object] = {}
        if self._task_profile == _GEMINI_RETRIEVAL_TASK_PROFILE:
            updates["task_type"] = task_type
            updates["title"] = title
        if hasattr(self._types, "HttpOptions") and hasattr(
            self._types,
            "HttpRetryOptions",
        ):
            updates["http_options"] = self._types.HttpOptions(
                timeout=max(1, int(timeout * 1000)),
                retry_options=self._types.HttpRetryOptions(attempts=1),
            )
        return (
            self._config.model_copy(update=updates)
            if updates
            else self._config
        )

    def embed_documents(
        self,
        texts: List[str],
        *,
        title: str | None = None,
    ) -> List[List[float]]:
        if not texts:
            return []
        timeout = _embedding_timeout_seconds("gemini", "document_embedding")

        def _call() -> List[List[float]]:
            embeddings: List[List[float]] = []
            items = list(texts)
            config = self._request_config(
                task_type="RETRIEVAL_DOCUMENT",
                title=(title or "").strip() or None,
                timeout=timeout,
            )
            for start in range(0, len(items), self._batch_size):
                batch = items[start : start + self._batch_size]
                result = self._client.models.embed_content(
                    model=self._model,
                    contents=batch,
                    config=config,
                )
                embeddings.extend(list(item.values) for item in (result.embeddings or []))
            return embeddings

        embeddings = _execute_embedding_call("gemini", "document_embedding", _call)
        return _validate_embedding_dimensions(
            embeddings,
            expected_dimension=self._expected_dimension,
            label="document_embedding",
        )

    def embed_query(self, text: str) -> List[float]:
        timeout = _embedding_timeout_seconds("gemini", "query_embedding")

        def _call() -> List[float]:
            config = self._request_config(
                task_type="RETRIEVAL_QUERY",
                title=None,
                timeout=timeout,
            )
            result = self._client.models.embed_content(
                model=self._model,
                contents=text,
                config=config,
            )
            embeddings = [list(item.values) for item in (result.embeddings or [])]
            if not embeddings:
                raise RuntimeError("Gemini embedding response did not contain any embeddings")
            return embeddings[0]

        embedding = _execute_embedding_call("gemini", "query_embedding", _call)
        return _validate_embedding_dimensions(
            [embedding],
            expected_dimension=self._expected_dimension,
            label="query_embedding",
        )[0]


# Provider construction builds an SDK client (and its HTTP session) — reuse it
# across requests instead of rebuilding per retrieval. Keyed by the env values
# that determine construction, so a config change never serves a stale client.
_PROVIDER_CACHE: dict[tuple[str, ...], EmbeddingProvider] = {}
_PROVIDER_CACHE_LOCK = threading.Lock()


def _provider_cache_key(resolved_provider: str) -> tuple[str, ...]:
    default_model = "gemini-embedding-001" if resolved_provider == "gemini" else "text-embedding-3-small"
    resolved_model = (
        os.getenv(
            "VECTOR_KNOWLEDGE_EMBEDDING_MODEL",
            default_model,
        ).strip()
        or default_model
    )
    if resolved_provider == "gemini":
        backend = resolve_gemini_embedding_backend()
        credential = backend.api_key
        credential_source = backend.credential_source
        api_mode = backend.api_mode.value
    else:
        credential = _read_api_key("OPENAI_API_KEY")
        credential_source = "OPENAI_API_KEY"
        api_mode = "public"
    return (
        resolved_provider,
        resolved_model,
        str(_expected_dimension()),
        os.getenv("VECTOR_KNOWLEDGE_NORMALIZATION_VERSION", "v1").strip() or "v1",
        os.getenv("VECTOR_KNOWLEDGE_CORPUS_VERSION", "v1").strip() or "v1",
        str(_batch_size()),
        api_mode,
        credential_source,
        _credential_fingerprint(credential),
        _resolved_task_profile(
            provider=resolved_provider,
            model=resolved_model,
        ),
    )


def embedding_cache_identity(
    provider: EmbeddingProvider,
) -> tuple[str, str, int, str, str, str]:
    """Return every configuration dimension that makes vectors compatible."""
    return (
        str(getattr(provider, "_provider_name", type(provider).__name__)),
        str(getattr(provider, "_model", "")),
        int(getattr(provider, "_expected_dimension", _expected_dimension())),
        str(getattr(provider, "_normalization_version", "v1")),
        str(getattr(provider, "_corpus_version", "v1")),
        str(
            getattr(
                provider,
                "_task_profile",
                _LEGACY_TASK_PROFILE,
            )
        ),
    )


def embedding_index_identity(provider: EmbeddingProvider) -> str:
    """Return the stored/query vector-space identity for compatibility filtering."""

    identity = embedding_cache_identity(provider)
    digest = hashlib.sha256(
        "\x1f".join(str(value) for value in identity).encode("utf-8")
    ).hexdigest()[:14]
    return f"embedding-v1:{digest}"


def embedding_task_profile(provider: EmbeddingProvider) -> str:
    """Return the task profile used to generate this provider's vectors."""

    return str(
        getattr(provider, "_task_profile", _LEGACY_TASK_PROFILE)
    )


def reset_embedding_provider_cache() -> None:
    """Clear cached provider instances (tests / config reloads)."""
    with _PROVIDER_CACHE_LOCK:
        _PROVIDER_CACHE.clear()


def get_embedding_provider(provider: str | None = None) -> EmbeddingProvider:
    """Return the default embedding provider for vector knowledge.

    Instances are cached per provider/model/dimension/normalization/corpus
    identity (plus SDK batch size), so repeated retrievals reuse one SDK
    client without surviving a relevant configuration change.
    """

    resolved_provider = _resolved_provider(provider)
    key = _provider_cache_key(resolved_provider)
    with _PROVIDER_CACHE_LOCK:
        cached = _PROVIDER_CACHE.get(key)
    if cached is not None:
        return cached
    built: EmbeddingProvider
    if resolved_provider == "gemini":
        built = GeminiEmbeddingProvider()
    else:
        built = OpenAIEmbeddingProvider()
    with _PROVIDER_CACHE_LOCK:
        return _PROVIDER_CACHE.setdefault(key, built)
