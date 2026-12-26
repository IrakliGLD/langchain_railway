"""
Application configuration and constants.

Extracts all environment variables, constants, and configuration
from the monolithic main.py for better organization.
"""
import os
import re
from textwrap import dedent
from urllib.parse import urlparse

from dotenv import load_dotenv

from core.release_identity import load_release_sha, normalize_release_sha

# Load environment variables
load_dotenv()

# ===================================================================
# Environment Variables
# ===================================================================

# LLM API Keys
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
# NVIDIA (build.nvidia.com) is OpenAI-API-compatible; reached via OpenAIChat
# with a custom base_url. Key supplied via env, like the providers above.
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")

# Database
SUPABASE_DB_URL = os.getenv("SUPABASE_DB_URL")
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

def _read_secret_env(*names: str):
    """Read a secret env var, preferring the first name and tolerating wrapped quotes."""
    for name in names:
        raw = os.getenv(name)
        if raw is None:
            continue
        value = raw.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        return value or None
    return None


def _read_bounded_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    """Read an integer environment setting and fail closed outside safe bounds."""
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RuntimeError(f"{name} must be between {minimum} and {maximum}")
    return value


def _read_single_worker_count(*names: str) -> int:
    """Reject worker settings that would split process-local runtime state."""
    for name in names:
        raw_value = os.getenv(name)
        if raw_value is None or not raw_value.strip():
            continue
        try:
            value = int(raw_value)
        except ValueError as exc:
            raise RuntimeError(f"{name} must be the integer 1") from exc
        if value != 1:
            raise RuntimeError(
                f"{name} must be 1 while session, replay, and rate-limit state are process-local"
            )
    return 1


GEMINI_EMBEDDING_API_KEY = _read_secret_env("GEMINI_EMBEDDING_API_KEY")


# Durable analytical reports run in a separate, explicitly enabled process.
# Its database identity must be write-capable and is intentionally not inferred
# from the read-only API runtime identity.
REPORT_WORKER_ENABLED = (
    os.getenv("ENAI_REPORT_WORKER_ENABLED", "false").strip().lower()
    in ("1", "true", "yes", "on")
)
REPORT_WORKER_DB_URL = _read_secret_env("ENAI_REPORT_WORKER_DB_URL")
# The lease ceiling clears the job-timeout ceiling by the worker's safety
# margin, so a valid lease exists for every accepted timeout. Widening this
# bound rather than narrowing the timeout keeps the constraint off the shared
# setting: config.py is imported by the web service too, and narrowing a
# worker-only limit there can refuse a configuration it was already running.
REPORT_WORKER_LEASE_SECONDS = _read_bounded_int_env(
    "ENAI_REPORT_WORKER_LEASE_SECONDS",
    900,
    30,
    3630,
)
REPORT_WORKER_RETRY_DELAY_SECONDS = _read_bounded_int_env(
    "ENAI_REPORT_WORKER_RETRY_DELAY_SECONDS",
    30,
    1,
    3600,
)
REPORT_WORKER_POLL_INTERVAL_MS = _read_bounded_int_env(
    "ENAI_REPORT_WORKER_POLL_INTERVAL_MS",
    2000,
    10,
    60_000,
)
REPORT_SECTION_MAX_WORKERS = _read_bounded_int_env(
    "ENAI_REPORT_SECTION_MAX_WORKERS",
    8,
    1,
    8,
)
# The lease/timeout relationship is enforced by the worker at startup, not by
# this shared bound. Only the worker can act on it, and it still refuses an
# unsafe pair rather than clamping an operator's configuration.
REPORT_JOB_TIMEOUT_SECONDS = _read_bounded_int_env(
    "ENAI_REPORT_JOB_TIMEOUT_SECONDS",
    600,
    60,
    3600,
)
# Report research-track redesign rollout. Phase 0 only exposes and validates
# the contract; disabled remains behaviorally identical to the legacy worker.
# Track-scoped analysis is the evidence path for an enabled document pipeline.
# An explicit setting remains authoritative for rollback/shadow comparison;
# otherwise enabling v2 also enables its analyzed per-track packets.
_REPORT_TRACK_ANALYSIS_DEFAULT = (
    "enabled"
)
REPORT_TRACK_ANALYSIS_MODE = (
    os.getenv(
        "REPORT_TRACK_ANALYSIS_MODE",
        _REPORT_TRACK_ANALYSIS_DEFAULT,
    ).strip().lower()
    or _REPORT_TRACK_ANALYSIS_DEFAULT
)
REPORT_MAX_GENERATIVE_CALLS = _read_bounded_int_env(
    "REPORT_MAX_GENERATIVE_CALLS",
    5,
    2,
    6,
)
REPORT_RESEARCH_MAX_TRACKS = _read_bounded_int_env(
    "REPORT_RESEARCH_MAX_TRACKS",
    4,
    1,
    8,
)
# Reserved share of a report prompt's evidence budget for the computed
# statistics item. An even split across manifest items gave the report's
# whole analytical layer the same room as one retrieved passage.
REPORT_EVIDENCE_STATISTICS_PROMPT_CHARS = _read_bounded_int_env(
    "REPORT_EVIDENCE_STATISTICS_PROMPT_CHARS",
    24_000,
    1_000,
    60_000,
)
# Evidence characters offered to one section-batch prompt. The observed
# analysis-writer prompt used ~44,000 of a 96,000 ceiling at the old 32,000
# budget, so the ceiling was never the constraint — the budget was.
REPORT_BATCH_EVIDENCE_BUDGET_CHARS = _read_bounded_int_env(
    "REPORT_BATCH_EVIDENCE_BUDGET_CHARS",
    56_000,
    8_000,
    96_000,
)
REPORT_RESEARCH_MAX_WORKERS = _read_bounded_int_env(
    "REPORT_RESEARCH_MAX_WORKERS",
    3,
    1,
    8,
)


# API Security
# Prefer the new ENAI_* names; fall back to the earlier split-secret names during rollout.
GATEWAY_SHARED_SECRET = _read_secret_env("ENAI_GATEWAY_SECRET", "GATEWAY_SHARED_SECRET")
SESSION_SIGNING_SECRET = _read_secret_env("ENAI_SESSION_SIGNING_SECRET", "SESSION_SIGNING_SECRET")
EVALUATE_ADMIN_SECRET = _read_secret_env("ENAI_EVALUATE_SECRET", "EVALUATE_ADMIN_SECRET")
ENAI_AUTH_MODE = (os.getenv("ENAI_AUTH_MODE", "gateway_only").strip().lower() or "gateway_only")
ENAI_DEPLOYMENT_ENV = (os.getenv("ENAI_DEPLOYMENT_ENV", "development").strip().lower() or "development")
RELEASE_ENVIRONMENT = ENAI_DEPLOYMENT_ENV in {"staging", "production"}


def read_approved_calculations(raw, release):
    """Settlements and forecasts stay off in a release until a specialist approves them by name."""
    known = frozenset({"settlement", "forecast"})
    if raw is None:
        return frozenset() if release else known
    names = frozenset(name.strip().lower() for name in raw.split(",") if name.strip())
    if not names <= known:
        raise RuntimeError("ENAI_APPROVED_CALCULATIONS accepts only: forecast, settlement")
    return names


# This version enforces only "settlement". A hosted service counts as a release even when its environment is misnamed.
APPROVED_CALCULATIONS = read_approved_calculations(
    os.getenv("ENAI_APPROVED_CALCULATIONS"),
    RELEASE_ENVIRONMENT or bool(os.getenv("RAILWAY_ENVIRONMENT_ID")),
)
RELEASE_SHA = load_release_sha(environment_value=os.getenv("ENAI_RELEASE_SHA"))
# The Railway service uses a fixed target port.  Keep the application bind
# independent of Railway's injected dynamic PORT value so the process and
# healthcheck target cannot silently diverge.
HTTP_SERVER_PORT = _read_bounded_int_env("ENAI_HTTP_PORT", 3000, 1024, 65535)
HTTP_SERVER_WORKERS = _read_single_worker_count(
    "ENAI_HTTP_WORKERS",
    "WEB_CONCURRENCY",
    "UVICORN_WORKERS",
)
SCHEMA_READINESS_CACHE_TTL_SECONDS = _read_bounded_int_env(
    "ENAI_SCHEMA_READINESS_CACHE_TTL_SECONDS", 60, 5, 3600
)
SCHEMA_READINESS_RETRY_INTERVAL_SECONDS = _read_bounded_int_env(
    "ENAI_SCHEMA_READINESS_RETRY_INTERVAL_SECONDS", 10, 1, 300
)
# P7.A database identity gate. Staging/production must connect as the
# dedicated read-only role; development/test can leave the value empty.
DATABASE_RUNTIME_ROLE = os.getenv(
    "ENAI_DB_RUNTIME_ROLE",
    "enai_api_readonly" if ENAI_DEPLOYMENT_ENV in {"staging", "production"} else "",
).strip()
# Raw routing-fixture capture is a local/test-only diagnostic. Production
# observability remains content-free even when other debug traces are enabled.
FIXTURE_CAPTURE_MODE = os.getenv("ENAI_FIXTURE_CAPTURE_MODE", "off").strip().lower() or "off"
try:
    FIXTURE_CAPTURE_SAMPLE_RATE = float(os.getenv("ENAI_FIXTURE_CAPTURE_SAMPLE_RATE", "0"))
except ValueError as exc:
    raise RuntimeError("ENAI_FIXTURE_CAPTURE_SAMPLE_RATE must be a number") from exc
if FIXTURE_CAPTURE_MODE not in {"off", "raw"}:
    raise RuntimeError("ENAI_FIXTURE_CAPTURE_MODE must be one of: off, raw")
if not 0.0 <= FIXTURE_CAPTURE_SAMPLE_RATE <= 1.0:
    raise RuntimeError("ENAI_FIXTURE_CAPTURE_SAMPLE_RATE must be between 0 and 1")
if FIXTURE_CAPTURE_MODE == "raw" and ENAI_DEPLOYMENT_ENV not in {"development", "test"}:
    raise RuntimeError("Raw fixture capture is restricted to development and test")
# P3.A rollout gate for the edge-signed actor/session/request assertion.
# ``optional`` accepts independently deployed P1 gateways while verifying any
# assertion that is present. Switch to ``required`` only after the P3.B edge
# artifact is deployed and its signed requests are visible in backend logs.
GATEWAY_ACTOR_ASSERTION_MODE = (
    os.getenv("ENAI_GATEWAY_ACTOR_ASSERTION_MODE", "optional").strip().lower()
    or "optional"
)
GATEWAY_ACTOR_ASSERTION_MAX_AGE_SECONDS = _read_bounded_int_env(
    "ENAI_GATEWAY_ACTOR_ASSERTION_MAX_AGE_SECONDS",
    120,
    minimum=30,
    maximum=900,
)
# Phase 13 rollout flag. When "1"/"true", chart_pipeline attaches a long-form
# ChartFrame payload under chart_meta["longFrame"] for frontend consumers.
# Default off so wire format stays wide until the frontend renderer
# adopts the new shape.
ENAI_CHART_LONGFORM = os.getenv("ENAI_CHART_LONGFORM", "0").strip().lower() in ("1", "true", "yes", "on")
# Supabase JWT secret for local bearer-token verification.
# Direct bearer authentication is an explicit security-boundary decision.
# Merely configuring SUPABASE_JWT_SECRET must never enable it implicitly.
SUPABASE_JWT_SECRET = _read_secret_env("SUPABASE_JWT_SECRET")
ALLOW_EVALUATE_ENDPOINT = os.getenv("ALLOW_EVALUATE_ENDPOINT", "false").lower() in ("1", "true", "yes", "on")
ENABLE_PUBLIC_BEARER_AUTH = ENAI_AUTH_MODE == "gateway_and_bearer"

# LLM Configuration
# MODEL_TYPE selects the active provider: "gemini" (default), "openai", or "nvidia".
MODEL_TYPE = os.getenv("MODEL_TYPE", "gemini").lower()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
# NVIDIA (build.nvidia.com) — OpenAI-API-compatible endpoint driven via OpenAIChat.
# Any NIM model id works env-only, e.g. NVIDIA_MODEL=z-ai/glm-5.2 (with
# MODEL_TYPE=nvidia); namespaced vendor/model ids classify to this provider
# for cost attribution automatically. Restart required (env read at import).
# Qwen (qwencloud / DashScope) — OpenAI-API-compatible endpoint driven via
# OpenAIChat, with its own provider key so cost attribution and the circuit
# breaker stay separate from NVIDIA. The default is the international
# compatible-mode endpoint documented in qwencloud's getting-started guide;
# accounts in other regions must override it.
QWEN_BASE_URL = (
    os.getenv(
        "QWEN_BASE_URL",
        "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    )
    or ""
).strip()
QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3.7-max")
# DASHSCOPE_API_KEY is the name Qwen's own SDK reads, so accept it as a
# fallback rather than making operators duplicate the secret.
QWEN_API_KEY = (
    os.getenv("QWEN_API_KEY")
    or os.getenv("DASHSCOPE_API_KEY")
)
# Unset by default, deliberately. Qwen's structured-output guide states
# "Don't set max_tokens: Truncated output produces invalid JSON", and every
# report stage returns JSON, so capping output turns a long section batch into
# a parse failure. Operators can still set a cap explicitly.
_raw_qwen_max_tokens = os.getenv("QWEN_MAX_TOKENS", "").strip()
QWEN_MAX_TOKENS: int | None = (
    max(1, int(_raw_qwen_max_tokens)) if _raw_qwen_max_tokens else None
)
QWEN_TEMPERATURE = float(os.getenv("QWEN_TEMPERATURE", "0"))
_raw_qwen_timeout = os.getenv("QWEN_TIMEOUT_SECONDS", "").strip()
QWEN_TIMEOUT_SECONDS: float | None = (
    float(_raw_qwen_timeout)
    if _raw_qwen_timeout and float(_raw_qwen_timeout) > 0
    else None
)

NVIDIA_MODEL = os.getenv("NVIDIA_MODEL", "openai/gpt-oss-120b")
NVIDIA_BASE_URL = os.getenv("NVIDIA_BASE_URL", "https://integrate.api.nvidia.com/v1")
# Output-token cap and sampling temperature for the NVIDIA client. The original
# operator value remains available for telemetry, while known NVIDIA-hosted
# model limits are enforced before the request is sent. Custom compatible
# endpoints retain their configured value because their contracts may differ.
NVIDIA_CONFIGURED_MAX_TOKENS = max(
    1,
    int(os.getenv("NVIDIA_MAX_TOKENS", "4096")),
)
_NVIDIA_HOSTED_OUTPUT_LIMITS = {
    "openai/gpt-oss-20b": 4096,
}
_nvidia_host = (urlparse(NVIDIA_BASE_URL).hostname or "").lower()
_nvidia_hosted_limit = (
    _NVIDIA_HOSTED_OUTPUT_LIMITS.get(NVIDIA_MODEL.strip().lower())
    if _nvidia_host == "integrate.api.nvidia.com"
    else None
)
NVIDIA_MAX_TOKENS = (
    min(NVIDIA_CONFIGURED_MAX_TOKENS, _nvidia_hosted_limit)
    if _nvidia_hosted_limit is not None
    else NVIDIA_CONFIGURED_MAX_TOKENS
)
NVIDIA_TEMPERATURE = float(os.getenv("NVIDIA_TEMPERATURE", "0"))
# Wall-clock bound per NVIDIA call, in seconds. Defaults to 90; explicitly set
# to 0 only when an unbounded call is intentionally required. A slow shared-endpoint model (the
# z-ai/glm-5.2 incident: 113s analyzer + 192s summarizer calls at ~12 tok/s)
# times out and falls back to OpenAI instead of holding the request for
# minutes; max_retries drops to 1 because retrying a timeout on a slow model
# only multiplies the wait (same rationale as the Gemini summarizer client).
# Default 240s (operator decision 2026-07-17): minimax-m3 analyzer calls run
# 65-90s+, and the previous 90s per-call cap cut them off *below* the request
# budget's own per-call allowance (~110s of ASK_MAX_REQUEST_BUDGET_MS), so a
# merely-slow-but-fine call failed as a timeout and the request 408'd. The
# effective per-call timeout is ALWAYS clamped to the remaining request budget
# by request_deadline.bounded_timeout_seconds, so 240 here means "use as much
# of the request budget as this call needs" rather than a hard 240s wall — to
# truly allow 240s end-to-end, raise ASK_MAX_REQUEST_BUDGET_MS and the edge/
# frontend/platform HTTP timeouts together. Override via NVIDIA_TIMEOUT_SECONDS;
# set 0 for intentionally unbounded.
_raw_nvidia_timeout = os.getenv("NVIDIA_TIMEOUT_SECONDS", "240").strip()
NVIDIA_TIMEOUT_SECONDS: float | None = float(_raw_nvidia_timeout) if _raw_nvidia_timeout and float(_raw_nvidia_timeout) > 0 else None

_raw_gemini_timeout = os.getenv("GEMINI_TIMEOUT_SECONDS", "120").strip()
GEMINI_TIMEOUT_SECONDS: float | None = (
    float(_raw_gemini_timeout) if _raw_gemini_timeout and float(_raw_gemini_timeout) > 0 else None
)

# P5.1 (finding H13): OpenAI had no explicit per-call timeout, so a stalled
# OpenAI call — whether primary or the universal fallback — could hold a request
# open indefinitely, defeating the end-to-end deadline. Bound it like Gemini
# (120s default) and NVIDIA; a timeout drops retries to 1 so a slow call fails
# over once rather than multiplying the wait. Set 0 to intentionally unbound.
_raw_openai_timeout = os.getenv("OPENAI_TIMEOUT_SECONDS", "120").strip()
OPENAI_TIMEOUT_SECONDS: float | None = (
    float(_raw_openai_timeout) if _raw_openai_timeout and float(_raw_openai_timeout) > 0 else None
)

# Dedicated durable-report provider profile. Keep it disabled when
# REPORT_MODEL_TYPE is absent so existing deployments retain their current
# MODEL_TYPE + stage-override behavior. When enabled, validation below requires
# an exact model and the selected provider's API key.
REPORT_MODEL_TYPE = (
    os.getenv("REPORT_MODEL_TYPE", "").strip().lower() or None
)
REPORT_MODEL = os.getenv("REPORT_MODEL", "").strip() or None
# Optional second provider for report calls. A locally-enforced timeout leaves
# same-provider replay barred (utils.provider_attempts.safe_to_retry), so a
# slow report provider ends the job outright unless a DIFFERENT provider can
# take the retry — which safe_to_fallback already permits. Unset means the
# current behaviour: a timeout fails the report.
REPORT_FALLBACK_MODEL_TYPE = (
    os.getenv("REPORT_FALLBACK_MODEL_TYPE", "").strip().lower() or None
)
REPORT_FALLBACK_MODEL = os.getenv("REPORT_FALLBACK_MODEL", "").strip() or None
REPORT_MAX_OUTPUT_TOKENS = _read_bounded_int_env(
    "REPORT_MAX_OUTPUT_TOKENS",
    8192,
    minimum=256,
    maximum=131072,
)
REPORT_TIMEOUT_SECONDS = _read_bounded_int_env(
    "REPORT_TIMEOUT_SECONDS",
    240,
    minimum=30,
    maximum=3600,
)
REPORT_REASONING_EFFORT = (
    os.getenv("REPORT_REASONING_EFFORT", "").strip().lower() or None
)
REPORT_STRUCTURED_OUTPUT_METHOD = os.getenv(
    "REPORT_STRUCTURED_OUTPUT_METHOD",
    "auto",
).strip().lower()
if REPORT_STRUCTURED_OUTPUT_METHOD not in {
    "auto",
    "json_schema",
    "function_calling",
    "prompt",
}:
    raise RuntimeError(
        "Invalid REPORT_STRUCTURED_OUTPUT_METHOD. Expected one of: "
        "auto, json_schema, function_calling, prompt"
    )

# Merely configuring OPENAI_API_KEY must not turn OpenAI into an implicit
# fallback for Gemini or NVIDIA. Fallback is opt-in and disabled by default.
ENABLE_OPENAI_FALLBACK = (
    os.getenv("ENABLE_OPENAI_FALLBACK", "false").strip().lower()
    in ("1", "true", "yes", "on")
)

# Per-stage model overrides.  When set, the named pipeline stage uses this
# model instead of the global GEMINI_MODEL / OPENAI_MODEL.  Leave unset (or
# empty) to inherit the global default.  Only Gemini model names are supported
# for overrides; the global MODEL_TYPE still governs the provider choice.
ROUTER_MODEL = os.getenv("ROUTER_MODEL", "").strip() or None
PLANNER_MODEL = os.getenv("PLANNER_MODEL", "").strip() or None
SUMMARIZER_MODEL = os.getenv("SUMMARIZER_MODEL", "").strip() or None

# OpenAI reasoning effort is independent for the two Standard-mode stages.
# Leave either unset to preserve the selected model's provider default. GPT-5.6
# Terra accepts: none, low, medium, high, xhigh, max.
ROUTER_REASONING_EFFORT = (
    os.getenv("ROUTER_REASONING_EFFORT", "").strip().lower() or None
)
SUMMARIZER_REASONING_EFFORT = (
    os.getenv("SUMMARIZER_REASONING_EFFORT", "").strip().lower() or None
)

# Thinking-budget cap for the router/question-analyzer stage.
# Limits thinking tokens on Gemini 2.5 models to prevent latency spirals.
# Default 1024 (lowered from 2048, 2026-07-07): classification rarely needs
# more, and the budget is paid in latency+cost on every request; raise via
# env if routing accuracy regresses. Set to 0 to disable thinking.
# Non-thinking models silently ignore this parameter.
_raw_tb = os.getenv("ROUTER_THINKING_BUDGET", "1024").strip()
ROUTER_THINKING_BUDGET: int | None = int(_raw_tb) if _raw_tb else None

# Pipeline effort mode (Phase E / 14.9 steps 9-10).
# ``deep`` preserves the current high-quality defaults.
# ``fast`` keeps the same contract shape but reduces prompt/retrieval effort.
PIPELINE_MODE = (os.getenv("PIPELINE_MODE", "deep").strip().lower() or "deep")
if PIPELINE_MODE not in {"deep", "fast"}:
    raise RuntimeError("Invalid PIPELINE_MODE. Expected one of: deep, fast")

# Query Limits
MAX_ROWS = int(os.getenv("MAX_ROWS", "5000"))
# 256 KiB fits a maximally valid Question payload even when every non-BMP
# character is represented as a JSON surrogate-pair escape. The 1 MiB ceiling
# prevents configuration drift from silently disabling pre-parse containment.
MAX_REQUEST_BODY_BYTES = _read_bounded_int_env(
    "MAX_REQUEST_BODY_BYTES",
    262144,
    minimum=262144,
    maximum=1048576,
)
ASK_DEFAULT_REQUEST_BUDGET_MS = _read_bounded_int_env(
    "ASK_DEFAULT_REQUEST_BUDGET_MS",
    110000,
    minimum=1000,
    maximum=300000,
)
ASK_MAX_REQUEST_BUDGET_MS = _read_bounded_int_env(
    "ASK_MAX_REQUEST_BUDGET_MS",
    115000,
    minimum=ASK_DEFAULT_REQUEST_BUDGET_MS,
    maximum=300000,
)
# F4/P5.1: reserve enough time for connection/query cancellation, response
# serialization, and request telemetry after the final external call returns.
REQUEST_CLEANUP_ALLOWANCE_MS = _read_bounded_int_env(
    "ENAI_REQUEST_CLEANUP_ALLOWANCE_MS", 3000, minimum=250, maximum=15000,
)
DB_STATEMENT_TIMEOUT_MS = _read_bounded_int_env(
    "ENAI_DB_STATEMENT_TIMEOUT_MS", 30000, minimum=100, maximum=120000,
)
# F5/P5.3: the process coordinator stays below the physical SQLAlchemy pool
# ceiling and retains a dedicated readiness/control lane under saturation.
DB_POOL_SIZE = _read_bounded_int_env(
    "ENAI_DB_POOL_SIZE", 3, minimum=1, maximum=20,
)
DB_MAX_OVERFLOW = _read_bounded_int_env(
    "ENAI_DB_MAX_OVERFLOW", 2, minimum=0, maximum=20,
)
DB_POOL_CONNECTION_CEILING = DB_POOL_SIZE + DB_MAX_OVERFLOW
if DB_POOL_CONNECTION_CEILING < 2:
    raise RuntimeError(
        "ENAI_DB_POOL_SIZE + ENAI_DB_MAX_OVERFLOW must leave at least "
        "one application and one control connection"
    )
DB_MAX_CONCURRENCY = _read_bounded_int_env(
    "ENAI_DB_MAX_CONCURRENCY", min(4, DB_POOL_CONNECTION_CEILING),
    minimum=2,
    maximum=DB_POOL_CONNECTION_CEILING,
)
DB_CONTROL_RESERVED_SLOTS = _read_bounded_int_env(
    "ENAI_DB_CONTROL_RESERVED_SLOTS", 1, minimum=1, maximum=DB_MAX_CONCURRENCY - 1,
)
DB_APPLICATION_CONCURRENCY = DB_MAX_CONCURRENCY - DB_CONTROL_RESERVED_SLOTS
DB_QUEUE_TIMEOUT_MS = _read_bounded_int_env(
    "ENAI_DB_QUEUE_TIMEOUT_MS", 2000, minimum=0, maximum=10000,
)
DB_SECONDARY_WORKERS = _read_bounded_int_env(
    "ENAI_DB_SECONDARY_WORKERS", min(2, DB_APPLICATION_CONCURRENCY),
    minimum=1,
    maximum=DB_APPLICATION_CONCURRENCY,
)
DB_SECONDARY_PENDING_LIMIT = _read_bounded_int_env(
    "ENAI_DB_SECONDARY_PENDING_LIMIT", max(4, DB_SECONDARY_WORKERS * 2),
    minimum=DB_SECONDARY_WORKERS,
    maximum=64,
)
DB_SECONDARY_DRAIN_TIMEOUT_MS = _read_bounded_int_env(
    "ENAI_DB_SECONDARY_DRAIN_TIMEOUT_MS", 250, minimum=0, maximum=2000,
)
DB_POOL_TIMEOUT_SECONDS = _read_bounded_int_env(
    "ENAI_DB_POOL_TIMEOUT_SECONDS", 2, minimum=1, maximum=10,
)
DB_CONNECT_TIMEOUT_SECONDS = _read_bounded_int_env(
    "ENAI_DB_CONNECT_TIMEOUT_SECONDS", 3, minimum=1, maximum=10,
)
PROVIDER_MINIMUM_START_BUDGET_MS = _read_bounded_int_env(
    "ENAI_PROVIDER_MINIMUM_START_BUDGET_MS", 500, minimum=100, maximum=5000,
)
PROVIDER_RETRY_JITTER_MAX_MS = _read_bounded_int_env(
    "ENAI_PROVIDER_RETRY_JITTER_MAX_MS", 250, minimum=0, maximum=2000,
)
ENABLE_TYPED_TOOLS = os.getenv("ENABLE_TYPED_TOOLS", "true").lower() in ("1", "true", "yes", "on")
ENABLE_EVIDENCE_PLANNER = os.getenv("ENABLE_EVIDENCE_PLANNER", "true").lower() in ("1", "true", "yes", "on")
# Stage 0.8: prefetch secondary evidence tool calls concurrently (2 workers,
# sized to the core/db.py pool budget of 5). Results are applied strictly in
# plan order, so storage/log/trace order is identical to the serial path;
# this is a kill switch, not a rollout gate.
EVIDENCE_PARALLEL_SECONDARY = os.getenv("EVIDENCE_PARALLEL_SECONDARY", "true").lower() in ("1", "true", "yes", "on")
# Stage 0.2 contract continuity (slice 1): inject the previous turn's routed
# contract as a TRUSTED analyzer-prompt block so follow-ups ("and for 2023")
# are interpreted as deltas. Default OFF — cutover criteria in
# docs/active/query_pipeline_architecture.md §5.
ENABLE_CONTRACT_CONTINUITY = os.getenv("ENABLE_CONTRACT_CONTINUITY", "false").lower() in ("1", "true", "yes", "on")
# Evidence-triggered re-analysis (design item 1): on surprising primary
# evidence (empty frame / period gap), re-run Stage 0.2 ONCE with the anomaly
# as trusted context and re-execute the plan. Detection + counters are always
# on (shadow); the retry is gated here. Default OFF — enablement criteria in
# docs/active/query_pipeline_architecture.md §5.
ENABLE_EVIDENCE_REANALYSIS = os.getenv("ENABLE_EVIDENCE_REANALYSIS", "false").lower() in ("1", "true", "yes", "on")
# A report track whose derived metrics could not be computed currently ends in
# CLARIFY, and report mode has no user to answer a clarification — so the
# track's whole analysis is discarded for the thin deterministic baseline. Job
# 827556eb lost supply_mix_trade that way after it had already fetched its rows,
# computed its aggregates, and built its chart. With this on, report tracks keep
# the evidence they did produce and carry the uncomputable metrics as a declared
# gap instead. Default OFF: it moves coverage from READY to READY_WITH_GAPS more
# often, which is honest but visible.
ENABLE_REPORT_PARTIAL_TRACK_EVIDENCE = os.getenv(
    "ENABLE_REPORT_PARTIAL_TRACK_EVIDENCE", "false"
).lower() in ("1", "true", "yes", "on")
# F3: percentage gates are evaluated per trusted actor/session/request. A
# value of 100 preserves the historical meaning of explicitly enabling the
# master flag; operators can set 5/25/100 for a deterministic canary.
EVIDENCE_REANALYSIS_PERCENT = _read_bounded_int_env(
    "ENAI_EVIDENCE_REANALYSIS_PERCENT", 100, minimum=0, maximum=100,
)
# P4.1 (finding H1): one evidence-finalization routine on every evidence path.
#   off     — legacy behavior: frames attach only on the analyzer recovery path.
#   shadow  — frames are built + validated everywhere but stored as telemetry
#             only (ctx.evidence_frame_shadow); rendering behavior unchanged.
#   enforce — frames attach on every path; the generic deterministic renderer
#             becomes reachable for normal tool execution.
# Default "shadow": behavior-neutral, and produces the comparison telemetry the
# P4 exit gate requires (house pattern: detection always on, cutover gated).
EVIDENCE_FINALIZATION_MODE = (
    os.getenv("ENAI_EVIDENCE_FINALIZATION_MODE", "shadow").strip().lower() or "shadow"
)
EVIDENCE_FINALIZATION_ENFORCE_PERCENT = _read_bounded_int_env(
    "ENAI_EVIDENCE_FINALIZATION_ENFORCE_PERCENT", 100, minimum=0, maximum=100,
)
# P4.2 (finding M3): plan validation against the answer contract.
#   warn    — typed issues are computed, logged, and counted; behavior unchanged.
#   enforce — reject-severity issues terminal-clarify BEFORE any tool/DB call.
# Default "warn" keeps the documented warning-only behavior until the operator
# reviews shadow counters and cuts over.
PLAN_VALIDATION_MODE = (
    os.getenv("ENAI_PLAN_VALIDATION_MODE", "warn").strip().lower() or "warn"
)
PLAN_VALIDATION_ENFORCE_PERCENT = _read_bounded_int_env(
    "ENAI_PLAN_VALIDATION_ENFORCE_PERCENT", 100, minimum=0, maximum=100,
)
# P4.4 (finding H12): honest terminal outcomes. When enabled, a data-primary
# request whose generated SQL fails validation/relevance returns a transparent
# evidence-unavailable answer (no numeric claims) instead of a conceptual
# narrative that masks the data failure. The terminal-outcome taxonomy and its
# shadow telemetry are always on regardless of this flag; only the user-facing
# routing change is gated. Default OFF until the operator reviews the
# evidence_unavailable_shadow counter and cuts over.
ENABLE_HONEST_TERMINAL_OUTCOMES = os.getenv(
    "ENAI_ENABLE_HONEST_TERMINAL_OUTCOMES", "false"
).strip().lower() in ("1", "true", "yes", "on")
HONEST_TERMINAL_OUTCOMES_PERCENT = _read_bounded_int_env(
    "ENAI_HONEST_TERMINAL_OUTCOMES_PERCENT", 100, minimum=0, maximum=100,
)
# Pre-auth rate limiting: trust the platform proxy's X-Forwarded-For (last
# hop) for the client IP. Default on — production always sits behind the
# Railway edge, where the socket peer is the proxy and would collapse every
# caller into one shared bucket. Set to false for direct-exposure deployments.
TRUST_PROXY_CLIENT_IP = os.getenv("TRUST_PROXY_CLIENT_IP", "true").lower() in ("1", "true", "yes", "on")
ENABLE_QUESTION_ANALYZER_SHADOW = os.getenv("ENABLE_QUESTION_ANALYZER_SHADOW", "false").lower() in ("1", "true", "yes", "on")
ENABLE_QUESTION_ANALYZER_HINTS = os.getenv("ENABLE_QUESTION_ANALYZER_HINTS", "true").lower() in ("1", "true", "yes", "on")
ENABLE_TRACE_DEBUG_ARTIFACTS = os.getenv("ENABLE_TRACE_DEBUG_ARTIFACTS", "false").lower() in ("1", "true", "yes", "on")
ENABLE_SKILL_PROMPTS_SUMMARIZER = os.getenv("ENABLE_SKILL_PROMPTS_SUMMARIZER", "true").lower() in ("1", "true", "yes", "on")
ENABLE_SKILL_PROMPTS_PLANNER = os.getenv("ENABLE_SKILL_PROMPTS_PLANNER", "true").lower() in ("1", "true", "yes", "on")
ENABLE_VECTOR_KNOWLEDGE_SHADOW = os.getenv("ENABLE_VECTOR_KNOWLEDGE_SHADOW", "false").lower() in ("1", "true", "yes", "on")
ENABLE_METRICS_ENDPOINT = os.getenv("ENABLE_METRICS_ENDPOINT", "false").lower() in ("1", "true", "yes", "on")
ENABLE_EVALUATE_ENDPOINT = os.getenv("ENABLE_EVALUATE_ENDPOINT", "false").lower() in ("1", "true", "yes", "on")
ENABLE_VECTOR_KNOWLEDGE_HINTS = os.getenv("ENABLE_VECTOR_KNOWLEDGE_HINTS", "true").lower() in ("1", "true", "yes", "on")
TRACE_TEXT_MAX_CHARS = max(120, int(os.getenv("TRACE_TEXT_MAX_CHARS", "800")))
TRACE_MAX_LIST_ITEMS = max(1, int(os.getenv("TRACE_MAX_LIST_ITEMS", "8")))
PROMPT_BUDGET_MAX_CHARS = max(1500, int(os.getenv("PROMPT_BUDGET_MAX_CHARS", "45000")))
# Data-preview caps (2026-08-15). The row cap was a hardcoded 200 applied
# BEFORE the character cap, so an arbitrary row count governed the preview
# instead of the character budget -- and the character cap's head+tail
# truncation, which exists so the model sees BOTH ENDS of the date range, never
# engaged (observed previews reached ~8,000 of an 18,000 char cap). A
# 1,056-row retail frame therefore arrived as its first 200 rows with no tail
# at all, and a model asked about a five-year trend could see about one year.
# Raising the row cap lets the character budget bind, which truncates
# intelligently.
PREVIEW_MAX_ROWS = _read_bounded_int_env("PREVIEW_MAX_ROWS", 1200, 20, 20_000)
PREVIEW_MAX_CHARS = _read_bounded_int_env("PREVIEW_MAX_CHARS", 30_000, 2_000, 120_000)
# The background notes of an answer, most relevant sections first. When not
# everything fits the prompt, notes and table give way before law and statistics.
DOMAIN_KNOWLEDGE_MAX_CHARS_WITH_VECTOR = _read_bounded_int_env(
    "DOMAIN_KNOWLEDGE_MAX_CHARS_WITH_VECTOR", 40_000, 1_000, 200_000
)
# The calculated statistics of an answer. Whole blocks are left out, least useful
# first, when they do not fit. It was a fixed 36,000 until 2026-12-26, when a live
# price question lost its correlation table to it.
SUMMARIZER_STATISTICS_MAX_CHARS = _read_bounded_int_env(
    "SUMMARIZER_STATISTICS_MAX_CHARS", 45_000, 2_000, 200_000
)
# Per-stage prompt budgets (Phase 2.b, 2026-05-13).  Both default to the
# legacy single-knob PROMPT_BUDGET_MAX_CHARS so existing deployments keep
# their current behaviour; operators raise SUMMARIZER_PROMPT_BUDGET_MAX_CHARS
# independently when the summarizer prompt routinely exceeds the analyzer
# budget (typical in deep mode where DOMAIN_KNOWLEDGE + EXTERNAL_SOURCE_PASSAGES
# expand the prompt past 90k chars before truncation kicks in).
ANALYZER_PROMPT_BUDGET_MAX_CHARS = max(
    1500,
    int(os.getenv("ANALYZER_PROMPT_BUDGET_MAX_CHARS", str(PROMPT_BUDGET_MAX_CHARS))),
)
SUMMARIZER_PROMPT_BUDGET_MAX_CHARS = max(
    1500,
    int(os.getenv("SUMMARIZER_PROMPT_BUDGET_MAX_CHARS", str(PROMPT_BUDGET_MAX_CHARS))),
)
# Guidance budget (2026-08-17 incident). SYSTEM_GUIDANCE lives in the prompt
# suffix, and _section_aware_truncate only drops UNTRUSTED_* sections, so the
# whole-prompt budget could never touch it -- it could only cut evidence. On the
# make-or-buy retail path guidance reached 33,385 chars (retail-tariff-rules.md
# alone is 15.5 KB) and the 88k prompt could not finish inside the request
# deadline. 20k holds the focus rules, the answer template and the balancing
# template together while forcing the reference appendices to compete.
SUMMARIZER_GUIDANCE_MAX_CHARS = _read_bounded_int_env(
    "SUMMARIZER_GUIDANCE_MAX_CHARS", 20_000, minimum=2_000, maximum=30_000,
)
# Stage 4's reserved share of the request budget (2026-08-17). Per-call timeouts
# are clamped to what REMAINS, so a long analyzer is charged silently to the
# summarizer: at 41.5s of a 115s budget Stage 4 was left 69.2s for a 22.4k-token
# prompt and shipped a 77-char failure after 112 seconds.
#
# Expressed as Stage 4's RESERVE, not as the analyzer's share. The first attempt
# at this capped the analyzer at a fraction (0.35 -> 40,250 ms) and immediately
# regressed production: analyzer calls that completed took 41,017 and 41,473 ms,
# so the cap sat inside the distribution it was bounding and both post-deploy
# calls timed out at it. Losing the analyzer costs the whole contract -- the
# turn falls back to legacy plan+SQL and the relevance guard blocked it to zero
# rows -- which is far worse than a slow Stage 4. Reserving for the consumer
# leaves the analyzer 70s of a 115s budget, well clear of its observed range.
SUMMARIZER_DEADLINE_RESERVE_MS = _read_bounded_int_env(
    "SUMMARIZER_DEADLINE_RESERVE_MS", 45_000, minimum=5_000, maximum=120_000,
)
# Floor for the degenerate case where the reserve exceeds what is left. No split
# is good then, and halving beats guaranteeing that Stage 0.2 fails.
ANALYZER_MINIMUM_DEADLINE_SHARE = max(
    0.1,
    min(0.9, float(os.getenv("ANALYZER_MINIMUM_DEADLINE_SHARE", "0.5"))),
)
# Analyzer prompt ordering (2026-08-09). The shipped prompt opens with the
# user question and appends the output schema after every block, so two
# unrelated questions share a 28-character prefix and ~8,700 tokens of schema,
# guides and rules sit behind the one variable element -- uncacheable by
# construction. "constants first" puts them in front instead.
#   off    — the shipped order, everywhere.
#   report — constants-first for report-profile analyzer calls only.
#   all    — constants-first everywhere, including Standard.
# A boolean cannot express "on for report, off for Standard, and killable",
# which is why this is a selector. Unknown values read as "off": an ordering
# nobody asked for is the wrong way to fail.
# Routing-affinity hint for the analyzer prompt, independent of the ordering
# selector so the two effects stay separable when measured. Only meaningful
# once the ordering is constants-first.
ENABLE_ANALYZER_PROMPT_CACHE_KEY = os.getenv(
    "ENAI_ANALYZER_PROMPT_CACHE_KEY", "false"
).strip().lower() in ("1", "true", "yes", "on")
# GPT-5.6 requires an exact prefix at a cache breakpoint and does not fall back
# to the longest unmarked common prefix. This ships dark independently of the
# ordering canary; when enabled, the analyzer adds a breakpoint after its
# stable constants and uses request-wide explicit cache mode.
ENABLE_ANALYZER_EXPLICIT_PROMPT_CACHE = os.getenv(
    "ENAI_ANALYZER_EXPLICIT_PROMPT_CACHE", "false"
).strip().lower() in ("1", "true", "yes", "on")
_ANALYZER_PROMPT_ORDER_MODES = ("off", "report", "all")
ANALYZER_CONSTANTS_FIRST_MODE = (
    os.getenv("ENAI_ANALYZER_CONSTANTS_FIRST", "off").strip().lower() or "off"
)
if ANALYZER_CONSTANTS_FIRST_MODE not in _ANALYZER_PROMPT_ORDER_MODES:
    ANALYZER_CONSTANTS_FIRST_MODE = "off"
FAST_MODE_ANALYZER_BUDGET = max(1500, int(os.getenv("FAST_MODE_ANALYZER_BUDGET", "20000")))
FAST_MODE_SUMMARIZER_BUDGET = max(1500, int(os.getenv("FAST_MODE_SUMMARIZER_BUDGET", "15000")))
ROUTER_ENABLE_SEMANTIC_FALLBACK = os.getenv("ROUTER_ENABLE_SEMANTIC_FALLBACK", "true").lower() in ("1", "true", "yes", "on")
ROUTER_SEMANTIC_MIN_SCORE = min(
    1.0,
    max(0.1, float(os.getenv("ROUTER_SEMANTIC_MIN_SCORE", "0.55"))),
)
SESSION_HISTORY_MAX_TURNS = _read_bounded_int_env(
    "SESSION_HISTORY_MAX_TURNS", 3, minimum=1, maximum=20,
)
SESSION_HISTORY_MAX_ITEM_CHARS = _read_bounded_int_env(
    "ENAI_SESSION_HISTORY_MAX_ITEM_CHARS", 2000, minimum=256, maximum=20000,
)
SESSION_IDLE_TTL_SECONDS = _read_bounded_int_env(
    "SESSION_IDLE_TTL_SECONDS", 3600, minimum=60, maximum=86400,
)
SESSION_MAX_ENTRIES = _read_bounded_int_env(
    "ENAI_SESSION_MAX_ENTRIES", 2048, minimum=1, maximum=100000,
)
SESSION_TURN_WAIT_TIMEOUT_MS = _read_bounded_int_env(
    "ENAI_SESSION_TURN_WAIT_TIMEOUT_MS", 5000, minimum=0, maximum=30000,
)
ASK_MAX_CONCURRENT_REQUESTS = max(1, int(os.getenv("ASK_MAX_CONCURRENT_REQUESTS", "8")))
ASK_BACKPRESSURE_TIMEOUT_SECONDS = max(0.0, float(os.getenv("ASK_BACKPRESSURE_TIMEOUT_SECONDS", "0.0")))
ASK_RATE_LIMIT_PUBLIC_PER_MINUTE = max(1, int(os.getenv("ASK_RATE_LIMIT_PUBLIC_PER_MINUTE", "10")))
ASK_RATE_LIMIT_GATEWAY_PER_MINUTE = max(1, int(os.getenv("ASK_RATE_LIMIT_GATEWAY_PER_MINUTE", "30")))
ASK_RATE_LIMIT_PREAUTH_PER_MINUTE = max(1, int(os.getenv("ASK_RATE_LIMIT_PREAUTH_PER_MINUTE", "300")))
VECTOR_KNOWLEDGE_TOP_K = max(1, int(os.getenv("VECTOR_KNOWLEDGE_TOP_K", "6")))
VECTOR_KNOWLEDGE_SEARCH_MULTIPLIER = max(1, int(os.getenv("VECTOR_KNOWLEDGE_SEARCH_MULTIPLIER", "3")))
VECTOR_KNOWLEDGE_MAX_CHARS = max(500, int(os.getenv("VECTOR_KNOWLEDGE_MAX_CHARS", "9000")))
VECTOR_KNOWLEDGE_MAX_CHARS_EXPLANATION = max(
    500, int(os.getenv("VECTOR_KNOWLEDGE_MAX_CHARS_EXPLANATION", "18000"))
)
VECTOR_KNOWLEDGE_MAX_CHARS_KNOWLEDGE = max(
    500, int(os.getenv("VECTOR_KNOWLEDGE_MAX_CHARS_KNOWLEDGE", "24000"))
)
VECTOR_KNOWLEDGE_MAX_CHARS_REGULATORY = max(
    500, int(os.getenv("VECTOR_KNOWLEDGE_MAX_CHARS_REGULATORY", "45000"))
)
VECTOR_KNOWLEDGE_EMBEDDING_PROVIDER = os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_PROVIDER", "openai").strip().lower() or "openai"
VECTOR_KNOWLEDGE_EMBEDDING_API_MODE = (
    os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_API_MODE", "developer").strip().lower()
    or "developer"
)
VECTOR_KNOWLEDGE_EMBEDDING_CAPABILITY_PROBE_ENABLED = (
    os.getenv(
        "VECTOR_KNOWLEDGE_EMBEDDING_CAPABILITY_PROBE_ENABLED",
        "true" if ENAI_DEPLOYMENT_ENV in {"staging", "production"} else "false",
    )
    .strip()
    .lower()
    in ("1", "true", "yes", "on")
)
VECTOR_KNOWLEDGE_EMBEDDING_DIMENSION = max(1, int(os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_DIMENSION", "1536")))
VECTOR_KNOWLEDGE_EMBEDDING_MODEL = os.getenv("VECTOR_KNOWLEDGE_EMBEDDING_MODEL", "text-embedding-3-small").strip()
VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE = (
    os.getenv(
        "VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE",
        "legacy",
    ).strip().lower()
    or "legacy"
)
VECTOR_KNOWLEDGE_SCHEMA = os.getenv("VECTOR_KNOWLEDGE_SCHEMA", "knowledge").strip() or "knowledge"
VECTOR_KNOWLEDGE_STORAGE_BUCKET = os.getenv("VECTOR_KNOWLEDGE_STORAGE_BUCKET", "knowledge-documents").strip() or "knowledge-documents"
VECTOR_KNOWLEDGE_MIN_SIMILARITY = min(1.0, max(0.0, float(os.getenv("VECTOR_KNOWLEDGE_MIN_SIMILARITY", "0.2"))))
VECTOR_KNOWLEDGE_CHUNK_TARGET_TOKENS = max(100, int(os.getenv("VECTOR_KNOWLEDGE_CHUNK_TARGET_TOKENS", "650")))
VECTOR_KNOWLEDGE_CHUNK_OVERLAP_TOKENS = max(0, int(os.getenv("VECTOR_KNOWLEDGE_CHUNK_OVERLAP_TOKENS", "100")))
PROVENANCE_MIN_COVERAGE = min(
    1.0,
    max(0.0, float(os.getenv("PROVENANCE_MIN_COVERAGE", "0.8"))),
)

# Pipeline routing thresholds (env-overridable)
ANALYZER_CONFIDENCE_OVERRIDE_THRESHOLD = float(os.getenv("ANALYZER_CONFIDENCE_OVERRIDE_THRESHOLD", "0.8"))
ANALYZER_TOOL_MIN_SCORE = float(os.getenv("ANALYZER_TOOL_MIN_SCORE", "0.55"))
ROUTER_SEMANTIC_GAP_THRESHOLD = float(os.getenv("ROUTER_SEMANTIC_GAP_THRESHOLD", "0.08"))
TOOL_RELEVANCE_OVERLAP_THRESHOLD = float(os.getenv("TOOL_RELEVANCE_OVERLAP_THRESHOLD", "0.3"))
ANALYZER_TOPIC_MIN_SCORE = float(os.getenv("ANALYZER_TOPIC_MIN_SCORE", "0.2"))

# Reliability / circuit breaker settings
LLM_CB_FAILURE_THRESHOLD = max(1, int(os.getenv("LLM_CB_FAILURE_THRESHOLD", "5")))
LLM_CB_RESET_TIMEOUT_SECONDS = max(5, int(os.getenv("LLM_CB_RESET_TIMEOUT_SECONDS", "30")))
DB_CB_FAILURE_THRESHOLD = max(1, int(os.getenv("DB_CB_FAILURE_THRESHOLD", "5")))
DB_CB_RESET_TIMEOUT_SECONDS = max(5, int(os.getenv("DB_CB_RESET_TIMEOUT_SECONDS", "30")))

# Optional LLM cost telemetry rates (USD per 1K tokens).
# Defaults to 0 so deployments can explicitly configure their own pricing.
OPENAI_INPUT_COST_PER_1K_USD = float(os.getenv("OPENAI_INPUT_COST_PER_1K_USD", "0"))
OPENAI_OUTPUT_COST_PER_1K_USD = float(os.getenv("OPENAI_OUTPUT_COST_PER_1K_USD", "0"))
GEMINI_INPUT_COST_PER_1K_USD = float(os.getenv("GEMINI_INPUT_COST_PER_1K_USD", "0"))
GEMINI_OUTPUT_COST_PER_1K_USD = float(os.getenv("GEMINI_OUTPUT_COST_PER_1K_USD", "0"))
NVIDIA_INPUT_COST_PER_1K_USD = float(os.getenv("NVIDIA_INPUT_COST_PER_1K_USD", "0"))
NVIDIA_OUTPUT_COST_PER_1K_USD = float(os.getenv("NVIDIA_OUTPUT_COST_PER_1K_USD", "0"))
QWEN_INPUT_COST_PER_1K_USD = float(os.getenv("QWEN_INPUT_COST_PER_1K_USD", "0"))
QWEN_OUTPUT_COST_PER_1K_USD = float(os.getenv("QWEN_OUTPUT_COST_PER_1K_USD", "0"))
# Cached prompt tokens are billed below fresh ones. Left at 0, a provider's
# cached share is priced at its full input rate, so cost is over-stated
# rather than under-stated until an operator supplies the real figure.
GEMINI_CACHED_INPUT_COST_PER_1K_USD = float(os.getenv("GEMINI_CACHED_INPUT_COST_PER_1K_USD", "0"))
OPENAI_CACHED_INPUT_COST_PER_1K_USD = float(os.getenv("OPENAI_CACHED_INPUT_COST_PER_1K_USD", "0"))
NVIDIA_CACHED_INPUT_COST_PER_1K_USD = float(os.getenv("NVIDIA_CACHED_INPUT_COST_PER_1K_USD", "0"))
QWEN_CACHED_INPUT_COST_PER_1K_USD = float(os.getenv("QWEN_CACHED_INPUT_COST_PER_1K_USD", "0"))

# Memory Limits (PRODUCTION SAFETY: Prevents OOM errors)
MAX_RESULT_SIZE_MB = int(os.getenv("MAX_RESULT_SIZE_MB", "100"))

# ===================================================================
# Validation
# ===================================================================

def validate_runtime_settings(
    *,
    supabase_db_url: str | None,
    gateway_shared_secret: str | None,
    session_signing_secret: str | None,
    evaluate_admin_secret: str | None,
    auth_mode: str,
    deployment_env: str,
    release_sha: str | None = None,
    supabase_jwt_secret: str | None,
    enable_evaluate_endpoint: bool,
    allow_evaluate_endpoint: bool,
    model_type: str,
    google_api_key: str | None,
    nvidia_api_key: str | None = None,
    qwen_api_key: str | None = None,
    qwen_base_url: str = "",
    gateway_actor_assertion_mode: str = "optional",
    evidence_finalization_mode: str = "shadow",
    plan_validation_mode: str = "warn",
    openai_api_key: str | None = None,
    report_model_type: str | None = None,
    report_model: str | None = None,
    report_fallback_model_type: str | None = None,
    report_fallback_model: str | None = None,
    report_reasoning_effort: str | None = None,
    router_reasoning_effort: str | None = None,
    summarizer_reasoning_effort: str | None = None,
    report_track_analysis_mode: str = "disabled",
    report_max_generative_calls: int = 3,
    report_research_max_tracks: int = 4,
    report_research_max_workers: int = 3,
    vector_embedding_provider: str = "openai",
    vector_embedding_model: str = "text-embedding-3-small",
    vector_embedding_task_profile: str = "legacy",
    gemini_embedding_api_key: str | None = None,
    vector_embedding_api_mode: str = "developer",
) -> None:
    valid_auth_modes = {"gateway_only", "gateway_and_bearer"}
    valid_deployment_envs = {"development", "staging", "production", "test"}

    if auth_mode not in valid_auth_modes:
        raise RuntimeError(
            "Invalid ENAI_AUTH_MODE. Expected one of: gateway_only, gateway_and_bearer"
        )
    if evidence_finalization_mode not in {"off", "shadow", "enforce"}:
        raise RuntimeError(
            "Invalid ENAI_EVIDENCE_FINALIZATION_MODE. Expected one of: off, shadow, enforce"
        )
    if plan_validation_mode not in {"warn", "enforce"}:
        raise RuntimeError(
            "Invalid ENAI_PLAN_VALIDATION_MODE. Expected one of: warn, enforce"
        )
    if report_track_analysis_mode not in {"disabled", "shadow", "enabled"}:
        raise RuntimeError(
            "Invalid REPORT_TRACK_ANALYSIS_MODE. Expected one of: "
            "disabled, shadow, enabled"
        )
    if not 2 <= report_max_generative_calls <= 6:
        raise RuntimeError(
            "REPORT_MAX_GENERATIVE_CALLS must be between 2 and 6"
        )
    if not 1 <= report_research_max_tracks <= 8:
        raise RuntimeError(
            "REPORT_RESEARCH_MAX_TRACKS must be between 1 and 8"
        )
    if not 1 <= report_research_max_workers <= report_research_max_tracks:
        raise RuntimeError(
            "REPORT_RESEARCH_MAX_WORKERS must be between 1 and "
            "REPORT_RESEARCH_MAX_TRACKS"
        )
    if deployment_env not in valid_deployment_envs:
        raise RuntimeError(
            "Invalid ENAI_DEPLOYMENT_ENV. Expected one of: development, staging, production, test"
        )
    if gateway_actor_assertion_mode not in {"optional", "required"}:
        raise RuntimeError(
            "Invalid ENAI_GATEWAY_ACTOR_ASSERTION_MODE. Expected one of: optional, required"
        )
    if not supabase_db_url:
        raise RuntimeError("Missing SUPABASE_DB_URL")
    if not gateway_shared_secret:
        raise RuntimeError("Missing ENAI_GATEWAY_SECRET (or legacy GATEWAY_SHARED_SECRET)")
    if not session_signing_secret:
        raise RuntimeError("Missing ENAI_SESSION_SIGNING_SECRET (or legacy SESSION_SIGNING_SECRET)")
    if not evaluate_admin_secret:
        raise RuntimeError("Missing ENAI_EVALUATE_SECRET (or legacy EVALUATE_ADMIN_SECRET)")
    if auth_mode == "gateway_and_bearer" and not supabase_jwt_secret:
        raise RuntimeError("ENAI_AUTH_MODE=gateway_and_bearer requires SUPABASE_JWT_SECRET")
    if auth_mode == "gateway_and_bearer" and deployment_env != "test":
        raise RuntimeError(
            "ENAI_AUTH_MODE=gateway_and_bearer is temporarily restricted to test environments "
            "until direct callers use the server-owned entitlement path"
        )
    if enable_evaluate_endpoint:
        if deployment_env not in {"development", "test"}:
            raise RuntimeError(
                "ENABLE_EVALUATE_ENDPOINT is only allowed when ENAI_DEPLOYMENT_ENV is development or test"
            )
        if not allow_evaluate_endpoint:
            raise RuntimeError(
                "ENABLE_EVALUATE_ENDPOINT=true requires ALLOW_EVALUATE_ENDPOINT=true"
            )
    valid_model_types = {"gemini", "openai", "nvidia", "qwen"}
    if model_type not in valid_model_types:
        raise RuntimeError(
            "Invalid MODEL_TYPE. Expected one of: gemini, openai, nvidia, qwen"
        )
    if model_type == "gemini" and not google_api_key:
        raise RuntimeError("MODEL_TYPE=gemini but GOOGLE_API_KEY is missing")
    if model_type == "nvidia" and not nvidia_api_key:
        raise RuntimeError("MODEL_TYPE=nvidia but NVIDIA_API_KEY is missing")
    if model_type == "qwen":
        if not qwen_api_key:
            raise RuntimeError(
                "MODEL_TYPE=qwen but neither QWEN_API_KEY nor "
                "DASHSCOPE_API_KEY is set"
            )
        if not qwen_base_url:
            raise RuntimeError(
                "MODEL_TYPE=qwen but QWEN_BASE_URL is missing; set it to "
                "the OpenAI-compatible endpoint for your region"
            )
    # P5.4 (finding M11): OpenAI-primary deployments previously started without
    # a key and failed at first use; every selected provider now validates its
    # credential at startup like the other two.
    if model_type == "openai" and not openai_api_key:
        raise RuntimeError("MODEL_TYPE=openai but OPENAI_API_KEY is missing")
    normalized_embedding_provider = vector_embedding_provider.strip().lower()
    if normalized_embedding_provider == "google":
        normalized_embedding_provider = "gemini"
    if normalized_embedding_provider not in {"openai", "gemini"}:
        raise RuntimeError(
            "Invalid VECTOR_KNOWLEDGE_EMBEDDING_PROVIDER. "
            "Expected one of: openai, gemini"
        )
    if normalized_embedding_provider == "gemini":
        if vector_embedding_api_mode.strip().lower() != "developer":
            raise RuntimeError(
                "VECTOR_KNOWLEDGE_EMBEDDING_API_MODE must be 'developer'"
            )
        if not gemini_embedding_api_key:
            raise RuntimeError(
                "VECTOR_KNOWLEDGE_EMBEDDING_PROVIDER=gemini requires "
                "GEMINI_EMBEDDING_API_KEY"
            )
    normalized_task_profile = vector_embedding_task_profile.strip().lower()
    if normalized_task_profile not in {
        "legacy",
        "retrieval_document_query_v1",
    }:
        raise RuntimeError(
            "VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE must be "
            "'legacy' or 'retrieval_document_query_v1'"
        )
    if normalized_task_profile == "retrieval_document_query_v1":
        if normalized_embedding_provider != "gemini":
            raise RuntimeError(
                "VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE="
                "retrieval_document_query_v1 requires Gemini"
            )
        if (
            vector_embedding_model.strip().removeprefix("models/")
            != "gemini-embedding-001"
        ):
            raise RuntimeError(
                "retrieval_document_query_v1 requires "
                "gemini-embedding-001"
            )
    if report_model and not report_model_type:
        raise RuntimeError("REPORT_MODEL requires REPORT_MODEL_TYPE")
    if report_model_type:
        if report_model_type not in valid_model_types:
            raise RuntimeError(
                "Invalid REPORT_MODEL_TYPE. Expected one of: gemini, openai, "
                "nvidia, qwen"
            )
        if not report_model:
            raise RuntimeError(
                "REPORT_MODEL_TYPE requires REPORT_MODEL"
            )
        report_key = {
            "gemini": google_api_key,
            "openai": openai_api_key,
            "nvidia": nvidia_api_key,
            "qwen": qwen_api_key,
        }[report_model_type]
        if not report_key:
            key_name = {
                "gemini": "GOOGLE_API_KEY",
                "openai": "OPENAI_API_KEY",
                "nvidia": "NVIDIA_API_KEY",
                "qwen": "QWEN_API_KEY",
            }[report_model_type]
            raise RuntimeError(
                f"REPORT_MODEL_TYPE={report_model_type} but {key_name} is missing"
            )
    if report_fallback_model and not report_fallback_model_type:
        raise RuntimeError(
            "REPORT_FALLBACK_MODEL requires REPORT_FALLBACK_MODEL_TYPE"
        )
    if report_fallback_model_type:
        if report_fallback_model_type not in valid_model_types:
            raise RuntimeError(
                "Invalid REPORT_FALLBACK_MODEL_TYPE. Expected one of: gemini, "
                "openai, nvidia, qwen"
            )
        if not report_fallback_model:
            raise RuntimeError(
                "REPORT_FALLBACK_MODEL_TYPE requires REPORT_FALLBACK_MODEL"
            )
        # Retrying on the provider that just timed out is not a fallback: the
        # no-replay policy bars same-provider replay precisely because that
        # attempt may already have been billed.
        if report_fallback_model_type == report_model_type:
            raise RuntimeError(
                "REPORT_FALLBACK_MODEL_TYPE must name a different provider "
                "than REPORT_MODEL_TYPE"
            )
        fallback_key = {
            "gemini": google_api_key,
            "openai": openai_api_key,
            "nvidia": nvidia_api_key,
            "qwen": qwen_api_key,
        }[report_fallback_model_type]
        if not fallback_key:
            key_name = {
                "gemini": "GOOGLE_API_KEY",
                "openai": "OPENAI_API_KEY",
                "nvidia": "NVIDIA_API_KEY",
                "qwen": "QWEN_API_KEY",
            }[report_fallback_model_type]
            raise RuntimeError(
                f"REPORT_FALLBACK_MODEL_TYPE={report_fallback_model_type} but "
                f"{key_name} is missing"
            )
    valid_standard_reasoning_efforts = {
        "none",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }
    for setting_name, reasoning_effort in (
        ("ROUTER_REASONING_EFFORT", router_reasoning_effort),
        ("SUMMARIZER_REASONING_EFFORT", summarizer_reasoning_effort),
    ):
        if (
            reasoning_effort
            and reasoning_effort not in valid_standard_reasoning_efforts
        ):
            raise RuntimeError(
                f"Invalid {setting_name}. Expected one of: "
                "none, low, medium, high, xhigh, max"
            )
    valid_reasoning_efforts = {
        "none",
        "minimal",
        "low",
        "medium",
        "high",
        "xhigh",
        "max",
    }
    if (
        report_reasoning_effort
        and report_reasoning_effort not in valid_reasoning_efforts
    ):
        raise RuntimeError(
            "Invalid REPORT_REASONING_EFFORT. Expected one of: "
            "none, minimal, low, medium, high, xhigh, max"
        )
    normalized_release_sha = normalize_release_sha(release_sha)
    if deployment_env in {"staging", "production"} and not normalized_release_sha:
        raise RuntimeError("ENAI_RELEASE_SHA is required in staging and production")


validate_runtime_settings(
    supabase_db_url=SUPABASE_DB_URL,
    gateway_shared_secret=GATEWAY_SHARED_SECRET,
    session_signing_secret=SESSION_SIGNING_SECRET,
    evaluate_admin_secret=EVALUATE_ADMIN_SECRET,
    auth_mode=ENAI_AUTH_MODE,
    deployment_env=ENAI_DEPLOYMENT_ENV,
    release_sha=RELEASE_SHA,
    supabase_jwt_secret=SUPABASE_JWT_SECRET,
    enable_evaluate_endpoint=ENABLE_EVALUATE_ENDPOINT,
    allow_evaluate_endpoint=ALLOW_EVALUATE_ENDPOINT,
    model_type=MODEL_TYPE,
    google_api_key=GOOGLE_API_KEY,
    nvidia_api_key=NVIDIA_API_KEY,
    qwen_api_key=QWEN_API_KEY,
    qwen_base_url=QWEN_BASE_URL,
    gateway_actor_assertion_mode=GATEWAY_ACTOR_ASSERTION_MODE,
    evidence_finalization_mode=EVIDENCE_FINALIZATION_MODE,
    plan_validation_mode=PLAN_VALIDATION_MODE,
    openai_api_key=OPENAI_API_KEY,
    report_model_type=REPORT_MODEL_TYPE,
    report_model=REPORT_MODEL,
    report_fallback_model_type=REPORT_FALLBACK_MODEL_TYPE,
    report_fallback_model=REPORT_FALLBACK_MODEL,
    report_reasoning_effort=REPORT_REASONING_EFFORT,
    router_reasoning_effort=ROUTER_REASONING_EFFORT,
    summarizer_reasoning_effort=SUMMARIZER_REASONING_EFFORT,
    report_track_analysis_mode=REPORT_TRACK_ANALYSIS_MODE,
    report_max_generative_calls=REPORT_MAX_GENERATIVE_CALLS,
    report_research_max_tracks=REPORT_RESEARCH_MAX_TRACKS,
    report_research_max_workers=REPORT_RESEARCH_MAX_WORKERS,
    vector_embedding_provider=VECTOR_KNOWLEDGE_EMBEDDING_PROVIDER,
    vector_embedding_model=VECTOR_KNOWLEDGE_EMBEDDING_MODEL,
    vector_embedding_task_profile=(
        VECTOR_KNOWLEDGE_EMBEDDING_TASK_PROFILE
    ),
    gemini_embedding_api_key=GEMINI_EMBEDDING_API_KEY,
    vector_embedding_api_mode=VECTOR_KNOWLEDGE_EMBEDDING_API_MODE,
)

# ===================================================================
# Database Configuration
# ===================================================================

# Allowed tables for SQL validation (whitelist)
STATIC_ALLOWED_TABLES = {
    "dates_mv",
    "entities_mv",
    "price_with_usd",
    "tariff_with_usd",
    "tech_quantity_view",
    "trade_derived_entities",
    "monthly_cpi_mv",
    "energy_balance_long_mv",
    "mv_balancing_trade_with_tariff",
    # Plant Analytics views (shared with the dashboard's Plant Analytics tab).
    "trade_by_ownership",
    "ownership_concentration",
    "by_capacity",
    "by_commissioning",
    "capacity_factor",
    # Network & Supply view (regulated end-user tariff components, GEL/kWh).
    "demand_tariff_mv",
}

ALLOWED_TABLES = set(STATIC_ALLOWED_TABLES)

# Allowed PostgreSQL-specific functions (Anonymous in sqlglot).
# Standard SQL functions (SUM, AVG, ROUND, CAST, etc.) are recognized by
# sqlglot as named classes and allowed implicitly.  Only functions that
# sqlglot cannot classify end up as Anonymous nodes — these must be on
# this allowlist or they are rejected by simple_table_whitelist_check().
ALLOWED_PG_FUNCTIONS = {
    # PostgreSQL-specific functions that sqlglot classifies as Anonymous.
    # Standard SQL functions (SUM, ROUND, CAST, COALESCE, window functions,
    # etc.) are recognized by sqlglot as named Func subclasses and are
    # allowed implicitly — they do NOT need to be listed here.
    #
    # NEVER add to this list: pg_sleep, pg_read_file, pg_terminate_backend,
    # pg_cancel_backend, set_config, dblink, lo_import, lo_export, pg_ls_dir,
    # pg_stat_file, pg_advisory_lock, pg_reload_conf, query_to_xml,
    # inet_server_addr, inet_client_addr, current_setting.
    "make_date", "age",
    "replace",
    "clock_timestamp", "statement_timestamp",
    "regexp_matches", "regexp_split_to_table",
    "json_build_object", "jsonb_build_object",
    "row_to_json", "jsonb_agg",
}

# Named sqlglot Func subclasses that leak server info or pose risk.
# These bypass the Anonymous check, so we deny them explicitly.
DENIED_SQL_FUNC_CLASSES = {
    "currentdatabase", "currentversion", "currentuser",
    "sessionuser", "currentschema",
}

# Table synonyms for auto-correction
TABLE_SYNONYMS = {
    "prices": "price",
    "tariffs": "tariff_gen",
    "price_usd": "price_with_usd",
    "tariff_usd": "tariff_with_usd",
    "price_with_usd": "price_with_usd",
}

# Column synonyms for auto-correction
COLUMN_SYNONYMS = {
    "tech_type": "type_tech",
    "quantity_mwh": "quantity_tech",
}

# Pre-compiled regex patterns for SQL synonym replacement (performance)
SYNONYM_PATTERNS = [
    (re.compile(r"\bprices\b", re.IGNORECASE), "price_with_usd"),
    (re.compile(r"\btariffs\b", re.IGNORECASE), "tariff_with_usd"),
    (re.compile(r"\btech_quantity\b", re.IGNORECASE), "tech_quantity_view"),
    (re.compile(r"\btrade\b", re.IGNORECASE), "trade_derived_entities"),
    (re.compile(r"\bentities\b", re.IGNORECASE), "entities_mv"),
    (re.compile(r"\bmonthly_cpi\b", re.IGNORECASE), "monthly_cpi_mv"),
    (re.compile(r"\benergy_balance_long\b", re.IGNORECASE), "energy_balance_long_mv"),
]

# Pre-compiled regex for LIMIT detection
LIMIT_PATTERN = re.compile(r"\bLIMIT\s*\d+\b", re.IGNORECASE)

# ===================================================================
# Analysis Configuration
# ===================================================================

# Seasonal months (canonical source of truth; tuples for immutability)
SUMMER_MONTHS = (4, 5, 6, 7)
WINTER_MONTHS = (1, 2, 3, 8, 9, 10, 11, 12)

# Balancing segment normalizer
BALANCING_SEGMENT_NORMALIZER = "LOWER(REPLACE(segment, ' ', '_'))"

# Balancing share pivot SQL — canonical definition lives in agent/sql_executor.py.
# Do not define a separate copy here to avoid drift.
