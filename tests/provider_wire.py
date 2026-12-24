"""Every way this application calls a model provider, answered by a synthetic provider.

``record`` returns what was sent and what the application reads from the reply.
The committed recording was made with the LangChain clients this repo used before,
so the direct clients can be held to the same requests. No socket is opened.
"""

import json
from contextlib import contextmanager
from unittest.mock import patch

TEXT = "Synthetic reply"
PAYLOAD = {"title": "Synthetic", "count": 2, "note": None}
SCHEMA = {
    "title": "SyntheticDraft", "description": "A synthetic draft.", "type": "object", "additionalProperties": False,
    "properties": {"title": {"type": "string"}, "count": {"type": "integer"},
                   "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
    "required": ["title", "count", "note"],
}
MESSAGES = [("system", "system rules"), ("user", "question")]
CACHED = [("system", "system rules"), ("user", [
    {"type": "text", "text": "stable prefix", "prompt_cache_breakpoint": {"mode": "explicit"}},
    {"type": "text", "text": "dynamic suffix"},
])]
CACHE_ARGS = {"prompt_cache_key": "enai-analyzer-test", "prompt_cache_options": {"mode": "explicit", "ttl": "30m"}}

OPENAI = {"model": "gpt-5.6-terra", "openai_api_key": "synthetic", "max_retries": 0}
OTHER = {**OPENAI, "model": "synthetic/model", "base_url": "https://compatible.invalid/v1", "temperature": 0.2, "max_tokens": 900}
REPORT = {**OPENAI, "max_tokens": 8192, "request_timeout": 300}
RESPONSES = {**REPORT, "use_responses_api": True, "reasoning_effort": "medium"}
COMPATIBLE = {**REPORT, "model": "synthetic/model", "base_url": "https://compatible.invalid/v1"}
GEMINI = {"model": "gemini-2.5-flash", "google_api_key": "synthetic", "max_retries": 1}
GEMINI_CHAT = {**GEMINI, "temperature": 0, "request_timeout": 45.0}
GEMINI_REPORT = {**GEMINI, "model": "gemini-3.6-flash", "max_output_tokens": 8192, "request_timeout": 300}
GEMINI_CALL = {"timeout": 12.5, "max_retries": 1}

# name: (client, constructor arguments, messages, call arguments, structured output method)
CALLS = {
    "openai": ("openai", {**OPENAI, "temperature": 0, "request_timeout": 60.0}, MESSAGES, {"timeout": 12.5}, None),
    "openai_unbounded": ("openai", {**OPENAI, "temperature": 0}, MESSAGES, {"timeout": 12.5}, None),
    "openai_older_model": ("openai", {**OPENAI, "model": "gpt-4o-mini", "temperature": 0}, MESSAGES, {"timeout": 12.5}, None),
    "openai_o_series": ("openai", {**OPENAI, "model": "o4-mini", "reasoning_effort": "low"}, MESSAGES, {"timeout": 12.5}, None),
    "openai_reasoning": ("openai", {**OPENAI, "reasoning_effort": "medium"}, MESSAGES, {"timeout": 12.5}, None),
    "openai_prompt_cache": ("openai", {**OPENAI, "reasoning_effort": "medium"}, CACHED, {"timeout": 12.5, **CACHE_ARGS}, None),
    "openai_resampled": ("openai", {**OPENAI, "temperature": 0}, MESSAGES, {"timeout": 12.5, "temperature": 0.4}, None),
    "compatible": ("openai", OTHER, MESSAGES, {"timeout": 12.5}, None),
    "report_openai": ("openai", RESPONSES, MESSAGES, {"timeout": 200.0}, None),
    "report_openai_resampled": ("openai", RESPONSES, MESSAGES, {"timeout": 200.0, "temperature": 0.4}, None),
    "report_compatible": ("openai", {**COMPATIBLE, "reasoning_effort": "medium"}, MESSAGES, {"timeout": 200.0}, None),
    **{f"report_openai_{m}": ("openai", RESPONSES, MESSAGES, {"timeout": 200.0}, m) for m in ("json_schema", "function_calling")},
    **{f"report_compatible_{m}": ("openai", COMPATIBLE, MESSAGES, {"timeout": 200.0}, m) for m in ("json_schema", "function_calling")},
    "gemini": ("gemini", GEMINI_CHAT, MESSAGES, GEMINI_CALL, None),
    "gemini_thinking_budget": ("gemini", {**GEMINI_CHAT, "thinking_budget": 0}, MESSAGES, GEMINI_CALL, None),
    "gemini_resampled": ("gemini", GEMINI_CHAT, MESSAGES, {**GEMINI_CALL, "temperature": 0.4}, None),
    "report_gemini_default_temperature": ("gemini", {**GEMINI_REPORT, "model": "gemini-2.5-pro"}, MESSAGES, GEMINI_CALL, None),
    "report_compatible_resampled": ("openai", COMPATIBLE, MESSAGES, {"timeout": 200.0, "temperature": 0.4}, "function_calling"),
    "report_gemini": ("gemini", {**GEMINI_REPORT, "thinking_level": "medium"}, MESSAGES, GEMINI_CALL, None),
    **{f"report_gemini_{m}": ("gemini", GEMINI_REPORT, MESSAGES, GEMINI_CALL, m) for m in ("json_schema", "function_calling")},
}
# The schemas the report writer really sends, by the name of their constant.
REPORT_SCHEMAS = tuple(f"_REPORT_{name}_SCHEMA" for name in ("RESEARCH_PLAN", "DOCUMENT_DRAFT", "DOCUMENT_REPAIR", "DOCUMENT_SECTION_BATCH"))
FAILURES = {**{str(code): code for code in (400, 401, 403, 404, 408, 409, 422, 429, 500, 503)}, "timeout": "timeout", "connection": "connection"}
REPLIES = ("cut_off", "empty", "refused", "no_usage", "cache_write", "not_json")


def reply(url, sent, variant=""):
    structured = "text" in sent or "response_format" in sent or "tools" in sent or "responseMimeType" in sent.get("generationConfig", {})
    text = json.dumps(PAYLOAD) if structured else TEXT
    if isinstance(variant, dict):
        text, variant = variant["text"], ""
    text = {"cut_off": text[:9], "empty": "", "refused": "", "not_json": "not json"}.get(variant, text)
    calls = [] if variant in ("empty", "refused") or "tools" not in sent else [text]
    if "generateContent" in url:
        part = {"functionCall": {"name": "SyntheticDraft", "args": PAYLOAD}} if calls else {"text": text, "thoughtSignature": "c3ludGhldGlj"}
        body = {"candidates": [{"content": {"role": "model", "parts": [] if not text else [part]}, "index": 0,
                                "finishReason": {"cut_off": "MAX_TOKENS", "refused": "SAFETY"}.get(variant, "STOP")}],
                "usageMetadata": {"promptTokenCount": 1000, "candidatesTokenCount": 200, "thoughtsTokenCount": 50,
                                  "cachedContentTokenCount": 400, "totalTokenCount": 1250}, "modelVersion": "synthetic"}
        if variant == "no_usage":
            del body["usageMetadata"]
        return body
    if url.endswith("/responses"):
        if calls:
            output = [{"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "SyntheticDraft", "arguments": text, "status": "completed"}]
        else:
            block = {"type": "refusal", "refusal": "no"} if variant == "refused" else {"type": "output_text", "text": text, "annotations": []}
            output = [{"type": "reasoning", "id": "rs_1", "summary": []},
                      {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed", "content": [block]}]
        body = {"id": "resp_1", "object": "response", "created_at": 1, "model": "synthetic", "output": output,
                "status": "incomplete" if variant == "cut_off" else "completed", "error": None, "parallel_tool_calls": True,
                "incomplete_details": {"reason": "max_output_tokens"} if variant == "cut_off" else None, "tool_choice": "auto", "tools": [],
                "max_output_tokens": 8192,
                "usage": {"input_tokens": 1000, "output_tokens": 250, "total_tokens": 1250,
                          "input_tokens_details": {"cached_tokens": 400}, "output_tokens_details": {"reasoning_tokens": 50}}}
        if variant == "no_usage":
            body["usage"] = None
        if variant == "nothing_written":
            body |= {"output": [], "status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}
        return body
    message = {"role": "assistant", "content": None if calls or variant == "refused" else text, "refusal": "no" if variant == "refused" else None}
    if calls:
        message["tool_calls"] = [{"id": "c1", "type": "function", "function": {"name": "SyntheticDraft", "arguments": text}}]
    body = {"id": "c1", "object": "chat.completion", "created": 1, "model": "synthetic",
            "choices": [{"index": 0, "message": message, "finish_reason": "length" if variant == "cut_off" else "stop", "logprobs": None}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 250, "total_tokens": 1250,
                      "prompt_tokens_details": {"cached_tokens": 400}, "completion_tokens_details": {"reasoning_tokens": 50}}}
    if variant == "no_usage":
        del body["usage"]
    if variant == "cache_write":
        body["usage"]["prompt_tokens_details"]["cache_write_tokens"] = 300
    return body


@contextmanager
def provider(variant=""):
    """Answer every HTTP request in this process and list what was sent."""
    import httpx

    sent = []

    def handle(self, request):
        body = json.loads(request.read() or b"{}")
        headers = {k: v for k, v in request.headers.items() if k in ("authorization", "x-goog-api-key", "openai-organization")}
        sent.append({"url": str(request.url), "headers": headers, "body": body, "timeout": request.extensions.get("timeout", {}).get("read")})
        if variant == "timeout":
            raise httpx.ReadTimeout("synthetic", request=request)
        if variant == "connection":
            raise httpx.ConnectError("synthetic", request=request)
        if isinstance(variant, int):
            return httpx.Response(variant, json={"error": {"message": "synthetic", "code": variant, "status": "SYNTHETIC"}}, request=request)
        if variant == "blocked":
            return httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}}, request=request)
        if variant == "error_body":
            return httpx.Response(200, json={"error": {"message": "synthetic", "code": "synthetic"}}, request=request)
        if request.url.path.endswith("/embeddings"):
            rows = body["input"] if isinstance(body["input"], list) else [body["input"]]
            rows = rows[1:] if variant == "one_missing" else rows
            return httpx.Response(200, json={"object": "list", "model": "synthetic", "usage": {"prompt_tokens": 1, "total_tokens": 1}, "data": [
                {"object": "embedding", "index": i, "embedding": [float(i), 0.5, 0.25]} for i in range(len(rows))]}, request=request)
        return httpx.Response(200, json=reply(str(request.url), body, variant), request=request)

    with patch("httpx.HTTPTransport.handle_request", handle):
        yield sent


def read(message):
    """Only what the application takes from a reply."""
    from core import llm

    raw = message["raw"] if isinstance(message, dict) else message
    try:
        text = llm._message_text(raw)
    except ValueError:
        text = None
    seen = {"text": text, "is_text": isinstance(raw.content, str), "tokens": list(llm._extract_token_usage(raw)),
            "cached": llm._extract_cached_prompt_tokens(raw), "cache_write": llm._extract_cache_write_tokens(raw),
            "diagnostics": list(llm._response_diagnostics(raw))}
    if isinstance(message, dict):
        seen |= {"keys": sorted(message), "parsed": message["parsed"], "parse_failed": message["parsing_error"] is not None}
    return seen


_built = {}


def build(cls, arguments):
    """Building a client loads certificates, so build each one once, as the application does."""
    key = (cls, json.dumps(arguments, sort_keys=True))
    if key not in _built:
        _built[key] = cls(**arguments)
    return _built[key]


def call(clients, name, variant="", schema=SCHEMA):
    from utils.provider_attempts import classify_provider_failure

    kind, built, messages, arguments, method = CALLS[name]
    with provider(variant) as sent:
        client = build(clients[kind], built)
        try:
            if method:
                client = client.with_structured_output(schema, method=method)
            result = read(client.invoke(messages, **arguments))
        except Exception as error:
            result = {"failure": classify_provider_failure(error).value}
    return {"sent": sent, "result": result}


# More tokens than one text may have, and more than one request may have.
LONG_TEXTS = {"long_text": ["short", "ab" * 8000, "last"], "long_request": ["a" * 8191] * 40 + ["b" * 8192]}


def embed(embed_documents, texts):
    """What is sent for texts over the provider's limits. One byte stands for one token, so no token file is needed."""
    class ByteTokens:
        def encode_ordinary(self, text):
            return list(text.encode())

        encode = encode_ordinary

    with patch("tiktoken.get_encoding", lambda name: ByteTokens()), patch("tiktoken.encoding_for_model", lambda name: ByteTokens()):
        with provider() as sent:
            vectors = embed_documents(texts)
    return {"requests": [[len(item) for item in request["body"]["input"]] for request in sent], "vectors": vectors}


def record(clients):
    answers = {name: call(clients, name) for name in CALLS}
    kinds = ("openai", "report_openai", "report_openai_json_schema", "report_compatible_function_calling", "gemini")
    failures = {f"{name}/{label}": call(clients, name, variant)["result"] | {"requests": len(call(clients, name, variant)["sent"])}
                for name in ("openai", "report_openai", "gemini") for label, variant in FAILURES.items()}
    from core import llm

    schemas = {f"{name}/{schema}": call(clients, name, schema=getattr(llm, schema))["sent"][0]["body"]
               for name in ("report_openai_json_schema", "report_compatible_function_calling") for schema in REPORT_SCHEMAS}
    return {"answers": answers, "schemas": schemas, "failures": failures,
            "replies": {f"{name}/{variant}": call(clients, name, variant)["result"] for name in kinds for variant in REPLIES}}
