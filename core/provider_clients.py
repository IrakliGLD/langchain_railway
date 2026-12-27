"""Direct calls to the OpenAI and Google SDKs.

A client sends one request and returns only what the application reads: the
text, the token counts and why the reply ended. Each SDK is imported when its
first client is built, so startup stays light.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any

# These models have no Chat Completions endpoint.
_RESPONSES_ONLY = ("gpt-5-pro", "gpt-5.2-pro", "gpt-5.4-pro", "gpt-5.5-pro")
# The finish reasons, in lower case, that mean the provider stopped before the model was done.
_ENDED_EARLY = frozenset({
    "length", "max_tokens", "content_filter", "safety", "recitation", "blocklist", "prohibited_content", "spii",
})


@dataclass(frozen=True)
class Reply:
    content: str
    usage_metadata: dict[str, Any] | None = None
    response_metadata: dict[str, Any] = field(default_factory=dict)
    # What the model passed to the one function it was given. Text until parsed.
    arguments: str | dict[str, Any] | None = None

    @property
    def cut_off(self) -> str | None:
        """Why the provider ended this reply early, or None when the model finished it."""
        if self.response_metadata.get("status") == "incomplete":
            return (self.response_metadata.get("incomplete_details") or {}).get("reason") or "incomplete"
        ended = self.response_metadata.get("finish_reason")
        return ended if str(ended).lower() in _ENDED_EARLY else None


class IncompleteReply(ValueError):
    """The provider ended the reply early, so what arrived may be only part of the answer."""


@dataclass(frozen=True)
class _Output:
    """The shape a reply must have: a JSON schema whose title is its name."""

    method: str
    schema: dict[str, Any]

    @property
    def name(self) -> str:
        return self.schema["title"]

    @property
    def body(self) -> dict[str, Any]:
        return {key: value for key, value in self.schema.items() if key not in ("title", "description")}

    @property
    def label(self) -> dict[str, Any]:
        """OpenAI wants the name and description beside the schema."""
        described = {"description": self.schema["description"]} if self.schema.get("description") else {}
        return {"name": self.name, **described, "strict": True}


class _Client:
    limit_option = "max_tokens"

    def invoke(self, messages, **options) -> Reply:
        return self._send(messages, None, **options)

    def with_output_limit(self, tokens: int) -> _Limited:
        """This client with a limit on what the model may write. Its thinking counts too."""
        return _Limited(self, tokens)

    def with_structured_output(self, schema: dict[str, Any], *, method: str) -> _Structured:
        if method not in ("json_schema", "function_calling"):
            raise ValueError(f"Unsupported structured output method: {method}")
        return _Structured(self, _Output(method, schema))


@dataclass(frozen=True)
class _Limited:
    client: Any
    tokens: int

    def invoke(self, messages, **options) -> Reply:
        return self.client.invoke(messages, **{self.client.limit_option: self.tokens}, **options)


@dataclass(frozen=True)
class _Structured:
    client: Any
    output: _Output

    def invoke(self, messages, **options) -> dict[str, Any]:
        reply = self.client._send(messages, self.output, **options)
        parsed = error = None
        if reply.cut_off:
            error = IncompleteReply(f"The provider ended the reply early: {reply.cut_off}")
        elif self.output.method == "function_calling":
            parsed = reply.arguments
            if isinstance(parsed, str):
                try:
                    parsed = json.loads(parsed, strict=False)
                except ValueError:
                    parsed = None
        else:
            try:
                parsed = _parse(reply.content)
            except ValueError as exc:
                error = exc
        return {"raw": reply, "parsed": parsed, "parsing_error": error}


def _parse(text: str) -> Any:
    """Read JSON, fenced or not. Part of an object is an error: nothing later can tell that the rest is missing."""
    fenced = None if text.lstrip().startswith(("{", "[")) else re.search(r"```(?:json)?(.*)", text, re.DOTALL)
    if fenced:
        text = fenced[1].strip("`\n ")
    # Some models leave raw line breaks inside strings.
    return json.loads(text, strict=False)


def _usage(prompt, completion, total, cached=None, written=None) -> dict[str, Any]:
    return {
        "input_tokens": prompt or 0, "output_tokens": completion or 0, "total_tokens": total or 0,
        "input_token_details": {"cache_read": cached or 0, "cache_creation": written or 0},
    }


class OpenAIChat(_Client):
    """OpenAI, and any endpoint that speaks its Chat Completions protocol."""

    def __init__(self, *, model, openai_api_key, max_retries=0, request_timeout=None, base_url=None, use_responses_api=None, **options):
        from openai import OpenAI

        self.model = model
        self._options = options
        self._responses = (model.startswith(_RESPONSES_ONLY) or "codex" in model) if use_responses_api is None else use_responses_api
        self._client = OpenAI(
            api_key=openai_api_key, base_url=base_url or os.getenv("OPENAI_API_BASE") or None,
            timeout=request_timeout, max_retries=max_retries,
        )

    def _send(self, messages, output, **overrides) -> Reply:
        options = {**self._options, **overrides}
        name = self.model.lower()
        # GPT-5 reasoning models reject every temperature except their default.
        if name.startswith("gpt-5") and "chat" not in name and options.get("reasoning_effort") != "none":
            options.pop("temperature", None)
        return (self._respond if self._responses else self._complete)(messages, output, options)

    def _complete(self, messages, output, options) -> Reply:
        if "max_tokens" in options:
            options["max_completion_tokens"] = options.pop("max_tokens")
        if output:
            if output.method == "json_schema":
                options["response_format"] = {"type": "json_schema", "json_schema": {**output.label, "schema": output.body}}
            else:
                options["tools"] = [{"type": "function", "function": {**output.label, "parameters": output.body}}]
                options["tool_choice"] = {"type": "function", "function": {"name": output.name}}
                options["parallel_tool_calls"] = False
        # The o-series calls the system role "developer".
        system = "developer" if re.match(r"o\d", self.model) else "system"
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": system if role == "system" else role, "content": content} for role, content in messages],
            **options,
        )
        if not response.choices:
            raise ValueError("the provider returned no choices")
        choice, usage = response.choices[0], response.usage
        details = getattr(usage, "prompt_tokens_details", None)
        calls = choice.message.tool_calls or []
        return Reply(
            choice.message.content or "",
            usage and _usage(usage.prompt_tokens, usage.completion_tokens, usage.total_tokens,
                             getattr(details, "cached_tokens", None), getattr(details, "cache_write_tokens", None)),
            {"finish_reason": choice.finish_reason},
            calls[0].function.arguments if calls else None,
        )

    def _respond(self, messages, output, options) -> Reply:
        if "max_tokens" in options:
            options["max_output_tokens"] = options.pop("max_tokens")
        if "reasoning_effort" in options:
            options["reasoning"] = {"effort": options.pop("reasoning_effort")}
        if output:
            if output.method == "json_schema":
                options["text"] = {"format": {"type": "json_schema", **output.label, "schema": output.body}}
            else:
                options["tools"] = [{"type": "function", **output.label, "parameters": output.body}]
                options["tool_choice"] = {"type": "function", "name": output.name}
                options["parallel_tool_calls"] = False
        response = self._client.responses.create(
            model=self.model, input=[{"role": role, "content": content} for role, content in messages], **options,
        )
        if response.error:
            raise ValueError("the provider returned an error instead of a reply")
        usage, incomplete = response.usage, response.incomplete_details
        details = getattr(usage, "input_tokens_details", None)
        calls = [item for item in response.output if item.type == "function_call"]
        return Reply(
            response.output_text,
            usage and _usage(usage.input_tokens, usage.output_tokens, usage.total_tokens,
                             getattr(details, "cached_tokens", None), getattr(details, "cache_write_tokens", None)),
            {"status": response.status, "incomplete_details": incomplete and {"reason": incomplete.reason}},
            calls[0].arguments if calls else None,
        )


class GeminiChat(_Client):
    """Gemini. The system text goes first in the user turn, as these prompts were written for."""

    limit_option = "max_output_tokens"

    def __init__(self, *, model, google_api_key, max_retries=1, request_timeout=None, **options):
        from google import genai

        self.model = model
        # Gemini 3 loops below its default temperature.
        self._options = {"temperature": 1.0 if "gemini-3" in model else 0.7, **options}
        self._retries, self._timeout = max_retries, request_timeout
        self._client = genai.Client(api_key=google_api_key, vertexai=False)

    def _send(self, messages, output, *, timeout=None, max_retries=None, **overrides) -> Reply:
        from google.genai import types

        options = {**self._options, **overrides}
        seconds = self._timeout if timeout is None else timeout
        thinking = {key: options.pop(key) for key in ("thinking_budget", "thinking_level") if key in options}
        if thinking:
            options["thinking_config"] = types.ThinkingConfig(**thinking)
        if output and output.method == "json_schema":
            options["response_mime_type"] = "application/json"
            options["response_json_schema"] = output.schema
        elif output:
            options["tools"] = [types.Tool(function_declarations=[types.FunctionDeclaration(
                name=output.name, description=output.schema.get("description"), parameters_json_schema=output.body)])]
            options["tool_config"] = types.ToolConfig(function_calling_config=types.FunctionCallingConfig(
                mode="ANY", allowed_function_names=[output.name]))
        response = self._client.models.generate_content(
            model=self.model,
            contents=[types.Content(role="user", parts=[types.Part(text=text) for _, text in messages])],
            config=types.GenerateContentConfig(**options, http_options=types.HttpOptions(
                timeout=None if seconds is None else max(1, int(seconds * 1000)),
                # "attempts" counts the first call.
                retry_options=types.HttpRetryOptions(attempts=max_retries or self._retries),
            )),
        )
        candidate = response.candidates[0] if response.candidates else None
        parts = (candidate.content and candidate.content.parts or []) if candidate else []
        ended = candidate.finish_reason if candidate else getattr(response.prompt_feedback, "block_reason", None)
        usage = response.usage_metadata
        return Reply(
            "".join(part.text for part in parts if part.text and not part.thought),
            usage and _usage(usage.prompt_token_count, (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0),
                             usage.total_token_count, usage.cached_content_token_count),
            {"finish_reason": getattr(ended, "name", ended)},
            next((dict(part.function_call.args or {}) for part in parts if part.function_call), None),
        )
