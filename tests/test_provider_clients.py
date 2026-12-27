"""The direct provider clients send what the LangChain clients sent, except for the changes named here."""

import json
import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

from core import provider_clients  # noqa: E402
from core.provider_clients import GeminiChat, OpenAIChat, Reply, _Client  # noqa: E402
from tests import provider_wire as wire  # noqa: E402
from tests.provider_wire import provider  # noqa: E402

ROOT = Path(__file__).parents[1]
RECORDED = json.loads((ROOT / "tests/fixtures/provider_wire.json").read_text(encoding="utf8"))
CLIENTS = {"openai": OpenAIChat, "gemini": GeminiChat}

# Deliberate changes.
# A structured report call dropped the per-call deadline and the resampling temperature.
KEPT_DEADLINE = {name: arguments["timeout"] for name, (_, _, _, arguments, method) in wire.CALLS.items() if method}
KEPT_TEMPERATURE = {"report_compatible_resampled": 0.4}
# GPT-5 reasoning models reject a temperature, so a resampled call must leave it out.
NO_TEMPERATURE = {"openai_resampled"}
# A reply that was cut off was read as a shorter one (audit F32). It is now an error.
CUT_OFF = {"parsed": None, "parse_failed": True}


@pytest.fixture(autouse=True)
def no_personal_provider_settings(monkeypatch):
    """The recording was made without any. A developer's OPENAI_API_BASE would send every request elsewhere."""
    import config  # noqa: F401  Reads .env on its first import, which must not come after this fixture.

    for name in list(os.environ):
        if name.startswith(("OPENAI_", "GOOGLE_", "GEMINI_")):
            monkeypatch.delenv(name)


def meaning(body):
    """Leave out arguments that only repeat the provider's default."""
    body = json.loads(json.dumps(body))
    if body.get("stream") is False:
        del body["stream"]
    if body.get("safetySettings") == []:
        del body["safetySettings"]
    if body.get("generationConfig", {}).get("candidateCount") == 1:
        del body["generationConfig"]["candidateCount"]
    for item in body.get("input", []) if isinstance(body.get("input"), list) else []:
        if item.get("type") == "message":
            del item["type"]
    return body


def reading(result):
    # Text used to arrive as a list from some providers, which crashed callers that strip it.
    return {key: value for key, value in result.items() if key != "is_text"}


@pytest.mark.parametrize("name", wire.CALLS)
def test_each_request_and_reply_matches_the_recording(name):
    got, was = wire.call(CLIENTS, name), RECORDED["answers"][name]
    (sent,), (expected,) = got["sent"], was["sent"]
    body = meaning(expected["body"])
    if name in KEPT_TEMPERATURE:
        body["temperature"] = KEPT_TEMPERATURE[name]
    if name in NO_TEMPERATURE:
        del body["temperature"]
    if name == "report_gemini_function_calling":
        # The old conversion turned a field called "title" into a broken description.
        (declared,) = sent["body"]["tools"][0]["functionDeclarations"]
        # Google's SDK sends this field in snake case. The API reads both spellings.
        assert declared["parameters_json_schema"] == {k: v for k, v in wire.SCHEMA.items() if k not in ("title", "description")}
        assert sent["body"]["toolConfig"] == body["toolConfig"]
        assert sent["body"]["generationConfig"] == body["generationConfig"]
    else:
        assert meaning(sent["body"]) == body
    assert (sent["url"], sent["headers"]) == (expected["url"], expected["headers"])
    assert sent["timeout"] == KEPT_DEADLINE.get(name, expected["timeout"])
    assert reading(got["result"]) == reading(was["result"]) and got["result"]["is_text"]


@pytest.mark.parametrize("case", RECORDED["replies"])
def test_unusual_replies_read_the_same(case):
    name, variant = case.split("/")
    result = wire.call(CLIENTS, name, variant)["result"]
    expected = reading(RECORDED["replies"][case])
    if variant == "cut_off" and "parsed" in expected:
        expected |= CUT_OFF
    assert reading(result) == expected and result["is_text"]


@pytest.mark.parametrize("case", RECORDED["failures"])
def test_failures_are_sent_once_and_classified(case):
    name, label = case.split("/")
    got = wire.call(CLIENTS, name, wire.FAILURES[label])
    # Every Gemini error used to look ambiguous. It now follows the same rule as the others.
    assert got["result"]["failure"] == RECORDED["failures"][f"openai/{label}"]["failure"]
    assert len(got["sent"]) == RECORDED["failures"][case]["requests"] == 1


@pytest.mark.parametrize("case", RECORDED["schemas"])
def test_the_real_report_schemas_are_sent_unchanged(case):
    from core import llm

    name, schema = case.split("/")
    before = json.dumps(getattr(llm, schema))
    (sent,) = wire.call(CLIENTS, name, schema=getattr(llm, schema))["sent"]
    assert meaning(sent["body"]) == meaning(RECORDED["schemas"][case])
    assert json.dumps(getattr(llm, schema)) == before


@pytest.mark.parametrize("text, parsed", [
    ('```json\n{"title": "A"}\n```', {"title": "A"}),
    ('Here it is:\n```json\n{"title": "A"}\n```', {"title": "A"}),
    ('{"title": "A\nB"}', {"title": "A\nB"}),
    ('{"title": "use ``` here"}', {"title": "use ``` here"}),
])
def test_json_that_is_wrapped_or_loose_is_still_read(text, parsed):
    client = wire.build(OpenAIChat, wire.RESPONSES).with_structured_output(wire.SCHEMA, method="json_schema")
    with provider({"text": text}):
        assert client.invoke(wire.MESSAGES)["parsed"] == parsed


@pytest.mark.parametrize("arguments", [wire.RESPONSES, wire.COMPATIBLE], ids=["responses", "chat"])
@pytest.mark.parametrize("text", [
    '{"title": "A", "note": "cut of', '{"title": "A", "count": 1, "no', '{"title": "A", "count": 1', '```json\n{"title": "A"',
])
def test_json_that_was_cut_off_is_an_error_and_not_a_shorter_reply(text, arguments):
    client = wire.build(OpenAIChat, arguments).with_structured_output(wire.SCHEMA, method="json_schema")
    with provider({"text": text}):
        result = client.invoke(wire.MESSAGES)
    assert result["parsed"] is None and isinstance(result["parsing_error"], ValueError)


@pytest.mark.parametrize("method", ["json_schema", "function_calling"])
@pytest.mark.parametrize("ended, reason", [
    ({"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}}, "max_output_tokens"),
    ({"status": "incomplete", "incomplete_details": None}, "incomplete"),
    ({"finish_reason": "length"}, "length"),
    ({"finish_reason": "content_filter"}, "content_filter"),
    ({"finish_reason": "MAX_TOKENS"}, "MAX_TOKENS"),
    ({"finish_reason": "SAFETY"}, "SAFETY"),
    ({"finish_reason": "RECITATION"}, "RECITATION"),
])
def test_a_reply_the_provider_ended_early_is_refused_even_when_it_looks_whole(ended, reason, method):
    """Gemini hands over function arguments already parsed, so only the ending can show that they are part of a reply."""
    whole = {"title": "A", "count": 1, "note": None}

    class Ended(_Client):
        def _send(self, _messages, _output, **_options):
            return Reply(json.dumps(whole), None, ended, whole)

    result = Ended().with_structured_output(wire.SCHEMA, method=method).invoke([])
    assert result["parsed"] is None and result["raw"].cut_off == reason
    assert isinstance(result["parsing_error"], provider_clients.IncompleteReply) and reason in str(result["parsing_error"])


@pytest.mark.parametrize("ended", [
    {}, {"finish_reason": None}, {"finish_reason": "stop"}, {"finish_reason": "STOP"}, {"finish_reason": "tool_calls"},
    {"status": "completed", "incomplete_details": None},
])
def test_a_reply_that_ended_normally_is_not_cut_off(ended):
    assert Reply("text", None, ended).cut_off is None


def test_function_arguments_may_hold_a_raw_line_break():
    client = wire.build(OpenAIChat, wire.COMPATIBLE).with_structured_output(wire.SCHEMA, method="function_calling")
    with provider({"text": '{"title": "A\nB"}'}):
        assert client.invoke(wire.MESSAGES)["parsed"] == {"title": "A\nB"}


def test_a_report_that_ran_out_of_tokens_before_any_output_says_so():
    from core import llm

    with provider("nothing_written"):
        reply = wire.build(OpenAIChat, wire.RESPONSES).invoke(wire.MESSAGES)
    assert reply.content == "" and llm._response_diagnostics(reply)[0] == "incomplete:max_output_tokens"


@pytest.mark.parametrize("model, path", [("gpt-5.5-pro", "/v1/responses"), ("gpt-5-codex", "/v1/responses"), ("gpt-5.5", "/v1/chat/completions")])
def test_models_without_chat_completions_use_the_responses_api(model, path):
    with provider() as sent:
        assert wire.build(OpenAIChat, {**wire.OPENAI, "model": model}).invoke(wire.MESSAGES).content == wire.TEXT
    assert sent[0]["url"] == "https://api.openai.com" + path


def test_openai_api_base_still_redirects_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_BASE", "https://proxy.invalid/v1")
    with provider() as sent:
        OpenAIChat(**wire.OPENAI).invoke(wire.MESSAGES)
        embedding_client(monkeypatch, 100).embed_query("question")
    assert [item["url"] for item in sent] == ["https://proxy.invalid/v1/chat/completions", "https://proxy.invalid/v1/embeddings"]


def test_a_blocked_prompt_is_an_empty_reply_with_its_reason():
    client = GeminiChat(**wire.GEMINI_CHAT)
    with provider("blocked"):
        reply = client.invoke(wire.MESSAGES, **wire.GEMINI_CALL)
    assert reply.content == "" and reply.response_metadata["finish_reason"] == "SAFETY"


@pytest.mark.parametrize("name", ["openai", "report_openai"])
def test_an_error_inside_a_successful_response_is_a_failure(name):
    assert wire.call(CLIENTS, name, "error_body")["result"] == {"failure": "ambiguous"}


def embedding_client(monkeypatch, batch_size):
    from knowledge import vector_embeddings

    monkeypatch.setenv("VECTOR_KNOWLEDGE_EMBEDDING_MODEL", "text-embedding-3-small")
    monkeypatch.setenv("VECTOR_KNOWLEDGE_EMBEDDING_DIMENSION", "3")
    monkeypatch.setenv("VECTOR_KNOWLEDGE_EMBEDDING_BATCH_SIZE", str(batch_size))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    return vector_embeddings.OpenAIEmbeddingProvider()


@pytest.mark.parametrize("case", RECORDED["embeddings"])
def test_texts_over_the_embedding_limits_are_split_and_averaged(case, monkeypatch):
    # Chunks of the Georgian laws in docs_to_ingest reach 68,000 tokens. The provider takes 8,191.
    got, was = wire.embed(embedding_client(monkeypatch, 100).embed_documents, wire.LONG_TEXTS[case]), RECORDED["embeddings"][case]
    assert got["requests"] == was["requests"]
    assert len(got["vectors"]) == len(was["vectors"])
    for vector, expected in zip(got["vectors"], was["vectors"]):
        assert vector == pytest.approx(expected)


def test_a_missing_embedding_is_an_error_not_a_shifted_list(monkeypatch):
    client = embedding_client(monkeypatch, 100)
    with provider("one_missing"), pytest.raises(RuntimeError) as error:
        client.embed_documents(["one", "two", "three"])
    assert "2 embeddings for 3 texts" in str(error.value.__cause__)


def test_the_openai_embedding_request(monkeypatch):
    client = embedding_client(monkeypatch, 2)
    with provider() as sent:
        vectors = client.embed_documents(["one", "two", "three"])
        query = client.embed_query("question")
        assert client.embed_documents([]) == []
    assert vectors == [[0.0, 0.5, 0.25], [1.0, 0.5, 0.25], [0.0, 0.5, 0.25]] and query == [0.0, 0.5, 0.25]
    assert [item["body"]["input"] for item in sent] == [["one", "two"], ["three"], ["question"]]
    assert all(item["body"]["model"] == "text-embedding-3-small" and item["body"]["dimensions"] == 3 for item in sent)
    assert all(item["url"] == "https://api.openai.com/v1/embeddings" and 0 < item["timeout"] <= 120 for item in sent)


def test_langchain_and_orjson_are_out_of_the_product():
    lock = (ROOT / "requirements-lock.txt").read_text(encoding="utf8")
    packages = set(re.findall(r"^([\w.-]+?)(?:\[[^\]]*\])?==", lock, re.M))
    assert {"openai", "google-genai"} <= packages
    assert not {p for p in packages if p.startswith(("langchain", "langsmith", "orjson", "meteorjson"))}
    skipped = {"tests", "docs", "node_modules", ".git", "__pycache__"}
    imports = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py") if not skipped.intersection(p.relative_to(ROOT).parts)
               and re.search(r"^\s*(?:from|import) (?:langchain|langsmith|orjson)", p.read_text(encoding="utf8"), re.M)]
    assert imports == []
