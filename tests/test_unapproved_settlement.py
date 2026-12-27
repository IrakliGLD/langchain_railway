"""Contract payments stay off in a release until a specialist approves the calculation (audit F26)."""

from __future__ import annotations

import os

os.environ.setdefault("SUPABASE_DB_URL", "postgresql://user:pass@localhost/db")
os.environ.setdefault("ENAI_GATEWAY_SECRET", "test-gateway-key")
os.environ.setdefault("ENAI_SESSION_SIGNING_SECRET", "test-session-key")
os.environ.setdefault("ENAI_EVALUATE_SECRET", "test-evaluate-key")
os.environ.setdefault("MODEL_TYPE", "openai")
os.environ.setdefault("OPENAI_API_KEY", "test-openai-key")

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

import config
from agent import pipeline, scenario_contract
from agent.scenario_contract import extract_scenario_requests, ground_scenario_request
from contracts.question_analysis import QuestionAnalysis
from tests.test_evidence_reanalysis import _ctx, _qa_payload, _wire_reanalysis_mocks

ROOT = Path(__file__).resolve().parents[1]
CFD = "Two-way CfD payoff to generator against balancing price at 60 USD/MWh for "
PLAIN = CFD + "120 MWh monthly in 2024"
RELEASE = {"ENAI_RELEASE_SHA": "a" * 40}
PAYOFF = {"metric_name": "scenario_payoff", "metric": "p_bal_usd", "scenario_factor": 60.0}


@pytest.fixture
def unapproved(monkeypatch):
    monkeypatch.setattr(config, "APPROVED_CALCULATIONS", frozenset())


def ask(monkeypatch, query, canonical=None, kind="scenario", **options):
    """Answer through the live path: analysis, grounding, calculation, fixed renderer. Every month costs 50 USD."""

    def analyze(ctx):
        payload = _qa_payload(kind, "2024-01-01", "2024-12-31")
        payload |= {"raw_query": ctx.query, "canonical_query_en": canonical or ctx.query, "render_style": "deterministic"}
        payload["analysis_requirements"]["derived_metrics"] = [PAYOFF]
        ctx.question_analysis, ctx.question_analysis_source = QuestionAnalysis(**payload), "llm_active"
        return ctx

    def prices(_invocation, *_args, **_kwargs):
        df = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=12, freq="MS"), "p_bal_usd": 50.0})
        return df, list(df.columns), [tuple(row) for row in df.itertuples(index=False, name=None)]

    monkeypatch.setattr(pipeline, "ENABLE_QUESTION_ANALYZER_HINTS", True)
    monkeypatch.setattr(pipeline, "ENABLE_TYPED_TOOLS", True)
    monkeypatch.setattr(pipeline.planner, "analyze_question_active", analyze)
    monkeypatch.setattr(pipeline, "_run_vector_knowledge_stage", lambda *_args: None)
    monkeypatch.setattr(pipeline, "execute_tool", prices)
    return pipeline.process_query(query, **options)


@pytest.mark.parametrize("raw,release,approved", [
    (None, False, {"settlement", "forecast"}), (None, True, set()), ("", True, set()), ("", False, set()),
    (" Settlement , forecast ", True, {"settlement", "forecast"}),
])
def test_a_release_starts_with_no_approved_calculation(raw, release, approved):
    assert config.read_approved_calculations(raw, release) == approved


@pytest.mark.parametrize("raw", ["all", "true", "settlements", "settlement;forecast"])
def test_an_unknown_calculation_name_stops_startup(raw):
    with pytest.raises(RuntimeError, match="ENAI_APPROVED_CALCULATIONS"):
        config.read_approved_calculations(raw, True)


@pytest.mark.parametrize("settings,approved", [
    (RELEASE | {"ENAI_DEPLOYMENT_ENV": "production"}, "[]"), (RELEASE | {"ENAI_DEPLOYMENT_ENV": "staging"}, "[]"),
    ({"ENAI_DEPLOYMENT_ENV": "development", "RAILWAY_ENVIRONMENT_ID": "synthetic"}, "[]"),
    (RELEASE | {"ENAI_DEPLOYMENT_ENV": "production", "ENAI_APPROVED_CALCULATIONS": "settlement"}, "['settlement']"),
    ({"ENAI_DEPLOYMENT_ENV": "test"}, "['forecast', 'settlement']"),
])
def test_a_hosted_service_starts_with_the_switch_off(settings, approved):
    env = {k: v for k, v in os.environ.items() if k not in {"ENAI_APPROVED_CALCULATIONS", "RAILWAY_ENVIRONMENT_ID"}}
    done = subprocess.run([sys.executable, "-c", "import config; print(sorted(config.APPROVED_CALCULATIONS))"],
                          cwd=ROOT, env=env | settings, capture_output=True, text=True, timeout=60)
    assert done.stdout.strip().splitlines()[-1:] == [approved], done.stderr[-500:]


@pytest.mark.parametrize("terms", ["120 MWh monthly in 2024", "120 MWh total in 2024", "1,000 MWh monthly in 2024"])
def test_an_unapproved_settlement_gives_a_reason_and_no_amount(terms, monkeypatch, unapproved):
    ctx = ask(monkeypatch, CFD + terms)
    assert ctx.terminal_outcome == "evidence_unavailable" and "approved" in ctx.summary
    assert not re.search(r"\d", ctx.summary) and not ctx.rows and not ctx.charts


def test_an_approved_settlement_is_still_calculated(monkeypatch):
    monkeypatch.setattr(config, "APPROVED_CALCULATIONS", frozenset({"settlement"}))
    ctx = ask(monkeypatch, PLAIN)
    assert ctx.terminal_outcome == "data_answer" and "14,400" in ctx.summary


def test_the_calculation_itself_is_off_whatever_the_wording(unapproved):
    assert ground_scenario_request(PLAIN, PAYOFF) is None and extract_scenario_requests(PLAIN) == []


def test_other_scenarios_need_no_approval(unapproved):
    request = extract_scenario_requests("What if the balancing price rises by 10%?")
    assert [r["metric_name"] for r in request] == ["scenario_scale"]


@pytest.mark.parametrize("lang,query,word", [
    ("ka", "გამოთვალე CfD ანაზღაურება 60 USD/MWh ფასით 2024 წელს", "სპეციალისტი"),
    ("ru", "Рассчитайте выплату по CfD при цене 60 USD/MWh за 2024 год", "специалист"),
])
def test_the_reason_is_in_the_language_of_the_question(lang, query, word, monkeypatch, unapproved):
    ctx = ask(monkeypatch, query, canonical=PLAIN)
    assert ctx.lang_code == lang and word in ctx.summary and not re.search(r"\d", ctx.summary)


def test_a_follow_up_is_recognised_by_the_question_it_continues(monkeypatch, unapproved):
    assert ask(monkeypatch, "And for 2023?", canonical=CFD + "120 MWh monthly in 2023").terminal_outcome == "evidence_unavailable"


def test_a_second_analysis_meets_the_same_switch(monkeypatch, unapproved):
    _wire_reanalysis_mocks(monkeypatch, {})
    monkeypatch.setattr(pipeline, "_derive_resolved_query", lambda ctx: (PLAIN, "llm_active_canonical"))
    result = pipeline._attempt_evidence_reanalysis(_ctx(used_tool=True, rows=[]), "primary_empty")
    assert result.terminal and result.ctx.terminal_outcome == "evidence_unavailable"


def test_a_short_answer_is_refused_before_a_model_writes_it(monkeypatch, unapproved):
    monkeypatch.setattr(pipeline.summarizer, "llm_answer_brief_knowledge", lambda *_a, **_k: "The generator gets 14,400 USD.")
    assert "14,400" not in ask(monkeypatch, PLAIN, answer_mode="brief").summary


@pytest.mark.parametrize("version", ["chat-gateway-v1", "chat-gateway-v2"])
def test_the_public_route_returns_the_reason_and_no_figures(version, unapproved):
    from fastapi.testclient import TestClient

    import main

    response = TestClient(main.app).post("/ask", json={"query": PLAIN}, headers={
        "X-App-Key": "test-gateway-key", "X-Request-Id": "req-unapproved-" + version, "X-Enai-Contract-Version": version})
    body = response.json()
    assert response.status_code == 200 and "approved" in body["answer"] and not re.search(r"\d", body["answer"])
    assert not body["charts"] and body.get("terminal_outcome", "evidence_unavailable") == "evidence_unavailable"


def test_a_report_track_is_judged_by_its_own_question(monkeypatch, unapproved):
    context = "\nResearch track: Prices\nReport context: " + PLAIN
    assert ask(monkeypatch, PLAIN + "\nResearch track: Payments", answer_mode="report").terminal_outcome == "evidence_unavailable"
    ctx = ask(monkeypatch, "What was the balancing price in USD/MWh in 2024?" + context, kind="timeseries", answer_mode="report")
    assert ctx.rows and "scenario_payoff" not in str(ctx.analysis_evidence)


@pytest.mark.parametrize("query", [
    PLAIN,
    "Calculate CfD income with strike price of 60 USD/MWh against the balancing price in 2024",
    "CfD strike $60/MWh, 120 MWh per month in 2024, balancing market. How much is paid?",
    "CfD strike 60 dollars per MWh against the balancing price in 2024. How much is paid?",
    "How much would a generator receive under a CfD at 60 USD/MWh in 2024 for 120 MWh a month?",
    "have a cfd contract of 1 mw/month for 60 usd/mwh, what would be my income from May to June 2024",
    "contracts for difference settlement 60 USD/MWh balancing 2024",
    "Settlement of a two-way contract at 60 USD/MWh against the balancing price, 120 MWh in May 2024",
    "PPA at $55/MWh, what compensation would I get in 2024 against the balancing price?",
    "CfD at 15 tetri/kWh for 2 GWh in May 2024",
    "What is the CfD payoff at a strike of 60 USD/MWh?",
    "contract-for-difference payment at USD 60 per MWh in 2024",
    "Calculate the CfD difference amount at 60 USD per MWh against the balancing price in 2024",
    "Two-way CfD. Strike 60. Balancing price in May 2024. 120 MWh. How much?",
    "CfD-ით რამდენს მივიღებ, თუ ფასი 60 აშშ დოლარია?",
    "сколько получит генератор по CfD 60 долл/МВтч в 2024",
    "გამოთვალე CfD ანაზღაურება 60 USD/MWh ფასით 2024 წელს",
    "ფასთა შორის სხვაობის ხელშეკრულება 60 დოლარი, რა შემოსავალი მექნება 2024 წელს?",
    "Рассчитайте выплату по CfD при цене 60 USD/MWh за 2024 год",
    "Контракт на разницу по 60 долларов, какой будет доход в 2024 году?",
])
def test_a_request_for_a_contract_payment_is_recognised(query):
    assert scenario_contract.asks_for_settlement(query)


@pytest.mark.parametrize("query", [
    "What is a CfD?", "How does CfD settlement work?", "Who pays under a contract for difference?",
    "Show CfD share in balancing electricity in 2024", "What compensation did CfD plants receive in 2024 USD?",
    "Balancing price in USD/MWh in May 2024", "What if the balancing price rises by 10%?",
    "The balancing price was 60 USD/MWh in a 2024 CfD report.",
    "Why did the balancing price reach 60 USD/MWh in May 2024 when CfD plants were paid more?",
    "Did PPA prices around 55 USD/MWh push up the balancing price?",
    "What would the balancing price be if the CfD price was 60 USD/MWh?",
    "Is a PPA at 60 USD/MWh for 500 MWh a month cheaper than the retail price?",
    "Calculate the weighted average PPA/CfD price in months when the import share is below 0.2%",
    "What strike prices were awarded in CfD auctions, was 60 USD/MWh the cap?",
    "How is CfD compensation calculated under the rules?",
    "CfD generation was 120 GWh in 2024, what was its share?",
    "Which customers pay 0.25 GEL/kWh?", "რა არის CfD სქემა?", "Что такое контракт на разницу?",
])
def test_other_questions_do_not_meet_the_switch(query):
    assert not scenario_contract.asks_for_settlement(query)


# The third audit (F42, 2026-12-27) got an amount for a PPA: only a CfD was recognised by the words for money received.
CONTRACT_PAYMENTS = [
    "Under my PPA at 60 USD/MWh for 120 MWh, how much do I receive?",
    "What is my PPA payment for 150 MWh sold at 50 USD/MWh?",
    "I have a PPA at 55 USD/MWh and deliver 200 MWh a month. What is my income?",
    "I sell 120 MWh under a contract at 60 USD/MWh. How much will I be paid?",
    "Our power purchase agreement is 55 USD/MWh for a 10 MW plant. What revenue do we earn in 2024?",
    "ჩემი PPA ფასია 60 USD/MWh, მივაწოდე 120 MWh. რამდენს მივიღებ?",
    "ხელშეკრულებით ვყიდი 120 მგვტსთ-ს 60 დოლარად. რა შემოსავალი მექნება?",
    "По моему PPA цена 60 USD/MWh, поставка 120 MWh. Сколько я получу?",
    "По договору продаю 120 МВт·ч по 60 долларов. Какой будет доход?",
    # The word "supplier", "retail" or "tariff" does not make it a comparison with a retail price.
    "How much will the supplier be paid under the contract for 500 MWh at $60?",
    "Our contract tariff is 60 USD/MWh for more than 500 MWh. How much money do we earn?",
    "What does a retail supplier earn under a contract at 60 USD/MWh for 500 MWh?",
    "How much do I get paid under my PPA at 60 USD/MWh for 500 MWh compared with the balancing price?",
    "რამდენს მიიღებს მიმწოდებელი ხელშეკრულებით, თუ მიაწვდის 500 მგვტსთ-ს 60 აშშ დოლარად?",
    "ხელშეკრულების ტარიფია 60 დოლარი, მივაწოდე 500 მგვტსთ. რა შემოსავალი მექნება?",
    "Сколько получит поставщик по договору за 500 МВтч по цене 60 долларов?",
]


@pytest.mark.parametrize("query", CONTRACT_PAYMENTS)
def test_a_payment_under_any_contract_is_recognised(query):
    assert scenario_contract.asks_for_settlement(query)


@pytest.mark.parametrize("mode", ["standard", "brief"])
def test_a_payment_under_a_ppa_reaches_no_model(mode, monkeypatch, unapproved):
    monkeypatch.setattr(pipeline.summarizer, "llm_answer_brief_knowledge", lambda *_a, **_k: "You receive USD 7,200 for the delivery.")
    ctx = ask(monkeypatch, CONTRACT_PAYMENTS[0], kind="timeseries", answer_mode=mode)
    assert ctx.terminal_outcome == "evidence_unavailable" and "approved" in ctx.summary and not re.search(r"\d", ctx.summary)


@pytest.mark.parametrize("query", [
    "Which documents must I file for a CfD at 60 USD/MWh and 120 MWh?",
    "How do I register a CfD with a strike of 60 USD/MWh for 120 MWh?",
    "What conditions apply to a PPA at 60 USD/MWh for 120 MWh a month?",
    "რა დოკუმენტებია საჭირო CfD-ის რეგისტრაციისთვის, 60 USD/MWh და 120 MWh?",
    "Какие документы нужны для CfD по 60 USD/MWh на 120 MWh?",
    # Buying under a contract or at the regulated tariff is a comparison of prices.
    "Is it cheaper to buy 500 MWh a month under a contract at 60 USD/MWh than at the regulated tariff, and what would I pay?",
    "How much does a household pay for 300 kWh at 0.25 GEL/kWh?",
    "Compare what I pay for 500 MWh under a contract at 60 USD/MWh and at the regulated tariff.",
    "What do I pay for 500 MWh under a contract at 60 USD/MWh instead of buying from the supplier?",
    "Would I pay more for 500 MWh under a contract at 60 USD/MWh than to a universal supplier?",
    "რამდენს გადავიხდი 500 მგვტსთ-ში ხელშეკრულებით 60 დოლარად საცალო ტარიფთან შედარებით?",
    "ხელშეკრულებით 500 მგვტსთ-ს 60 დოლარად ვიყიდი. მეტს გადავიხდი, ვიდრე მიმწოდებელთან?",
    "Сколько я заплачу за 500 МВтч по договору по 60 долларов по сравнению с тарифом?",
])
def test_a_question_about_rules_or_retail_prices_does_not_meet_the_switch(query):
    assert not scenario_contract.asks_for_settlement(query)


@pytest.mark.parametrize("query", [
    "According to the rules, how much is a CfD at 60 USD/MWh for 120 MWh?",
    "After registration, what will I be paid under a CfD at 60 USD/MWh for 120 MWh?",
    "დოკუმენტების მიხედვით CfD 60 USD/MWh, 120 MWh. რამდენია?",
])
def test_a_word_about_rules_does_not_open_the_switch(query):
    assert scenario_contract.asks_for_settlement(query)
