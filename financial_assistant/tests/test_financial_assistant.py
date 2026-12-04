"""Unit tests for the financial assistant: no language model, no SEC and no internet.
Run from financial_assistant/:  pytest tests/"""
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
import calculator
import charts
import errors
import resolver
from agent import read_reply
from extractor import Extraction, missing_info
from judge import judge
from values import add_up


@pytest.fixture(autouse=True)
def quiet_log(monkeypatch):
    """Before each test: no writing to the real error log, and no waiting between retries."""
    quiet = logging.getLogger("financial_assistant.tests")
    quiet.addHandler(logging.NullHandler())
    quiet.propagate = False
    monkeypatch.setattr(errors, "log", quiet)
    monkeypatch.setattr(errors, "WAITS", (0, 0))


class FakeModel:
    """A pretend model for tests 2 and 3: it fails with the given errors, one per call,
    then answers "ok", and counts its calls."""

    def __init__(self, failures=()):
        self.failures, self.calls = list(failures), 0

    def invoke(self, prompt):
        self.calls += 1
        if self.failures:
            raise self.failures.pop(0)
        return "ok"


class ApiError(Exception):
    """A pretend error from any model provider: a message and an HTTP status code,
    the two things errors.error_kind looks at."""

    def __init__(self, message, status_code):
        super().__init__(message)
        self.status_code = status_code


RATE_LIMIT = ApiError("too many requests, please slow down", 429)
USAGE_LIMIT = ApiError("Add usage credits or subscribe", 402)


@pytest.mark.parametrize("error, kind", [
    (RATE_LIMIT, "rate limit"),
    (USAGE_LIMIT, "usage limit"),
    (ApiError("daily usage limit exceeded", 429), "usage limit"),
    (Exception("[529] Service temporarily overloaded"), "unavailable"),
    (ApiError("service unavailable", 503), "unavailable"),
    (TimeoutError("timed out"), "unavailable"),
    (ConnectionError("Failed to connect to the model"), "unavailable"),
    (ApiError("unauthorized", 401), "other"),
])
def test_error_kind(error, kind):
    """1. Each error gets the right kind (it decides the retry and the user's message)."""
    assert errors.error_kind(error) == kind


def test_retrying_model():
    """2. A rate limit is retried; it gives up after 3 tries; a usage limit isn't retried."""
    model = FakeModel([RATE_LIMIT, RATE_LIMIT])
    assert errors.RetryingModel(model).invoke("x") == "ok"
    assert model.calls == 3

    model = FakeModel([RATE_LIMIT] * 5)
    with pytest.raises(ApiError):
        errors.RetryingModel(model).invoke("x")
    assert model.calls == 3

    model = FakeModel([USAGE_LIMIT])
    with pytest.raises(ApiError):
        errors.RetryingModel(model).invoke("x")
    assert model.calls == 1


def test_fallback_model():
    """3. When the first model fails, the second one answers."""
    first, second = FakeModel([USAGE_LIMIT]), FakeModel()
    assert errors.FallbackModel(first, second).invoke("x") == "ok"
    assert (first.calls, second.calls) == (1, 1)


def test_accounts_model():
    """3b. When one account's daily limit is used up (429), the next account answers at once, and the
    used-up account is skipped on the next call. When every account is used up, the error is a usage
    limit, so it isn't retried and the backup model answers."""
    first, second = FakeModel([RATE_LIMIT]), FakeModel()
    model = errors.AccountsModel([first, second])
    assert model.invoke("x") == "ok"
    assert model.invoke("x") == "ok"
    assert (first.calls, second.calls) == (1, 2)

    model = errors.AccountsModel([FakeModel([RATE_LIMIT]), FakeModel([RATE_LIMIT])])
    with pytest.raises(errors.AllAccountsUsedUp) as used_up:
        model.invoke("x")
    assert errors.error_kind(used_up.value) == "usage limit"


def test_check_formula():
    """4. Before a formula written by the model is calculated, it is checked: it may only use
    values that were found, numbers and + - * / ( ). One safe formula must be accepted,
    three unsafe ones must be refused."""
    found = ["Apple Inc., revenue, 2024", "Apple Inc., net income, 2024"]   # the values step 3 found
    # assert ... is True: the formula must be accepted; assert ... is False: it must be refused
    # net margin, from found values: accepted
    assert calculator.check_formula("[Apple Inc., net income, 2024] / [Apple Inc., revenue, 2024]", found) is True
    # hidden code inside the formula: refused
    assert calculator.check_formula("[Apple Inc., revenue, 2024] * 2 + __import__('os')", found) is False
    # a value that wasn't found (cash): refused
    assert calculator.check_formula("[Apple Inc., cash, 2024] / [Apple Inc., revenue, 2024]", found) is False
    # no values at all, just numbers: refused
    assert calculator.check_formula("1 + 2", found) is False


def test_calculate():
    """5. The right result, or a clear status when a value is missing or it divides by zero."""
    formula = "[A, net income, 2024] / [A, revenue, 2024]"
    assert calculator.calculate(formula, {"A, net income, 2024": 24, "A, revenue, 2024": 100}) == \
        {"value": 0.24, "status": "found"}
    assert calculator.calculate(formula, {"A, net income, 2024": 24, "A, revenue, 2024": None})["status"] == "missing"
    assert calculator.calculate(formula, {"A, net income, 2024": 24, "A, revenue, 2024": 0})["status"] == \
        "division_by_zero"


def test_add_up():
    """6. Tags marked "-" are subtracted; an unknown tag gives no value."""
    candidates = {"Revenues": 100.0, "CostOfRevenue": 60.0}
    assert add_up(["+ Revenues", "- CostOfRevenue"], candidates) == 40.0
    assert add_up(["Revenues"], candidates) == 100.0
    assert add_up(["Revenues", "NotInTheFiling"], candidates) is None
    assert add_up([], candidates) is None


def revenue_state(points_by_company):
    """A made-up finished question for tests 7 and 8: the revenue asked for, {company: [period, ...]}."""
    values = [{"company": company, "variable": "Revenue", "period": f"FY {period}", "value": 100.0 + i, "status": "found"}
              for company, periods in points_by_company.items() for i, period in enumerate(periods)]
    return {"extraction": {"variables": ["Revenue"], "metrics": []}, "values": values, "calculations": []}


def test_chart_periods():
    """7. Years are sorted earliest first, and a gap (2021, 2024) gives no chart."""
    assert charts.in_a_row(["2022", "2023", "2024"])
    assert not charts.in_a_row(["2021", "2024"])
    assert charts.in_a_row(["Q1 2025", "Q2 2025", "Q3 2025"])

    figure = charts.figures(revenue_state({"Apple": ["2024", "2022", "2023"]}))[0]
    assert list(figure.data[0].x) == ["2022", "2023", "2024"]

    assert charts.figures(revenue_state({"Apple": ["2021", "2024"]})) == []


def test_chart_rules():
    """8. The chart rules: a company with one year is left out of a line; 2 years in a row are a line;
    one year of several companies is bars; one company in one year gets no chart."""
    figure = charts.figures(revenue_state({"Apple": ["2022", "2023", "2024"], "Neolara": ["2024"]}))[0]
    assert [trace.name for trace in figure.data] == ["Apple"]

    figure = charts.figures(revenue_state({"Apple": ["2023", "2024"], "Nike": ["2023", "2024"]}))[0]
    assert {trace.type for trace in figure.data} == {"scatter"}

    figure = charts.figures(revenue_state({"Apple": ["2024"], "Nike": ["2024"]}))[0]
    assert {trace.type for trace in figure.data} == {"bar"}

    assert charts.figures(revenue_state({"Apple": ["2024"]})) == []


def test_chart_labels():
    """9. The chart number formats: $B, $M, $K, %, and points for a margin's change."""
    assert charts.value_text(391_035_000_000, "money") == "$391.0B"
    assert charts.value_text(720_692_000, "money") == "$720.7M"
    assert charts.value_text(-25_468, "money") == "-$25.5K"
    assert charts.value_text(0.3646, "percent") == "36.5%"
    assert charts.change_text(274.5, 365.8, "money") == "+33.3%"
    assert charts.change_text(0.3645, 0.3668, "percent") == "+0.2 pts"
    assert charts.change_text(-10, 5, "money") is None   # no % change from a loss to a profit


def test_find_company(monkeypatch):
    """10. A ticker or name finds the company; a non-10-K filer gets "not supported".
    Uses a small made-up company list and filing check, not SEC."""
    companies = {"AAPL": {"cik": "0000320193", "name": "Apple Inc.", "display_name": "Apple Inc."},
                 "VVV": {"cik": "0001674910", "name": "Valvoline Inc.", "display_name": "Valvoline Inc."},
                 "TSM": {"cik": "0001046179", "name": "TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD",
                         "display_name": "Taiwan Semiconductor Manufacturing Co Ltd"}}
    monkeypatch.setattr(resolver, "load_companies", lambda: companies)
    monkeypatch.setattr(resolver, "files_us_reports", lambda cik: cik != "0001046179")   # TSM files 20-F

    assert resolver.find_company("AAPL")["name"] == "Apple Inc."
    assert resolver.find_company("Valvoline")["ticker"] == "VVV"
    assert resolver.find_company("TSM")["status"] == "not_supported"


class FakeJudgeModel:
    """Stands in for Gemma: always replies with the same text, no model call."""
    def __init__(self, reply):
        self.reply = reply

    def invoke(self, prompt):
        self.prompt = prompt
        return SimpleNamespace(content=self.reply)


def test_judge_reads_verdict():
    """11. The judge's reply "pass" gives pass; a reply that isn't JSON counts as fail."""
    model = FakeJudgeModel('```json\n{"verdict": "pass", "reason": "correct tag"}\n```')
    assert judge(model, "Apple revenue 2024?", [], [], "$391B", "2026-12-03")["verdict"] == "pass"
    model = FakeJudgeModel("I think it looks fine")
    assert judge(model, "Apple revenue 2024?", [], [], "$391B", "2026-12-03")["verdict"] == "fail"


def test_agent_reads_reply():
    """12. The agent's answer is found also when the model writes text before the JSON."""
    reply = read_reply('Here is the result: {"answer": "P/E is 37.5", "formula": "price / EPS"}')
    assert reply["answer"] == "P/E is 37.5"
    assert reply["formula"] == "price / EPS"
    assert read_reply("no JSON at all")["answer"] == "no JSON at all"


def test_judge_sees_missing_reason():
    """13. A value that wasn't found reaches the judge with its reason and FASB rule."""
    value = {"company": "JPM", "variable": "Gross Profit", "period": "FY2024", "status": "not_applicable",
             "message": "a bank doesn't report gross profit", "rule": "banks report net interest income"}
    model = FakeJudgeModel('{"verdict": "pass", "reason": "ok"}')
    judge(model, "JPM gross profit 2024?", [value], [], "Not reported", "2026-12-03")
    assert "a bank doesn't report gross profit" in model.prompt
    assert "FASB rule: banks report net interest income" in model.prompt


def test_huge_calculation_stops():
    """14. A huge power stops at once as "too large" instead of freezing the app; normal powers work."""
    assert round(calculator.evaluate("(1 + 0.05) ** 10"), 4) == 1.6289
    assert round(calculator.evaluate("(200 / 100) ** (1 / 5) - 1"), 4) == 0.1487   # CAGR over 5 years
    with pytest.raises(OverflowError):
        calculator.evaluate("9 ** 9 ** 9")
    result = calculator.calculate("[Revenue] * 9 ** 9 ** 9", {"Revenue": 100.0})
    assert result["status"] == "too_large"


def test_question_size_cap():
    """15. A question about more than MAX_PAIRS company x period pairs is asked to be smaller."""
    years = [{"year": year, "period": "FY"} for year in range(2015, 2025)]   # 10 years
    small = Extraction(companies=["Apple"], periods=years, variables=["Revenue"])
    big = Extraction(companies=["Apple", "Microsoft"], periods=years, variables=["Revenue"])
    assert missing_info(small) == ""
    assert "at most 10" in missing_info(big)
