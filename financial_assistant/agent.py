"""The fallback agent: answers questions the 7-step workflow isn't built for, such as valuation
(P/B, P/S, EV, EV/EBITDA, PEG, dividend yield), using the model's own finance knowledge.

The workflow has already found the company and its report (resolve step); the agent gets those
and a small set of tools, and works in a loop: the model asks for tools, gets the results, and
repeats until it can answer, for at most MAX_ROUNDS turns. Tools it asks for in the same turn run
at the same time. If it can't answer, it says so.

Tools (all read from the company's own reports or the stock price; nothing is decided in code):
- get_statement: every line of a statement (income statement, balance sheet, cash flow), for the
  report's year or another fiscal year (e.g. last year, for growth)
- get_shares: shares outstanding from the report's cover page
- get_price: the share price on the report date, on the report's share basis (stock splits)
- calculate: exact arithmetic, so the model doesn't calculate in its head
"""
import json
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

import resolver
import values
from calculator import evaluate
from structure import filing_structure

MAX_ROUNDS = 6   # model turns that may ask for tools; a turn can ask for several tools at once
WORKERS = 4      # tools run at the same time within one turn (as graph.WORKERS)
STATEMENTS = ("income_statement", "balance_sheet", "cash_flow")

PROMPT = """You are a financial analyst answering a question about US public companies, using their SEC
reports. Use your own knowledge of finance to decide which data and formula the question needs,
then get the data with the tools and do every calculation with the calculate tool.
If the question can't be answered with these tools, say so briefly.

Reports found for the question:
{reports}
Today's date: {today}

When you have the result, reply with JSON only:
{{"answer": "the result in 1 to 3 sentences",
 "formula": "the formula you used, in words",
 "values": [{{"company": "...", "name": "...", "period": "...", "value": ..., "source": "XBRL tag or tool"}}],
 "assumptions": "choices you made, for example year-end or average balances, or none"}}"""

# added to the question when the judge failed the agent's first answer
RETRY = """An earlier answer to this question was checked by a financial analyst and failed: {reason}
Answer again, taking this into account."""


def statement_lines(company, filing, statement):
    """Every line of one statement as {"tag", "name", "value"}: the XBRL tag, the company's own
    name for the line (from the report's label file) and the value for the report's period."""
    candidates = values.get_candidates(company, filing, statement)
    names = filing_structure(company["cik"], filing["filing_id"])[1]
    return [{"tag": tag, "name": names.get(tag.split(" (")[0], ""), "value": value}
            for tag, value in candidates.items()]


def reports_text(reports, problems=()):
    """The reports the workflow found, one line each, then what wasn't found, for the agent's prompt."""
    lines = [f"- {company['name']} (ticker {company['ticker']}): {'10-K' if filing['period'] == 'FY' else '10-Q'} "
             f"for {filing['period']} {filing['year']}, period end {filing['report_date']}" for company, filing in reports]
    lines += [f"- not found: {problem.get('company', problem.get('item', ''))} {problem.get('period', '')}: "
              f"{problem.get('message', '')}" for problem in problems]
    return "\n".join(lines)


def make_tools(reports):
    """The agent's tools, for the companies and reports the workflow found: [(company, filing)]."""

    def find(company_name, fiscal_year=None):
        """(company, report, error) for a company named by ticker or name; fiscal_year picks another
        fiscal year's report of the same kind (FY or quarter) than the one found."""
        key = str(company_name or "").strip().lower()
        mine = [(c, f) for c, f in reports if key in (c["ticker"].lower(), c["name"].lower())]
        if not mine:
            return None, None, f"company must be one of {sorted({c['ticker'] for c, _ in reports})}"
        company, filing = mine[-1]
        if fiscal_year is None:
            return company, filing, None
        for c, f in mine:
            if int(f["year"]) == int(fiscal_year):
                return c, f, None
        report = resolver.find_filing(company["cik"], int(fiscal_year), filing["period"])
        if report.get("status") != "found":
            return None, None, f"no report for {filing['period']} {fiscal_year}"
        return company, {**report, "year": int(fiscal_year), "period": filing["period"]}, None

    @tool
    def get_statement(company: str, statement: str, fiscal_year: int | None = None) -> list:
        """Every line of a statement of a company's report: income_statement, balance_sheet or cash_flow.
        company is its ticker. Each line has its XBRL tag, the company's own name for it and its value.
        fiscal_year reads the same statement from another fiscal year's report (e.g. last year, for growth)."""
        if statement not in STATEMENTS:
            return [{"error": f"statement must be one of {list(STATEMENTS)}"}]
        found, report, error = find(company, fiscal_year)
        return [{"error": error}] if error else statement_lines(found, report, statement)

    @tool
    def get_shares(company: str, fiscal_year: int | None = None) -> dict:
        """Shares outstanding from a company's report cover page (company is its ticker), as of a date
        shortly before the report was filed."""
        found, report, error = find(company, fiscal_year)
        if error:
            return {"error": error}
        result = values.get_shares(found, report)
        return {"shares": result.get("value"), "as_of": result.get("as_of"), "classes": result.get("classes")}

    @tool
    def get_price(company: str, fiscal_year: int | None = None) -> dict:
        """A company's share price (company is its ticker) on its report's period end (the last trading day
        on or before it), on the same share basis as the report's shares and per-share numbers."""
        found, report, error = find(company, fiscal_year)
        if error:
            return {"error": error}
        result = values.get_price(found, report)
        return {"price": result.get("value"), "date": result.get("date")}

    @tool
    def calculate(expression: str) -> dict:
        """Exact arithmetic on numbers with + - * / and parentheses, e.g. "239.71 * 2796106099 / 344758000000"."""
        if any(character not in "0123456789.+-*/() eE" for character in expression):
            return {"error": "only numbers, + - * / and parentheses are allowed"}
        try:
            return {"result": evaluate(expression)}
        except (SyntaxError, ZeroDivisionError) as error:
            return {"error": str(error)}
        except OverflowError:
            return {"error": "the result is too large to work out"}

    return [get_statement, get_shares, get_price, calculate]


def read_reply(text):
    """The agent's JSON reply as {"answer", "formula", "values", "assumptions"}; if it can't be read,
    the whole text is the answer."""
    text = text or ""
    cleaned = text[text.find("{"): text.rfind("}") + 1]   # the JSON, also when the model writes text around it
    try:
        reply = json.loads(cleaned)
    except json.JSONDecodeError:
        return {"answer": text or None, "formula": "", "values": [], "assumptions": ""}
    if not isinstance(reply, dict):
        return {"answer": text or None, "formula": "", "values": [], "assumptions": ""}
    return {"answer": reply.get("answer") or None, "formula": reply.get("formula") or "",
            "values": reply.get("values") or [], "assumptions": reply.get("assumptions") or ""}


def run_agent(model, question, reports, today, problems=(), previous=None, reason=None):
    """The agent's answer to the question, for this company and report:
    {"answer", "formula", "values", "assumptions", "tool_calls", "messages"}; answer is None if it
    couldn't answer. model is a chat model that supports tools.
    previous and reason: a second try continues the first try's conversation (previous), with the
    judge's reason added, so the data it already got isn't fetched again."""
    tools = {t.name: t for t in make_tools(reports)}
    chat = model.bind_tools(list(tools.values()))
    if previous:
        messages = previous["messages"] + [HumanMessage(RETRY.format(reason=reason))]
        calls = list(previous["tool_calls"])
    else:
        messages = [SystemMessage(PROMPT.format(reports=reports_text(reports, problems), today=today)),
                    HumanMessage(question)]
        calls = []

    def use(call):
        """One tool call's result."""
        return tools[call["name"]].invoke(call["args"]) if call["name"] in tools else {"error": "unknown tool"}

    for turn in range(MAX_ROUNDS + 1):
        reply = chat.invoke(messages)
        messages.append(reply)
        if not reply.tool_calls:
            return {**read_reply(reply.content), "tool_calls": calls, "messages": messages}
        if turn == MAX_ROUNDS:
            break   # still asking for tools after MAX_ROUNDS turns: stop
        # the tools this turn asked for run at the same time; their results keep the turn's order
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            results = list(pool.map(use, reply.tool_calls))
        for call, result in zip(reply.tool_calls, results):
            calls.append({"tool": call["name"], "args": call["args"]})
            messages.append(ToolMessage(json.dumps(result, default=str), tool_call_id=call["id"]))
    return {"answer": None, "formula": "", "values": [], "assumptions": "", "tool_calls": calls, "messages": messages}


def shown_answer(result):
    """The agent's answer as the user sees it: its 1 to 3 sentences. The numbers it used and the formula
    are shown in the details under the answer (app.agent_details)."""
    return result["answer"]
