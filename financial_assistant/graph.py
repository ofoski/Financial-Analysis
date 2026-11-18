"""The five steps connected as one LangGraph graph, with conversation memory.

Each step is a node that calls the existing functions; the nodes share one
state (a dictionary), and the edges decide which node runs next:

    rewrite --> extract --(information missing?)--> answer --> chart
                   |
                resolve --> format layer --> get values --> calculate --> answer --> chart

    rewrite       rewrite.rewrite_question: a follow-up message as a complete question
    extract       extractor.extract, extractor.missing_info
    resolve       resolver.find_company (then ask_official_name or choose_company), resolver.find_filing
    format layer  formats.not_applicable: lines that don't apply to the company's type
    get values    values.get_value, or the "doesn't apply" result
    calculate     calculator.calculate_all
    answer        answer.answer, or the missing-information message
    chart         charts.chart_plans: the charts for the answer, if one helps (none for one value)

Conversation memory: the graph is compiled with a checkpointer, which saves the
state after each message under the conversation's ID (thread_id). The answer
node adds each {"user", "assistant"} pair to state["history"], and the rewrite
node of the next message in the same conversation reads it. A new ID means a
new conversation with an empty history. The in-memory saver keeps histories
only while the program runs.

Parallel lookups: resolve, format layer and get values hand their independent
lookups (one per report, or per report and variable) to a pool of WORKERS
threads (Python's concurrent.futures), so they wait for SEC and the model at
the same time instead of one after another. The results keep their order.

Every node adds its time to state["seconds"]. ask() runs one message.
"""
import hashlib
import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

import cache
from answer import answer as write_answer
from calculator import calculate_all
from charts import chart_plans, chart_values
from errors import error_kind, log_error
from extractor import Extraction, app_model, extract, missing_info
from formats import not_applicable, not_applicable_result
from resolver import ask_official_name, choose_company, find_company, find_filing
from rewrite import rewrite_question
from tag_prompt import STATEMENT_BY_VARIABLE
from values import get_candidates, get_value

# asked after an answer when a chart could help and the user didn't ask for one; it's part of the
# conversation memory, so the rewrite step understands the user's reply to it
CHART_QUESTION = "Would you like to see this as a chart?"

KNOWN_VARIABLES = set(STATEMENT_BY_VARIABLE) | {"Shares Outstanding", "Price"}
WORKERS = 4  # lookups at the same time; SEC's pause is shared (resolver.wait_for_sec)


def saved(step, inputs, make):
    """The step's result for these inputs from the cache (kept 7 days), or make() and save it,
    so the same complete question asked again doesn't ask the model again. The key is the
    step's name, the prompt fingerprint and the inputs. An empty result isn't saved."""
    text = json.dumps(inputs, sort_keys=True, default=str)
    key = f"{step}:{cache.PROMPT_VERSION}:{hashlib.sha256(text.encode()).hexdigest()}"
    found = cache.get(key)
    if found is not None:
        return found
    result = make()
    return cache.put(key, result) if result else result


def in_parallel(function, jobs):
    """function(*job) for every job, run by WORKERS threads at the same time;
    the results come back in the order of the jobs."""
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        return list(pool.map(lambda job: function(*job), jobs))


class State(TypedDict, total=False):
    message: str            # the user's latest message, as typed
    history: list           # earlier {"user", "assistant"} pairs of this conversation
    question: str           # the latest message as a complete question (rewrite node)
    today: str
    extraction: dict        # extractor.Extraction as a plain dict (the checkpointer saves plain data)
    missing: str            # the missing-information message, "" if the question is complete
    reply_only: bool        # the rewrite step replied to the user: no question to answer this turn
    chart_only: bool        # the user only asked to see the previous answer as a chart
    offer_chart: bool       # the answer is followed by CHART_QUESTION
    variables: list         # the variables to look up (asked directly or needed by a metric)
    names: dict             # {legal company name: the name the user wrote}
    tickers: dict           # {legal company name: ticker}
    filings: list           # [(company, filing)] for every company and period that was found
    skip: dict              # {filing ID: {variable: format}} from the format layer
    values: list
    problems: list          # what couldn't be found, each with a plain message
    calculations: list
    answer: str
    charts: list            # the model's chart descriptions (charts.chart_plans), [] for none
    chart_values: dict      # {value name: number} the charts are drawn from
    seconds: dict           # time per node


def timed(state, name, start):
    """state["seconds"] with this node's time added."""
    seconds = dict(state.get("seconds", {}))
    seconds[name] = round(time.time() - start, 2)
    return seconds


def build_graph(model):
    """The graph for one model (from extractor.get_model or extractor.app_model)."""

    def rewrite_node(state):
        start = time.time()
        result = rewrite_question(model, state.get("history", []), state["message"])
        if result.chart:
            # only the previous answer as a chart: the app draws it from the previous question and values
            history = state.get("history", []) + [{"user": state["message"], "assistant": "(the chart was shown)"}]
            return {"history": history, "chart_only": True, "reply_only": False, "offer_chart": False,
                    "seconds": timed(state, "rewrite", start)}
        if result.reply.strip() and not result.question.strip():
            # no new answer needed (e.g. "no thanks" to a chart) or the message isn't clear: the reply ends the turn
            history = state.get("history", []) + [{"user": state["message"], "assistant": result.reply}]
            return {"answer": result.reply, "history": history, "reply_only": True, "chart_only": False,
                    "offer_chart": False, "seconds": timed(state, "rewrite", start)}
        return {"question": result.question, "reply_only": False, "chart_only": False,
                "seconds": timed(state, "rewrite", start)}

    def extract_node(state):
        start = time.time()
        extraction = Extraction.model_validate(saved(
            "extract", [state["question"], state.get("today")],
            lambda: extract(model, state["question"], today=state.get("today")).model_dump()))
        variables = list(dict.fromkeys(list(extraction.variables) + [v for m in extraction.metrics for v in m.variables]))
        return {"extraction": extraction.model_dump(), "missing": missing_info(extraction), "variables": variables,
                "seconds": timed(state, "extract", start)}

    def resolve_node(state):
        start = time.time()
        extraction = state["extraction"]
        problems = [{"item": item, "message": "this isn't one of the financial values this assistant can look up"}
                    for item in extraction["unsupported"]]
        names, tickers, companies = {}, {}, []
        for text in extraction["companies"]:
            company = find_company(text)
            if company["status"] == "not_found":
                company = ask_official_name(model, state["question"], text) or company
            elif company["status"] == "choose":
                company = choose_company(model, state["question"], text, company["matches"]) or company
            if company["status"] != "found":
                problems.append({"company": text, "message": company.get("message", "")})
                continue
            names[company["name"]] = text
            tickers[company["name"]] = company["ticker"]
            companies.append(company)
        # every company and period's report, looked up at the same time
        jobs = [(company, p) for company in companies for p in extraction["periods"]]
        found = in_parallel(lambda company, p: find_filing(company["cik"], p["year"], p["period"]), jobs)
        filings = []
        for (company, p), filing in zip(jobs, found):
            if filing["status"] != "found":
                problems.append({"company": company["name"], "period": f"{p['period']} {p['year']}",
                                 "message": filing.get("message", "")})
                continue
            filings.append((company, filing))
        return {"names": names, "tickers": tickers, "filings": filings, "problems": problems,
                "seconds": timed(state, "resolve", start)}

    def format_node(state):
        start = time.time()
        answers = in_parallel(lambda company, filing: not_applicable(model, company, filing, state["variables"]),
                              state["filings"])
        skip = {filing["filing_id"]: answer for (company, filing), answer in zip(state["filings"], answers)}
        return {"skip": skip, "seconds": timed(state, "format_layer", start)}

    def values_node(state):
        start = time.time()
        jobs = [(company, filing, variable) for company, filing in state["filings"]
                for variable in state["variables"] if variable in KNOWN_VARIABLES]
        # each statement is downloaded once first, so parallel jobs don't download the same one twice
        statements = {(filing["filing_id"], filing["report_date"], STATEMENT_BY_VARIABLE[v]): (company, filing, STATEMENT_BY_VARIABLE[v])
                      for company, filing, v in jobs if v in STATEMENT_BY_VARIABLE}
        in_parallel(get_candidates, list(statements.values()))

        def one_value(company, filing, variable):
            skip = state["skip"].get(filing["filing_id"], {})
            if variable in skip:
                return not_applicable_result(company, filing, variable, skip[variable])
            return get_value(model, company, filing, variable)
        results = in_parallel(one_value, jobs)
        return {"values": results, "seconds": timed(state, "values", start)}

    def calculate_node(state):
        start = time.time()
        inputs = [state["question"], state["values"], state["names"], state["extraction"]["metrics"]]
        calculations = saved("calculate", inputs, lambda: calculate_all(
            model, state["question"], state["values"], state["names"],
            state["extraction"]["metrics"])) if state["values"] else []
        return {"calculations": calculations, "seconds": timed(state, "calculate", start)}

    def answer_node(state):
        start = time.time()
        if state.get("missing"):
            reply = state["missing"]
        else:
            inputs = [state["question"], state["values"], state["calculations"], state["problems"],
                      state["names"], state.get("tickers")]
            reply = saved("answer", inputs, lambda: write_answer(
                model, state["question"], state["values"], state["calculations"],
                state["problems"], state["names"], state.get("tickers")))
        # a chart is offered when the user didn't ask for one and there are at least 2 values to compare
        found = [v for v in state.get("values", []) if v.get("status") == "found"]
        offer = (not state.get("missing") and state["extraction"].get("chart") != "yes" and len(found) >= 2)
        remembered = f"{reply}\n\n{CHART_QUESTION}" if offer else reply
        history = state.get("history", []) + [{"user": state["message"], "assistant": remembered}]
        return {"answer": reply, "history": history, "offer_chart": offer, "seconds": timed(state, "answer", start)}

    def chart_node(state):
        """The charts for the answer (charts.py), only when the user asked for a chart.
        Skipped without a model call otherwise, or when the question had missing information
        or fewer than 2 values. A failed chart never breaks the answer:
        it's logged, and the answer is shown without a chart."""
        start = time.time()
        named = {}
        plans = []
        if state["extraction"].get("chart") == "yes" and not state.get("missing") and state.get("values"):
            named = chart_values(state["values"], state.get("calculations", []), state["extraction"]["metrics"])
            try:
                plans = chart_plans(model, state["question"], named)
            except Exception as error:  # noqa: BLE001
                log_error(error_kind(error), error, state["question"], "chart", getattr(error, "tries", 1))
        return {"charts": plans, "chart_values": named, "seconds": timed(state, "chart", start)}

    def after_rewrite(state):
        """A reply to the user or a chart-only message ends the turn; a question goes on to the next steps."""
        return END if state.get("reply_only") or state.get("chart_only") else "extract"

    def after_extract(state):
        """Information missing -> straight to the answer, which asks for it."""
        return "answer" if state["missing"] else "resolve"

    graph = StateGraph(State)
    graph.add_node("rewrite", rewrite_node)
    graph.add_node("extract", extract_node)
    graph.add_node("resolve", resolve_node)
    graph.add_node("format_layer", format_node)
    graph.add_node("values", values_node)
    graph.add_node("calculate", calculate_node)
    graph.add_node("answer", answer_node)
    graph.add_node("chart", chart_node)
    graph.add_edge(START, "rewrite")
    graph.add_conditional_edges("rewrite", after_rewrite, ["extract", END])
    graph.add_conditional_edges("extract", after_extract, ["answer", "resolve"])
    graph.add_edge("resolve", "format_layer")
    graph.add_edge("format_layer", "values")
    graph.add_edge("values", "calculate")
    graph.add_edge("calculate", "answer")
    graph.add_edge("answer", "chart")
    graph.add_edge("chart", END)
    return graph.compile(checkpointer=MemorySaver())


def new_chat_id():
    """A new conversation ID: a new, empty history."""
    return str(uuid.uuid4())


def ask(message, chat_id=None, today=None, model=None, graph=None):
    """Runs one message through the graph and returns the final state
    (state["answer"] is the reply, state["question"] the complete question,
    state["seconds"] the time per node). Messages with the same chat_id are one
    conversation; without a chat_id the message starts a new one. Use the same
    graph for all messages of a conversation, since it holds the histories."""
    graph = graph or build_graph(model or app_model())
    config = {"configurable": {"thread_id": chat_id or new_chat_id()}}
    return graph.invoke({"message": message, "today": today or date.today().isoformat(), "seconds": {}}, config)


if __name__ == "__main__":
    import sys
    result = ask(" ".join(sys.argv[1:]) or "What was Valvoline's revenue in 2024?")
    print(result["answer"])
    print(result["seconds"])
