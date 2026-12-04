"""Monitoring: every question the app answers, and each of its steps, saved in one SQLite file
(logs/monitoring.sqlite), so token use, time and answers can be checked later. Rows older than
KEEP_DAYS are deleted. No names, IP addresses or keys are saved.

questions: one row per question: when, which chat, what the user typed, the complete question,
           the answer (or the error message shown), the status, the model, whether the cache was
           used, and the totals.
steps:     4 rows per question, one per measure (input tokens, output tokens, seconds, output),
           with one column per step (rewrite, extract, resolve, format_layer, values, calculate,
           answer). The output row holds what each step produced.
"""
import os
import sqlite3
import threading
import time
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from langgraph.config import get_config

import cache
from errors import log

FILE = Path(__file__).parent / "logs" / "monitoring.sqlite"
KEEP_DAYS = 90
# the private Hugging Face Storage Bucket that keeps the database (e.g. "your-name/your-bucket"):
# on Render the app's disk is wiped when it sleeps or restarts, so the database is uploaded there after each
# question and downloaded when the app starts. HF_TOKEN must be a token that can write to the bucket.
# SQLite itself always works on the local disk. Not set on your computer: nothing is uploaded.
BUCKET = os.environ.get("MONITORING_BUCKET")
_copy_lock = threading.Lock()

_calls = {}                   # {chat ID: [one dict per model call of the question running in that chat]}
_calls_lock = threading.Lock()   # parallel steps add calls at the same time


class TokenListener(BaseCallbackHandler):
    """Attached to each model (extractor.get_model): after every call it notes the step that made it,
    the model, the seconds, and the input and output tokens (and Cloudflare's Neurons). LangGraph
    passes the step's name and the chat ID with each call, also to the calls a step runs in parallel."""

    def __init__(self, model):
        self.model = model   # e.g. "cloudflare account 2" or "huggingface google/gemma-4-31B-it"
        self.started = {}    # {call ID: (start time, step, chat ID)}

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        metadata = metadata or {}
        self.started[run_id] = (time.time(), metadata.get("langgraph_node"), metadata.get("thread_id"))

    def on_llm_end(self, response, *, run_id, **kwargs):
        start, step, chat_id = self.started.pop(run_id, (time.time(), None, None))
        usage = (response.llm_output or {}).get("token_usage") or {}
        add_call(chat_id, {"step": step, "model": self.model, "seconds": round(time.time() - start, 2),
                           "input_tokens": usage.get("prompt_tokens") or 0,
                           "output_tokens": usage.get("completion_tokens") or 0, "neurons": usage.get("neurons"),
                           # the call's price in dollars as Hugging Face reports it (None for other providers)
                           "cost": usage.get("cost")})

    def on_llm_error(self, error, *, run_id, **kwargs):
        start, step, chat_id = self.started.pop(run_id, (time.time(), None, None))
        add_call(chat_id, {"step": step, "model": self.model, "seconds": round(time.time() - start, 2),
                           "input_tokens": 0, "output_tokens": 0, "error": f"{type(error).__name__}: {error}"[:300]})


def add_call(chat_id, call):
    """Notes one model call under its chat."""
    with _calls_lock:
        _calls.setdefault(chat_id, []).append(call)


def take_calls(chat_id):
    """The model calls noted for a chat since the last time, and forgets them (one question's calls)."""
    with _calls_lock:
        return _calls.pop(chat_id, [])


def note_cache_hit():
    """Called where the app reuses a saved model result instead of asking the model: notes it under
    the running step and chat, so a step with 0 tokens shows it came from the cache."""
    try:
        config = get_config()   # LangGraph tells which step and chat are running
    except RuntimeError:
        return                  # not inside the app's graph (a test script): nothing to note
    add_call(config.get("configurable", {}).get("thread_id"),
             {"step": config.get("metadata", {}).get("langgraph_node"), "from_cache": True})


# the steps, in the order of the steps table's columns
STEPS = ["rewrite", "extract", "resolve", "format_layer", "values", "calculate", "answer", "judge", "agent"]


def periods_text(periods):
    """[{"year": 2024, "period": "FY"}] -> 'FY 2024'."""
    return ", ".join(f"{p.get('period')} {p.get('year')}" for p in periods or [])


def extract_text(state):
    """What the extract step found: 'Apple | FY 2024 | Revenue | calculations: gross margin'."""
    e = state.get("extraction") or {}
    parts = [", ".join(e.get("companies", [])), periods_text(e.get("periods")), ", ".join(e.get("variables", []))]
    if e.get("metrics"):
        parts.append("calculations: " + ", ".join(m["name"] for m in e["metrics"]))
    return " | ".join(part for part in parts if part)


def resolve_text(state):
    """The companies and reports found, and what wasn't found."""
    parts = [f"{company['name']} ({filing['period']} {filing['year']}, report of {filing['report_date']})"
             for company, filing in state.get("filings", [])]
    for p in state.get("problems", []):
        where = " ".join(str(x) for x in (p.get("company") or p.get("item"), p.get("period")) if x)
        parts.append(f"{where}: {p.get('message')}")
    return "; ".join(parts)


def format_text(state):
    """The values marked as not applying to the company's type, or 'nothing excluded'."""
    marked = [f"{variable}: {kind}" for skip in (state.get("skip") or {}).values() for variable, kind in skip.items()]
    return "; ".join(marked) or "nothing excluded"


def values_text(state):
    """Each value with its amount and tags: 'Apple Inc., Revenue FY 2024 = 391,035,000,000 (RevenueFrom...)'."""
    parts = []
    for v in state.get("values", []):
        if v.get("status") == "found":
            parts.append(f"{v['company']}, {v['variable']} {v['period']} = {v['value']:,.0f} "
                         f"({', '.join(v.get('tags') or [])})")
        else:
            parts.append(f"{v['company']}, {v['variable']} {v['period']}: {v.get('message', v.get('status'))}")
    return "; ".join(parts)


def calculate_text(state):
    """Each formula and its result, or 'no calculation'."""
    return "; ".join(f"{c['formula']} = {c.get('text') or c.get('message')}"
                     for c in state.get("calculations", [])) or "no calculation"


# the output row: what each step produced. rewrite and answer are left empty: the complete
# question and the answer are already in the questions table
def all_verdicts(state):
    """Every judge verdict of the turn, in order: [(who, {"verdict", "reason"})], who being "workflow",
    "agent try 1" or "agent try 2"."""
    verdicts = [("workflow", state["verdict"])] if state.get("verdict") else []
    for result in state.get("agent_answers") or []:
        verdicts += [(f"agent try {n}", v) for n, v in enumerate(result.get("agent_verdicts") or [], 1)]
    return verdicts


def judge_text(state):
    """Every judge verdict with its reason: 'workflow fail: ... | agent try 1 pass: ...'."""
    return " | ".join(f"{who} {v['verdict']}: {v.get('reason', '')}" for who, v in all_verdicts(state))


def judge_summary(state):
    """The questions table's summary of the judge and the agent: path, judge fails, agent tries and
    verified (whether the answer shown passed the judge; empty when the judge didn't run)."""
    verdicts = all_verdicts(state)
    tries = sum(1 for who, _ in verdicts if who.startswith("agent"))
    path = " > ".join(["workflow"] + ["agent"] * tries) if state.get("verdict") else ("agent" if tries else "")
    verified = "yes" if verdicts and verdicts[-1][1]["verdict"] == "pass" else ("no" if verdicts else "")
    return {"path": path, "judge_fails": sum(1 for _, v in verdicts if v["verdict"] == "fail"),
            "agent_tries": tries, "verified": verified}


def agent_text(state):
    """The agent's tool calls per try: 'agent try 1: | get_price {...} | ... | agent try 2: | ...'
    (its verdicts are in the judge column)."""
    parts = []
    for result in state.get("agent_answers", []):
        for n, calls in enumerate(result.get("tries_calls") or [result.get("tool_calls", [])], 1):
            parts.append(f"agent try {n}:")
            parts += [f"{call['tool']} {call['args']}" for call in calls]
    return " | ".join(parts)


STEP_OUTPUT = {"extract": extract_text, "resolve": resolve_text, "format_layer": format_text,
               "values": values_text, "calculate": calculate_text, "judge": judge_text,
               "agent": agent_text}


def record_question(chat_id, message, started, state, status, answer, model, error=None):
    """Saves one finished turn: its row in questions and its 4 rows in steps (input tokens, output
    tokens, seconds, output). A step that didn't run this turn is left empty."""
    calls = take_calls(chat_id)
    ran = dict(state.get("seconds", {}))   # the app's own time per step, for the steps that ran
    for call in calls:   # a step that failed has no time of its own, but its calls are noted
        if call.get("step") and call["step"] not in ran:
            ran[call["step"]] = round(sum(c.get("seconds") or 0 for c in calls if c.get("step") == call["step"]), 2)
    rows = {"input tokens": {}, "output tokens": {}, "seconds": {}, "output": {}}
    for step in STEPS:
        if step not in ran:
            continue
        model_calls = [c for c in calls if c.get("step") == step and not c.get("from_cache")]
        rows["input tokens"][step] = sum(c.get("input_tokens") or 0 for c in model_calls)
        rows["output tokens"][step] = sum(c.get("output_tokens") or 0 for c in model_calls)
        rows["seconds"][step] = ran[step]
        if step in STEP_OUTPUT:
            rows["output"][step] = STEP_OUTPUT[step](state)
    question = {"asked_at": started, "chat_id": chat_id, "message": message,
                "question": state.get("question") if "rewrite" in ran else None,
                "answer": answer, "status": status, "error": error, "model": model,
                "cache_used": any(c.get("from_cache") for c in calls),
                "total_seconds": round(time.time() - started, 2),
                "total_input_tokens": sum(rows["input tokens"].values()),
                "total_output_tokens": sum(rows["output tokens"].values()),
                "prompt_version": cache.PROMPT_VERSION, "peak_memory_mb": memory_mb("VmHWM"),
                "total_cost": round(sum(c.get("cost") or 0 for c in calls), 8), **judge_summary(state)}
    return save_question(question, rows)


QUESTION_COLUMNS = ["asked_at", "chat_id", "message", "question", "answer", "status", "error", "model", "cache_used",
                    "total_seconds", "total_input_tokens", "total_output_tokens", "prompt_version", "peak_memory_mb",
                    "total_cost", "path", "judge_fails", "agent_tries", "verified"]


def connect():
    """The monitoring database, created on first use; rows older than KEEP_DAYS are deleted.

    questions: one row per question (id is the primary key).
    steps:     4 rows per question (input tokens, output tokens, seconds, output), one column per
               step; id links to questions.id, and id + measure is the primary key."""
    FILE.parent.mkdir(exist_ok=True)
    connection = sqlite3.connect(FILE)
    connection.executescript("""
        CREATE TABLE IF NOT EXISTS questions (
            id INTEGER PRIMARY KEY, asked_at TEXT, chat_id TEXT, message TEXT, question TEXT, answer TEXT,
            status TEXT, error TEXT, model TEXT, cache_used TEXT, total_seconds REAL,
            total_input_tokens INTEGER, total_output_tokens INTEGER, prompt_version TEXT, peak_memory_mb REAL,
            total_cost REAL, path TEXT, judge_fails INTEGER, agent_tries INTEGER, verified TEXT);
        CREATE TABLE IF NOT EXISTS steps (
            id INTEGER REFERENCES questions(id), measure TEXT,
            rewrite, extract, resolve, format_layer, "values", calculate, answer, judge, agent,
            PRIMARY KEY (id, measure));
    """)
    # a database made before the memory or cost column existed gets it now (its old rows stay empty there)
    existing = [row[1] for row in connection.execute("PRAGMA table_info(questions)")]
    if "peak_memory_mb" not in existing:
        connection.execute("ALTER TABLE questions ADD COLUMN peak_memory_mb REAL")
    for column, kind in [("total_cost", "REAL"), ("path", "TEXT"), ("judge_fails", "INTEGER"),
                         ("agent_tries", "INTEGER"), ("verified", "TEXT")]:
        if column not in existing:
            connection.execute(f"ALTER TABLE questions ADD COLUMN {column} {kind}")
    step_columns = [row[1] for row in connection.execute("PRAGMA table_info(steps)")]
    for column in ("judge", "agent"):
        if column not in step_columns:
            connection.execute(f"ALTER TABLE steps ADD COLUMN {column}")
    old = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() - KEEP_DAYS * 24 * 60 * 60))
    connection.execute("DELETE FROM steps WHERE id IN (SELECT id FROM questions WHERE asked_at < ?)", (old,))
    connection.execute("DELETE FROM questions WHERE asked_at < ?", (old,))
    return connection


def save_question(question, rows):
    """Saves one question (the questions columns) and its step rows ({measure: {step: value}}).
    Returns the question's id."""
    question = dict(question, asked_at=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(question["asked_at"])),
                    cache_used="yes" if question.get("cache_used") else "no")
    with connect() as connection:
        cursor = connection.execute(
            f"INSERT INTO questions ({', '.join(QUESTION_COLUMNS)}) VALUES ({', '.join('?' * len(QUESTION_COLUMNS))})",  # noqa: S608
            [question.get(column) for column in QUESTION_COLUMNS])
        question_id = cursor.lastrowid
        connection.executemany(
            'INSERT INTO steps (id, measure, rewrite, extract, resolve, format_layer, "values", calculate, answer, '
            "judge, agent) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [[question_id, measure] + [values.get(step) for step in STEPS] for measure, values in rows.items()])
    # uploaded in the background, so the user doesn't wait for it
    threading.Thread(target=copy_to_bucket, daemon=True).start()
    return question_id


def restore_from_bucket():
    """When the app starts: the database saved in the bucket is downloaded to the local disk, so the
    history continues after the app slept or restarted. Nothing happens without a bucket setting."""
    if not BUCKET:
        return
    import httpx
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError
    try:
        FILE.parent.mkdir(exist_ok=True)
        HfApi().download_bucket_files(BUCKET, [(FILE.name, FILE)])
    # a file problem, a network problem, or Hugging Face refusing (e.g. a wrong token or bucket name)
    except (OSError, httpx.HTTPError, HfHubHTTPError) as error:
        log.warning(f"monitoring | couldn't download the database from the bucket: {error}")


def copy_to_bucket():
    """After a question is saved: a consistent copy of the database (SQLite's own backup) is made,
    then uploaded to the bucket. A failure is only logged."""
    if not BUCKET:
        return
    import httpx
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError
    try:
        with _copy_lock:
            snapshot = FILE.with_suffix(".copy")
            source, target = sqlite3.connect(FILE), sqlite3.connect(snapshot)
            try:
                source.backup(target)
            finally:
                source.close()
                target.close()
            HfApi().batch_bucket_files(BUCKET, add=[(snapshot, FILE.name)])
    # a file or database problem, a network problem, or Hugging Face refusing the upload
    except (OSError, sqlite3.Error, httpx.HTTPError, HfHubHTTPError) as error:
        log.warning(f"monitoring | couldn't upload the database to the bucket: {error}")


def month_cost():
    """This month's model cost in dollars: the costs Hugging Face reported for every question since
    the 1st of the month (saved in total_cost)."""
    with connect() as connection:
        return connection.execute("SELECT COALESCE(SUM(total_cost), 0) FROM questions WHERE asked_at >= ?",
                                  (time.strftime("%Y-%m-01"),)).fetchone()[0]


def usage_of(chat_ids):
    """One visitor's questions, oldest first, from the chats of their visit:
    [(question, input tokens, output tokens, seconds, cost)]. Other visitors' questions are never included."""
    if not chat_ids:
        return []
    marks = ", ".join("?" for _ in chat_ids)
    with connect() as connection:
        return connection.execute(
            "SELECT message, total_input_tokens, total_output_tokens, total_seconds, total_cost FROM questions "  # noqa: S608
            f"WHERE chat_id IN ({marks}) ORDER BY id", list(chat_ids)).fetchall()


def remaining_credit():
    """The Hugging Face credit left in dollars, as the Billing page shows it, or None when it can't be
    read. Reads Hugging Face's billing address (not officially documented) with HF_TOKEN, which needs
    the "Read billing usage" permission."""
    import requests
    try:
        response = requests.get("https://huggingface.co/api/settings/billing/credits", timeout=10,
                                headers={"Authorization": f"Bearer {os.environ.get('HF_TOKEN', '').strip()}"})
        response.raise_for_status()
        return float(response.json()["balanceUsd"])
    except (requests.RequestException, KeyError, TypeError, ValueError) as error:
        log.warning(f"monitoring | couldn't read the Hugging Face credit: {error}")
        return None


def memory_mb(field="VmRSS"):
    """The app's memory in MB from Linux (Render): VmRSS is the memory used now, VmHWM the highest
    since reset_peak_memory. None where Linux's /proc isn't available (e.g. on Windows)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith(field + ":"):
                return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        return None
    return None


def reset_peak_memory():
    """When a question starts: Linux starts counting the highest memory (VmHWM) again, so the
    number saved with the question is this question's own. Does nothing where it isn't allowed."""
    try:
        Path("/proc/self/clear_refs").write_text("5")
    except OSError:
        pass

