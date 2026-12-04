"""The chat interface of the financial assistant (Gradio).

A thin layer over graph.py: each message runs through the same graph as
graph.ask(), one step at a time, so the chat can show which step is running.
Each browser tab is its own conversation (its own chat ID), so follow-up
questions ("and 2023?") work inside it, and "New chat" starts a new one.

Under each answer, a closed "Details" section shows each value with its
period, the tags it came from and a link to the report on SEC. Charts (charts.py) are made only when the user asks for one; otherwise, when
there are values to compare, a message after the answer asks "Would you like to see this as
a chart?" with a "Yes, show chart" option.

Run: python app.py, then open the address it prints. By default it uses Gemma 4 31B through
Hugging Face (needs HF_TOKEN). When the credit left is below HF_MIN_CREDIT (default $0.20; if it
can't be read, this month's estimated cost reaches HF_MONTHLY_BUDGET, default $1.80),
or Hugging Face refuses for the account's limit, users are told to try again next month.
"""
import argparse
import os
import threading
import time
from datetime import date

import gradio as gr
from starlette.middleware import Middleware

import monitoring
from errors import MESSAGES, error_kind, log_error
from extractor import MAIN_MODEL, MIN_CREDIT, MONTHLY_BUDGET, app_model
from charts import figures
from graph import CHART_QUESTION, build_graph, new_chat_id
from wording import company_name, long_date, money



def choose_model():
    """The model chosen when starting the app; without options, MAIN_MODEL (Cloudflare)."""
    parser = argparse.ArgumentParser(description="The financial assistant chat.")
    parser.add_argument("--model", default=MAIN_MODEL[1], help="a model of MAIN_MODEL's provider")
    args, _ = parser.parse_known_args()
    return (MAIN_MODEL[0], args.model)


monitoring.restore_from_bucket()   # on the Space: the saved history comes back first
MODEL = app_model(choose_model())
MODEL_NAME = choose_model()[1].split("/")[-1]   # e.g. gemma-4-26b-a4b-it, saved by monitoring
GRAPH = build_graph(MODEL)

# questions one visitor (IP address) may ask, so no one can use up the monthly credit by sending many
PER_MINUTE = 4
PER_DAY = 12
LIMIT_MESSAGE = "You've reached the question limit for now. Please try again a little later."
asked = {}   # visitor: the times of their questions in the last day (kept in memory; a restart clears it)
asked_lock = threading.Lock()


def visitor(request):
    """The visitor's IP address. On the Space the app is behind a proxy, which passes it on in
    the x-forwarded-for header."""
    if request is None:
        return "local"
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    return forwarded or (request.client.host if request.client else "local")


def over_limit(who, now):
    """True when this visitor already asked PER_MINUTE questions in the last minute or PER_DAY in the
    last day; otherwise this question is counted and False is returned."""
    with asked_lock:
        times = [asked_at for asked_at in asked.get(who, []) if now - asked_at < 24 * 60 * 60]
        if sum(now - asked_at < 60 for asked_at in times) >= PER_MINUTE or len(times) >= PER_DAY:
            asked[who] = times
            return True
        asked[who] = times + [now]
        return False

# what the chat shows while the step after each finished step runs
NEXT_STEP = {
    "rewrite": "Reading the question…",
    "extract": "Finding the companies and their reports…",
    "resolve": "Checking which values apply to each company…",
    "format_layer": "Reading the values from the reports…",
    "values": "Calculating…",
    "calculate": "Writing the answer…",
    "answer": "Checking the answer…",   # the judge checks the answer before it is shown
}
# the step that runs after each finished step, to name the step that failed in the log
FOLLOWING = {"rewrite": "extract", "extract": "resolve", "resolve": "format_layer", "format_layer": "values",
             "values": "calculate", "calculate": "answer", "answer": "judge", "judge": "agent", "agent": "answer"}

# one text size for the whole chat (questions, answers and details), a little smaller than Gradio's default
# Gradio's footer ("Use via API · Built with Gradio · Settings") is hidden
CSS = """
#chat, #chat * { font-size: 14px !important; }
footer { display: none !important; }
/* no box around any message; the user's questions are in bold, so it stays clear who said what */
#chat .message, #chat .bubble, #chat .message-wrap .message, #chat .user, #chat .bot,
#chat .message.user, #chat .message.bot { border: none !important; box-shadow: none !important;
                                          background: transparent !important; }
#chat .user, #chat .user * { font-weight: 600 !important; }
/* the tag names in the details table: smaller, and wrapped, so a long tag doesn't squeeze the other columns */
#chat table code { font-size: 11px !important; white-space: normal !important; overflow-wrap: anywhere; }
/* column names stay on one line, and other cells break only between words */
#chat table th { white-space: nowrap !important; }
#chat table td { word-break: normal !important; overflow-wrap: normal !important; }
/* Gradio always shows a trash ("Clear") icon on the chat, with no setting for it; "New chat" does that job */
#chat button[aria-label*="lear" i], #chat button[title*="lear" i] { display: none !important; }
"""

EXAMPLES = [
    "What was Apple's revenue in 2024?",
    "Compare Nike and Under Armour revenue in 2024",
    "What was Microsoft's free cash flow from 2022 to 2024?",
    "What was JPMorgan's total assets in Q2 2025?",
]


def report_link(company, filing):
    """The address of the report on SEC."""
    folder = filing["filing_id"].replace("-", "")
    return f"https://www.sec.gov/Archives/edgar/data/{int(company['cik'])}/{folder}/{filing['document']}"


def amount(value):
    """A value for the details table: money, or a plain number for EPS and shares."""
    if value.get("value") is None:   # a value that wasn't found may have no "value" at all
        return "—"
    if value["variable"] == "Shares Outstanding":
        return f"{value['value']:,.0f} shares"
    if value["variable"] in ("EPS Diluted", "Price"):
        return f"${value['value']:,.2f}"
    return money(value["value"])


# the agent's tools, as the user reads them in the details
TOOL_SOURCES = {"get_price": "share price", "get_shares": "cover page", "calculate": "calculated"}


def plain_number(value):
    """A number the agent used, readable: 344.76 billion, 2.80 million, or as it is when small
    (a ratio or a price). No unit is added, since it can be dollars, shares or a ratio."""
    if not isinstance(value, (int, float)):
        return str(value)
    for size, word in [(1e12, "trillion"), (1e9, "billion"), (1e6, "million")]:
        if abs(value) >= size:
            return f"{value / size:,.2f} {word}"
    return f"{value:,.4f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:,.0f}"


def agent_details(state):
    """The details under the agent's answer, as Markdown: each number it used with its source, and
    its formula. Empty when the agent didn't answer."""
    results = [r for r in state.get("agent_answers") or [] if r.get("values")]
    if not results:
        return ""
    lines = ["| Company | Value | Period | Amount | Source |", "|---|---|---|---|---|"]
    for result in results:
        for v in result["values"]:
            if not isinstance(v, dict):
                continue
            source = str(v.get("source", ""))
            source = TOOL_SOURCES.get(source, source if " " in source or not source else f"`{source}`")
            lines.append(f"| {v.get('company', '')} | {v.get('name', '')} | {v.get('period', '')} | "
                         f"{plain_number(v.get('value'))} | {source} |")
    text = "\n".join(lines)
    formulas = [r["formula"] for r in results if r.get("formula")]
    if formulas:
        text += "\n\n**Formula**\n\n" + "\n".join(f"- {f}" for f in formulas)
    return text


def details(state):
    """The details under an answer, as Markdown: the values and the calculations. The time per step
    isn't shown to the user (it stays in state["seconds"], for monitoring)."""
    links = {}
    for company, filing in state.get("filings", []):
        links[(company["name"], f"{filing['period']} {filing['year']}")] = report_link(company, filing)

    lines = ["| Company | Value | Period | Amount | Tags | Report |", "|---|---|---|---|---|---|"]
    for v in state.get("values", []):
        tags = ", ".join(f"`{t}`" for t in v.get("tags") or []) or v.get("message", "")
        link = links.get((v["company"], v["period"]))
        period = v["period"] + (f" (ended {long_date(v['report_date'])})" if v.get("report_date") else "")
        report = f"[{v['source']} report]({link})" if v.get("source") and link else f"[open]({link})" if link else ""
        lines.append(f"| {company_name(v['company'])} | {v['variable']} | {period} | {amount(v)} | {tags} | {report} |")
    text = "\n".join(lines)

    if state.get("calculations"):
        text += "\n\n**Calculations**\n\n" + "\n".join(
            f"- {c['formula']} = {c.get('text') or c.get('message')}" for c in state["calculations"])
    return text


def record(chat_id, message, started, status, answer, error=None):
    """Saves the finished turn in the monitoring database (monitoring.py). Saving never breaks
    the answer: a problem here only goes to logs/errors.log."""
    try:
        state = GRAPH.get_state({"configurable": {"thread_id": chat_id}}).values
        monitoring.record_question(chat_id, message, started, state, status, answer,
                                   MODEL_NAME, error)
    except Exception as problem:  # noqa: BLE001
        log_error(error_kind(problem), problem, message, "monitoring", 1)


def budget_used_up():
    """True when the Hugging Face credit left is below MIN_CREDIT, read from Hugging Face. If it
    can't be read, this month's cost (the costs Hugging Face reported, saved by monitoring) against
    MONTHLY_BUDGET is used instead. Only the paid Hugging Face model has a budget."""
    if MAIN_MODEL[0] != "huggingface":
        return False
    credit = monitoring.remaining_credit()
    if credit is not None:
        return credit < MIN_CREDIT
    return monitoring.month_cost() >= MONTHLY_BUDGET


def respond(message, chat, chat_id, request: gr.Request = None):
    """Runs the message through the graph step by step, showing the running
    step, then the answer and its details."""
    message = message.strip()
    if not message:
        yield chat, "", chat_id
        return
    chat = chat + [{"role": "user", "content": message},
                   {"role": "assistant", "content": "Reading the question…"}]
    yield chat, "", chat_id

    config = {"configurable": {"thread_id": chat_id}}
    steps = []
    chart_asked = False
    started = time.time()
    if over_limit(visitor(request), started):
        # too many questions from this visitor: no model call, so nothing is billed
        chat[-1] = {"role": "assistant", "content": LIMIT_MESSAGE}
        yield chat, "", chat_id
        record(chat_id, message, started, "question limit", LIMIT_MESSAGE, "visitor's question limit reached")
        return
    if budget_used_up():
        # this month's amount for the paid model is (almost) spent: no model call, so nothing is billed
        chat[-1] = {"role": "assistant", "content": MESSAGES["usage limit"]}
        yield chat, "", chat_id
        record(chat_id, message, started, "usage limit", MESSAGES["usage limit"], "monthly budget reached")
        return
    monitoring.reset_peak_memory()   # the highest memory saved with this question is its own
    try:
        for update in GRAPH.stream({"message": message, "today": date.today().isoformat(), "seconds": {}},
                                   config, stream_mode="updates"):
            step = next(iter(update))
            steps.append(step)
            if step == "rewrite" and update["rewrite"].get("chart_only"):
                # the user only asked to see the last answer as a chart (e.g. "yes please"): no new answer
                chat = [as_dict(message) for message in chat]
                for old in chat:
                    old.pop("options", None)   # the earlier "Yes, show chart" option is used up
                chat[-1] = {"role": "assistant", "content": "Drawing the chart…"}
                yield chat, "", chat_id
                chat = chat[:-1] + last_answer_charts(chat_id)
                yield chat, "", chat_id
                record(chat_id, message, started, "chart", "(the chart of the previous answer)")
                return
            if step == "rewrite" and update["rewrite"].get("reply_only"):
                # the rewrite step replied to the user (no new answer needed, or the message isn't clear)
                chat[-1] = {"role": "assistant", "content": update["rewrite"]["answer"]}
                yield chat, "", chat_id
                record(chat_id, message, started, "reply", update["rewrite"]["answer"])
                return
            if step == "extract":
                chart_asked = update["extract"]["extraction"].get("chart") == "yes"
            if step in NEXT_STEP:
                chat[-1] = {"role": "assistant", "content": NEXT_STEP[step]}
                yield chat, "", chat_id
            elif step == "judge" and update["judge"]["verdict"]["verdict"] == "fail":
                # the judge didn't pass the workflow's answer: the agent works on the question
                chat[-1] = {"role": "assistant", "content": "Looking into this further…"}
                yield chat, "", chat_id
    except Exception as error:  # noqa: BLE001
        # the full error goes to logs/errors.log; the user sees a short message for its kind
        kind = error_kind(error)
        failed_step = FOLLOWING.get(steps[-1], "answer") if steps else "rewrite"
        log_error(kind, error, message, failed_step, getattr(error, "tries", 1))
        chat[-1] = {"role": "assistant", "content": MESSAGES[kind]}
        yield chat, "", chat_id
        # status: the error's kind (usage limit, unavailable, rate limit or other), as in errors.log
        record(chat_id, message, started, kind, MESSAGES[kind], f"{failed_step}: {type(error).__name__}: {error}")
        return

    state = GRAPH.get_state(config).values
    # the answer is shown only now, after the judge (and the agent if needed): never an unchecked draft
    chat[-1] = {"role": "assistant", "content": state.get("answer", "")}
    if chart_asked and "values" in steps:
        chat.append({"role": "assistant", "content": "Drawing the chart…"})
        yield chat, "", chat_id
        chat.pop()   # "Drawing the chart…"
        # each chart under the answer; a chart that can't be drawn is logged, and the answer stays
        try:
            for figure in figures(state):
                chat.append({"role": "assistant", "content": gr.Plot(figure)})
        except Exception as error:  # noqa: BLE001
            log_error(error_kind(error), error, message, "chart", 1)
    if "values" in steps and state.get("values"):
        chat.append({"role": "assistant", "content": details(state),
                     "metadata": {"title": "Details: values and sources", "status": "done"}})
    elif agent_details(state):
        chat.append({"role": "assistant", "content": agent_details(state),
                     "metadata": {"title": "Details: values and sources", "status": "done"}})
    yield chat, "", chat_id
    record(chat_id, message, started, "missing information" if state.get("missing") else "answered",
           state.get("answer", ""))


SHOW_CHART = "📈 Yes, show chart"


def as_dict(message):
    """A chat message as a dict (the chat gives its messages back as dicts or objects).
    Gradio gives a text back as a list of parts, [{"text": "...", "type": "text"}]: that
    becomes the plain text again, so it is shown as text and not as the list."""
    if isinstance(message, dict):
        message = dict(message)
    else:
        message = {key: getattr(message, key) for key in ("role", "content", "metadata", "options")
                   if getattr(message, key, None) is not None}
    content = message.get("content")
    if isinstance(content, list) and content and all(
            isinstance(part, dict) and part.get("type") == "text" for part in content):
        message["content"] = "".join(part["text"] for part in content)
    return message


def chart_offer(chat, chat_id):
    """After an answer, a message of its own asking "Would you like to see this as a chart?",
    with a "Yes, show chart" option under it: only when the user didn't ask for a chart and
    there are at least 2 values to compare (a single value never needs a chart)."""
    state = GRAPH.get_state({"configurable": {"thread_id": chat_id}}).values
    if not state.get("offer_chart") or state.get("reply_only") or state.get("chart_only") or not chat:
        return chat
    return chat + [{"role": "assistant", "content": f"*{CHART_QUESTION}*", "options": [{"value": SHOW_CHART}]}]


def show_chart(chat, chat_id, selected: gr.SelectData):
    """When "Show chart" is clicked: the option goes away and the charts of the last answer appear, made by
    the same chart step as a question that asks for a chart (charts.py)."""
    if selected.value != SHOW_CHART:
        yield chat
        return
    chat = [as_dict(message) for message in chat]
    for message in chat:
        message.pop("options", None)   # the option disappears once used
    yield chat + [{"role": "assistant", "content": "Drawing the chart…"}]   # shown at once
    yield chat + last_answer_charts(chat_id)


def last_answer_charts(chat_id):
    """The chart messages for the last answer, by the chart rules (charts.figures), or a short note
    when no chart fits."""
    state = GRAPH.get_state({"configurable": {"thread_id": chat_id}}).values
    drawn = []
    try:
        drawn = figures(state)
    except Exception as error:  # noqa: BLE001
        log_error(error_kind(error), error, state.get("question", ""), "chart", getattr(error, "tries", 1))
    return ([{"role": "assistant", "content": gr.Plot(figure)} for figure in drawn] or
            [{"role": "assistant", "content": "A chart doesn't help for this answer."}])


def new_chat():
    """An empty chat with a new chat ID."""
    return [], "", new_chat_id()


USAGE_COLUMNS = ["Question", "Tokens", "Seconds", "Cost"]


def update_usage(chat_id, visit_chats):
    """The Usage tab after an answer: this chat is added to the visit's chats, and the table shows the
    questions of those chats only, with a total row. A visit lasts until the page is reloaded.
    The cost is what Hugging Face reported for the question's model calls (saved by monitoring);
    a model that reports no cost shows $0."""
    if chat_id not in visit_chats:
        visit_chats = visit_chats + [chat_id]
    # input and output tokens together: visitors want how much a question used, not the split
    rows = [[question, (tokens_in or 0) + (tokens_out or 0), seconds or 0, cost or 0]
            for question, tokens_in, tokens_out, seconds, cost in monitoring.usage_of(visit_chats)]
    if rows:
        rows.append(["Total", sum(r[1] for r in rows), round(sum(r[2] for r in rows), 1), sum(r[3] for r in rows)])
    for row in rows:
        row[3] = f"${row[3]:.4f}"
    return rows, visit_chats


with gr.Blocks(title="Financial Assistant", fill_height=True) as demo:
    gr.Markdown("## Financial Assistant\n"
                "Ask about US public companies' financial results. The values come from the companies' "
                "10-K and 10-Q reports on SEC. Questions and answers are saved anonymously to monitor and "
                "improve the assistant, so please don't enter personal information. This is not financial advice.")
    chat_id = gr.State(new_chat_id)
    visit_chats = gr.State(list)   # the chat IDs of this visit, for the Usage tab
    with gr.Tab("Chat"):
        # the chat fills the window's height and scrolls inside, so the page itself never scrolls
        # buttons=[]: no share, copy or copy-all icons on the chat ("New chat" clears it)
        chat = gr.Chatbot(show_label=False, elem_id="chat", scale=1, buttons=[])
        with gr.Row():
            box = gr.Textbox(placeholder="For example: What was Apple's revenue in 2024?", show_label=False,
                             scale=8, autofocus=True)
            send = gr.Button("Send", variant="primary", scale=1)
            clear = gr.Button("New chat", scale=1)
        gr.Examples(EXAMPLES, inputs=box, label="Examples")
    with gr.Tab("Usage"):
        gr.Markdown("Your questions during this visit, with the tokens the model used, the time each took "
                    "and what it cost.")
        usage = gr.Dataframe(headers=USAGE_COLUMNS, interactive=False, show_label=False)

    # show_progress="hidden": the chat shows its own step messages, so Gradio's loading dots are not needed;
    # after the answer, the chart offer is added inside the chat when a chart could help
    for event in (box.submit, send.click):
        event(respond, [box, chat, chat_id], [chat, box, chat_id], show_progress="hidden").then(
            chart_offer, [chat, chat_id], chat, show_progress="hidden").then(
            update_usage, [chat_id, visit_chats], [usage, visit_chats], show_progress="hidden")
    chat.option_select(show_chart, [chat, chat_id], chat, show_progress="hidden")
    clear.click(new_chat, None, [chat, box, chat_id])

# the link preview (e.g. on LinkedIn): Gradio's page names itself "Gradio" with Gradio's picture, read by sites
# that don't run JavaScript, so the page is changed before it is sent: our title, description and picture
PREVIEW_TITLE = "Financial Assistant"
PREVIEW_TEXT = "Ask questions about US public companies, answered from their SEC filings."
PREVIEW_IMAGE = "https://raw.githubusercontent.com/ofoski/Financial-Analysis/main/financial_assistant/assets/preview.png"
GRADIO_IMAGE = "https://raw.githubusercontent.com/gradio-app/gradio/main/js/_website/src/lib/assets/img/header-image.jpg"


def preview_card(page):
    """The page with our preview title, description and picture instead of Gradio's."""
    return (page.replace(GRADIO_IMAGE, PREVIEW_IMAGE)
            .replace('property="og:image" content=""', f'property="og:image" content="{PREVIEW_IMAGE}"')
            .replace('name="twitter:image" content=""', f'name="twitter:image" content="{PREVIEW_IMAGE}"')
            .replace('content="Gradio"', f'content="{PREVIEW_TITLE}"')
            .replace("Click to try out the app!", PREVIEW_TEXT))


class PreviewCard:
    """Changes only the main page ("/") with preview_card; every other request (the chat, its updates,
    files) passes through untouched. A page it can't read (e.g. compressed) is sent unchanged."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/":
            await self.app(scope, receive, send)
            return
        start, parts = {}, []

        async def send_changed(message):
            if message["type"] == "http.response.start":
                start.update(message)
                return
            parts.append(message.get("body", b""))
            if message.get("more_body"):
                return
            page = b"".join(parts)
            if b"og:title" in page:
                page = preview_card(page.decode("utf-8")).encode("utf-8")
            headers = [(name, value) for name, value in start["headers"] if name.lower() != b"content-length"]
            await send({**start, "headers": headers + [(b"content-length", str(len(page)).encode())]})
            await send({"type": "http.response.body", "body": page})

        await self.app(scope, receive, send_changed)

if __name__ == "__main__":
    # on your computer a browser tab opens by itself; on a Hugging Face Space (SPACE_ID is set) the page is
    # served by Hugging Face, so no tab is opened
    # ssr_mode=False: no server-side rendering helper, whose shutdown printed harmless
    # "Exception ignored ... Invalid file descriptor" lines in the Space's logs
    demo.launch(theme=gr.themes.Default(primary_hue="slate", neutral_hue="slate"), css=CSS,
                inbrowser=not os.environ.get("SPACE_ID"), ssr_mode=False,
                app_kwargs={"middleware": [Middleware(PreviewCard)]})
