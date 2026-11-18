"""The chat interface of the financial assistant (Gradio).

A thin layer over graph.py: each message runs through the same graph as
graph.ask(), one step at a time, so the chat can show which step is running.
Each browser tab is its own conversation (its own chat ID), so follow-up
questions ("and 2023?") work inside it, and "New chat" starts a new one.

Under each answer, a closed "Details" section shows each value with its
period, the tags it came from and a link to the report on SEC, and the time
of each step. Charts (charts.py) are made only when the user asks for one; otherwise, when
there are values to compare, a message after the answer asks "Would you like to see this as
a chart?" with a "Yes, show chart" option.

Run: python app.py, then open the address it prints. By default it uses Gemma 4 31B on
Hugging Face (needs HF_TOKEN), with NVIDIA as backup (needs NVIDIA_API_KEY). To use
another model:  python app.py --provider ollama --model <model name> --no-backup
"""
import argparse
from datetime import date

import gradio as gr

from errors import MESSAGES, error_kind, log_error
from extractor import BACKUP_MODEL, MAIN_MODEL, app_model
from charts import chart_plans, chart_values, figures
from graph import CHART_QUESTION, build_graph, new_chat_id, saved
from wording import company_name, long_date, money



def choose_models():
    """The models chosen when starting the app; without options, MAIN_MODEL and BACKUP_MODEL."""
    parser = argparse.ArgumentParser(description="The financial assistant chat.")
    parser.add_argument("--provider", default=MAIN_MODEL[0], help="huggingface, nvidia or ollama")
    parser.add_argument("--model", default=MAIN_MODEL[1])
    parser.add_argument("--backup-provider", default=BACKUP_MODEL[0])
    parser.add_argument("--backup-model", default=BACKUP_MODEL[1])
    parser.add_argument("--no-backup", action="store_true", help="use only the main model")
    args, _ = parser.parse_known_args()
    backup = None if args.no_backup else (args.backup_provider, args.backup_model)
    return (args.provider, args.model), backup


MODEL = app_model(*choose_models())
GRAPH = build_graph(MODEL)

# what the chat shows while the step after each finished step runs
NEXT_STEP = {
    "rewrite": "Reading the question…",
    "extract": "Finding the companies and their reports…",
    "resolve": "Checking which values apply to each company…",
    "format_layer": "Reading the values from the reports…",
    "values": "Calculating…",
    "calculate": "Writing the answer…",
}
# the step that runs after each finished step, to name the step that failed in the log
FOLLOWING = {"rewrite": "extract", "extract": "resolve", "resolve": "format_layer", "format_layer": "values",
             "values": "calculate", "calculate": "answer", "answer": "chart"}
STEP_NAMES = {"rewrite": "Understand the follow-up", "extract": "Read the question", "resolve": "Find companies and reports",
              "format_layer": "Check what applies", "values": "Read the values", "calculate": "Calculate",
              "answer": "Write the answer", "chart": "Plan the chart"}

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
    if value["value"] is None:
        return "—"
    if value["variable"] == "Shares Outstanding":
        return f"{value['value']:,.0f} shares"
    if value["variable"] in ("EPS Diluted", "Price"):
        return f"${value['value']:,.2f}"
    return money(value["value"])


def details(state):
    """The details under an answer, as Markdown: the values, the calculations and the time per step."""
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
    steps = ", ".join(f"{STEP_NAMES.get(name, name)} {seconds:.1f}s" for name, seconds in state.get("seconds", {}).items())
    total = sum(state.get("seconds", {}).values())
    text += f"\n\n**Time:** {total:.1f}s ({steps})"
    return text


def respond(message, chat, chat_id):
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
                return
            if step == "rewrite" and update["rewrite"].get("reply_only"):
                # the rewrite step replied to the user (no new answer needed, or the message isn't clear)
                chat[-1] = {"role": "assistant", "content": update["rewrite"]["answer"]}
                yield chat, "", chat_id
                return
            if step == "extract":
                chart_asked = update["extract"]["extraction"].get("chart") == "yes"
            if step in NEXT_STEP:
                chat[-1] = {"role": "assistant", "content": NEXT_STEP[step]}
                yield chat, "", chat_id
            elif step == "answer":
                # the answer is shown as soon as it's written; the chart step runs after it
                chat[-1] = {"role": "assistant", "content": update["answer"]["answer"]}
                if chart_asked and "values" in steps:
                    chat.append({"role": "assistant", "content": "Drawing the chart…"})
                yield chat, "", chat_id
    except Exception as error:  # noqa: BLE001
        # the full error goes to logs/errors.log; the user sees a short message for its kind
        kind = error_kind(error)
        failed_step = FOLLOWING.get(steps[-1], "answer") if steps else "rewrite"
        log_error(kind, error, message, failed_step, getattr(error, "tries", 1))
        chat[-1] = {"role": "assistant", "content": MESSAGES[kind]}
        yield chat, "", chat_id
        return

    state = GRAPH.get_state(config).values
    if chart_asked and "values" in steps:
        chat.pop()   # "Drawing the chart…"
        # each chart under the answer; a chart that can't be drawn is logged, and the answer stays
        try:
            for figure in figures(state):
                chat.append({"role": "assistant", "content": gr.Plot(figure)})
        except Exception as error:  # noqa: BLE001
            log_error(error_kind(error), error, message, "chart", 1)
    if "values" in steps and state.get("values"):
        chat.append({"role": "assistant", "content": details(state),
                     "metadata": {"title": "Details: values, sources and time", "status": "done"}})
    yield chat, "", chat_id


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
    """The chart messages for the last answer, made by the same chart step as a question that asks
    for a chart (charts.py), or a short note when no chart helps."""
    state = GRAPH.get_state({"configurable": {"thread_id": chat_id}}).values
    drawn = []
    try:
        named = chart_values(state["values"], state.get("calculations", []), state["extraction"]["metrics"])
        plans = saved("chart", [state["question"], named], lambda: chart_plans(MODEL, state["question"], named))
        drawn = figures({**state, "charts": plans, "chart_values": named})
    except Exception as error:  # noqa: BLE001
        log_error(error_kind(error), error, state.get("question", ""), "chart", getattr(error, "tries", 1))
    return ([{"role": "assistant", "content": gr.Plot(figure)} for figure in drawn] or
            [{"role": "assistant", "content": "A chart doesn't help for this answer."}])


def new_chat():
    """An empty chat with a new chat ID."""
    return [], "", new_chat_id()


with gr.Blocks(title="Financial Assistant", fill_height=True) as demo:
    gr.Markdown("## Financial Assistant\n"
                "Ask about US public companies' financial results. The values come from the companies' "
                "10-K and 10-Q reports on SEC.")
    chat_id = gr.State(new_chat_id)
    # the chat fills the window's height and scrolls inside, so the page itself never scrolls
    chat = gr.Chatbot(show_label=False, elem_id="chat", scale=1)
    with gr.Row():
        box = gr.Textbox(placeholder="For example: What was Apple's revenue in 2024?", show_label=False,
                         scale=8, autofocus=True)
        send = gr.Button("Send", variant="primary", scale=1)
        clear = gr.Button("New chat", scale=1)
    gr.Examples(EXAMPLES, inputs=box, label="Examples")

    # show_progress="hidden": the chat shows its own step messages, so Gradio's loading dots are not needed;
    # after the answer, the chart offer is added inside the chat when a chart could help
    for event in (box.submit, send.click):
        event(respond, [box, chat, chat_id], [chat, box, chat_id], show_progress="hidden").then(
            chart_offer, [chat, chat_id], chat, show_progress="hidden")
    chat.option_select(show_chart, [chat, chat_id], chat, show_progress="hidden")
    clear.click(new_chat, None, [chat, box, chat_id])

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Default(primary_hue="slate", neutral_hue="slate"), css=CSS, inbrowser=True)
