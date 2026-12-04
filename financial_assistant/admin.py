"""The admin view: a private page that runs only on your computer, never on the Space.

It shows the Hugging Face credit left (read live from Hugging Face, monitoring.remaining_credit)
and the token use of every question the app saved in the monitoring database, which it downloads
from the private bucket each time you press Refresh: KPI tiles and a table of every question.

Needs two settings on your computer: HF_TOKEN (with "Read billing usage" and read access to the
bucket) and MONITORING_BUCKET (the bucket's name). With ADMIN_DATABASE set to a local monitoring file
(e.g. logs/monitoring.sqlite, from running the app on this computer), it reads that file instead.
Run: python admin.py, then open the address it prints (only reachable from this computer).
"""
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import gradio as gr
import pandas as pd
from huggingface_hub import HfApi

from monitoring import remaining_credit

BUCKET = os.environ.get("MONITORING_BUCKET")
LOCAL_DATABASE = os.environ.get("ADMIN_DATABASE")   # optional: a local monitoring file instead of the bucket
TABLE_COLUMNS = ["ID", "Asked at", "Status", "Input tokens", "Output tokens", "Total tokens", "Seconds",
                 "Path", "Judge fails", "Agent tries", "Verified", "Error"]
# the judge and agent columns, empty for questions saved before they existed
JUDGE_COLUMNS = ["path", "judge_fails", "agent_tries", "verified"]
# the steps table's columns (one per step) and the details table's columns
STEP_NAMES = ["rewrite", "extract", "resolve", "format_layer", "values", "calculate", "answer", "judge", "agent"]
STEP_COLUMNS = ["Step", "Seconds", "Input tokens", "Output tokens", "Output"]
CSS = """
.tile { border: 1px solid #e3e3e3; border-radius: 8px; padding: 12px 16px; }
.tile p { margin: 0; color: #666666; font-size: 13px; }
.tile h2 { margin: 4px 0 0 0; font-size: 26px; }
/* Gradio sizes the table text with --input-text-size: 11 px values; the headers are set to 12 px below */
#questions-table, #steps-table { --input-text-size: 11px !important; }
/* the Output column is drawn as markdown (one part per line), which has its own text sizes */
#steps-table { --text-md: 11px !important; --text-sm: 11px !important; --text-lg: 11px !important; }
#steps-table .prose, #steps-table .prose * { font-size: 11px !important; line-height: 1.4 !important; }
#questions-table th, #questions-table th * { font-size: 12px !important; }
#questions-table td, #questions-table td * { font-size: 11px !important; }
#steps-table th, #steps-table th * { font-size: 12px !important; white-space: nowrap !important; }
#steps-table td, #steps-table td * { font-size: 11px !important; }
"""


def download_database():
    """Downloads the monitoring database from the bucket to a temporary file and returns its path."""
    path = Path(tempfile.mkdtemp()) / "monitoring.sqlite"
    HfApi(token=os.environ.get("HF_TOKEN", "").strip()).download_bucket_files(
        BUCKET, [("monitoring.sqlite", path)], raise_on_missing_files=True)
    return path


def read_questions(path):
    """Every question, oldest first: (asked at, status, input tokens, output tokens, total tokens, seconds,
    path, judge fails, agent tries, verified, error, id); the judge columns are empty in a database
    made before them."""
    with sqlite3.connect(path) as connection:
        existing = [row[1] for row in connection.execute("PRAGMA table_info(questions)")]
        judge = [column if column in existing else "NULL" for column in JUDGE_COLUMNS]
        rows = connection.execute(
            "SELECT asked_at, status, total_input_tokens, total_output_tokens, total_seconds, "  # noqa: S608
            f"{', '.join(judge)}, error, id FROM questions ORDER BY id").fetchall()
    return [(asked, status, tokens_in or 0, tokens_out or 0, (tokens_in or 0) + (tokens_out or 0), seconds,
             *["" if value is None else value for value in rest])
            for asked, status, tokens_in, tokens_out, seconds, *rest in rows]


def read_steps(path, question_id):
    """One question's steps, in order: (step, seconds, input tokens, output tokens, output), only the
    steps that ran."""
    with sqlite3.connect(path) as connection:
        existing = [row[1] for row in connection.execute("PRAGMA table_info(steps)")]
        steps = [step for step in STEP_NAMES if step in existing]
        rows = connection.execute(
            f"SELECT measure, {', '.join(chr(34) + step + chr(34) for step in steps)} FROM steps WHERE id = ?",  # noqa: S608
            (int(question_id),)).fetchall()
    measures = {measure: dict(zip(steps, values)) for measure, *values in rows}
    seconds = measures.get("seconds", {})
    return [(step, seconds.get(step), measures.get("input tokens", {}).get(step),
             measures.get("output tokens", {}).get(step), output_lines(measures.get("output", {}).get(step)))
            for step in steps if seconds.get(step) is not None]


def output_lines(output):
    """A step's output with each part on its own line: the parts are saved joined by " | " (each judge
    verdict, each agent tool call), so they're shown one per line here."""
    parts = [part.strip() for part in str(output or "").split(" | ")]
    # a header like "agent try 1:" in bold, so each try's lines are easy to tell apart
    return "<br>".join(f"**{part}**" if part.startswith("agent try") and part.endswith(":") else part
                       for part in parts)


def show_steps(path, question_id):
    """The details table for the question with this ID, from the database the page last read."""
    # with the column names, so the table keeps its headers
    rows = read_steps(path, question_id) if path and question_id else []
    return pd.DataFrame(rows, columns=STEP_COLUMNS)


def short_path(path):
    """A question's path as the table shows it: "workflow > agent" as "W > A"."""
    return str(path).replace("workflow", "W").replace("agent", "A")


def tile(label, value):
    """One KPI tile: a small label over a big number."""
    return f'<div class="tile"><p>{label}</p><h2>{value}</h2></div>'


def tiles(questions):
    """The 6 KPI tiles: credit left, and this month's tokens, questions, average tokens per question,
    average time per question and questions not answered (any status other than 'answered')."""
    credit = remaining_credit()
    this_month = [q for q in questions if q[0].startswith(time.strftime("%Y-%m"))]
    total = sum(q[4] for q in this_month)
    average = round(total / len(this_month)) if this_month else 0
    seconds = [q[5] for q in this_month if q[5] is not None]
    average_time = f"{sum(seconds) / len(seconds):.1f} s" if seconds else "-"
    not_answered = sum(1 for q in this_month if q[1] != "answered")
    return (tile("Remaining credit", f"${credit:.2f}" if credit is not None else "can't be read"),
            tile("Tokens this month", f"{total:,}"),
            tile("Questions this month", f"{len(this_month):,}"),
            tile("Average tokens per question", f"{average:,}"),
            tile("Average time per question", average_time),
            tile("Not answered this month", f"{not_answered:,}"))


def refresh():
    """Reads everything again: the credit from Hugging Face and the database from the bucket."""
    if not BUCKET and not LOCAL_DATABASE:
        empty = tile("Problem", "Set MONITORING_BUCKET on this computer first")
        return empty, "", "", "", "", "", [], None
    try:
        path = LOCAL_DATABASE or download_database()
        questions = read_questions(path)
    except Exception as error:  # noqa: BLE001
        return tile("Problem", f"Couldn't download the database: {error}"), "", "", "", "", "", [], None
    # the table shows "Asked at" short, month-day hour:minute (e.g. 12-03 22:07), so it takes less space
    # and the path short: "workflow > agent > agent" as "W > A > A"
    newest_first = [(question_id, asked[5:16], *rest[:5], short_path(rest[5]), *rest[6:], error or "")
                    for asked, *rest, error, question_id in reversed(questions)]
    return (*tiles(questions), pd.DataFrame(newest_first, columns=TABLE_COLUMNS), str(path))


with gr.Blocks(title="Financial Assistant: admin") as page:
    gr.Markdown("## Financial Assistant: admin")
    database = gr.State()   # the database file the page last read, for the details
    with gr.Tabs():
        with gr.Tab("Questions"):
            with gr.Row():
                credit_tile, tokens_tile, count_tile = gr.HTML(), gr.HTML(), gr.HTML()
            with gr.Row():
                average_tile, time_tile, not_answered_tile = gr.HTML(), gr.HTML(), gr.HTML()
            refresh_button = gr.Button("Refresh")
            table = gr.Dataframe(headers=TABLE_COLUMNS, label="Every question (newest first)", interactive=False,
                                 elem_id="questions-table")
            gr.Markdown("Path: W = workflow, A = agent (each A is one agent try)", elem_id="path-legend")
        with gr.Tab("Question details"):
            with gr.Row():
                question_id = gr.Number(label="Question ID (from the Questions tab)", precision=0)
                steps_button = gr.Button("Show steps")
            # fixed widths, so the number columns keep their headers on one line and Output gets the rest
            steps_table = gr.Dataframe(headers=STEP_COLUMNS, label="Its steps: time, tokens and output",
                                       interactive=False, wrap=True, elem_id="steps-table",
                                       datatype=["str", "number", "number", "number", "markdown"],
                                       column_widths=["110px", "80px", "100px", "110px", "auto"])
    outputs = [credit_tile, tokens_tile, count_tile, average_tile, time_tile, not_answered_tile, table, database]
    refresh_button.click(refresh, None, outputs)
    page.load(refresh, None, outputs)
    steps_button.click(show_steps, [database, question_id], steps_table)

if __name__ == "__main__":
    # 127.0.0.1: only this computer can open the page
    page.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True, css=CSS)
