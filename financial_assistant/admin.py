"""The admin view: a private page that runs only on your computer, never on the Space.

It shows the Hugging Face credit left (read live from Hugging Face, monitoring.remaining_credit)
and the token use of every question the app saved in the monitoring database, which it downloads
from the private bucket each time you press Refresh: KPI tiles and a table of every question.

Needs two settings on your computer: HF_TOKEN (with "Read billing usage" and read access to the
bucket) and MONITORING_BUCKET (the bucket's name).
Run: python admin.py, then open the address it prints (only reachable from this computer).
"""
import os
import sqlite3
import tempfile
import time
from pathlib import Path

import gradio as gr
from huggingface_hub import HfApi

from monitoring import remaining_credit

BUCKET = os.environ.get("MONITORING_BUCKET")
TABLE_COLUMNS = ["Asked at", "Status", "Input tokens", "Output tokens", "Total tokens", "Seconds"]
CSS = """
.tile { border: 1px solid #e3e3e3; border-radius: 8px; padding: 12px 16px; }
.tile p { margin: 0; color: #666666; font-size: 13px; }
.tile h2 { margin: 4px 0 0 0; font-size: 26px; }
"""


def download_database():
    """Downloads the monitoring database from the bucket to a temporary file and returns its path."""
    path = Path(tempfile.mkdtemp()) / "monitoring.sqlite"
    HfApi(token=os.environ.get("HF_TOKEN", "").strip()).download_bucket_files(
        BUCKET, [("monitoring.sqlite", path)], raise_on_missing_files=True)
    return path


def read_questions(path):
    """Every question, oldest first: (asked at, status, input tokens, output tokens, total tokens, seconds)."""
    with sqlite3.connect(path) as connection:
        rows = connection.execute(
            "SELECT asked_at, status, total_input_tokens, total_output_tokens, total_seconds FROM questions ORDER BY id"
        ).fetchall()
    return [(asked, status, tokens_in or 0, tokens_out or 0, (tokens_in or 0) + (tokens_out or 0), seconds)
            for asked, status, tokens_in, tokens_out, seconds in rows]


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
    if not BUCKET:
        empty = tile("Problem", "Set MONITORING_BUCKET on this computer first")
        return empty, "", "", "", "", "", []
    try:
        questions = read_questions(download_database())
    except Exception as error:  # noqa: BLE001
        return tile("Problem", f"Couldn't download the database: {error}"), "", "", "", "", "", []
    newest_first = list(reversed(questions))
    return (*tiles(questions), newest_first)


with gr.Blocks(title="Financial Assistant: admin") as page:
    gr.Markdown("## Financial Assistant: admin")
    with gr.Row():
        credit_tile, tokens_tile, count_tile = gr.HTML(), gr.HTML(), gr.HTML()
    with gr.Row():
        average_tile, time_tile, not_answered_tile = gr.HTML(), gr.HTML(), gr.HTML()
    refresh_button = gr.Button("Refresh")
    table = gr.Dataframe(headers=TABLE_COLUMNS, label="Every question (newest first)", interactive=False)
    outputs = [credit_tile, tokens_tile, count_tile, average_tile, time_tile, not_answered_tile, table]
    refresh_button.click(refresh, None, outputs)
    page.load(refresh, None, outputs)

if __name__ == "__main__":
    # 127.0.0.1: only this computer can open the page
    page.launch(server_name="127.0.0.1", server_port=7861, inbrowser=True, css=CSS)
