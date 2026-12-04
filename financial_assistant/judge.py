"""The judge: a separate LLM that checks the workflow's answer before it is shown.

It gets the question, the values the workflow took from the report (with their XBRL tags), the
formulas it used and its draft answer, and says whether they correctly answer the question (pass)
or not (fail), with the reason. It judges the method only, not the arithmetic (the calculate step
does that exactly). The graph uses the verdict: pass shows the workflow's answer, fail hands the
question to the fallback agent.

The judge has its own model setting (JUDGE_MODEL), so it can use a different model than the
workflow without changing anything else.
"""
import json

from extractor import huggingface_model

JUDGE_MODEL = "google/gemma-4-31B-it:deepinfra"

PROMPT = """You are a financial analyst checking an answer to a question about a company's SEC report before
it reaches the client: the values taken from the report and their XBRL tags, the metrics calculated
from them, such as valuation metrics, and the final answer. The accuracy of the answer is important.
Today's date: {today}. Reports for periods that ended before today can exist.

Question: {question}

The values taken from the report (company, variable, period: value, XBRL tag):
{values}

The formulas used (or none):
{formulas}

The answer:
{answer}

Using your own knowledge of finance, decide whether the values, formulas and answer correctly
answer the question. Judge the method only, not the arithmetic.

Reply with JSON only: {{"verdict": "pass" or "fail", "reason": "one sentence"}}"""


# added for the agent's answers only, before "Using your own knowledge": what the agent could read,
# so the judge can tell when it says data "wasn't available" although its tools give it
AGENT_DATA = """The analyst could read every line of the company's income statement, balance sheet and
cash flow statement, for any fiscal year, plus the share price and shares outstanding."""


def judge_model():
    """The judge's chat model."""
    return huggingface_model(JUDGE_MODEL)


def value_text(value):
    """A value and its XBRL tag for the judge; a value that wasn't found shows its status and the
    reason the workflow gave (e.g. the format layer's 'this doesn't apply to this type of company')."""
    if value.get("status", "found") != "found":
        rule = f" FASB rule: {value['rule']}" if value.get("rule") else ""
        return f"{value['status']} ({value.get('message') or 'no reason given'}.{rule})"
    return f"{value.get('value')}, {', '.join(value.get('tags') or []) or 'no tag'}"


def judge(model, question, values, calculations, answer, today, data_note=""):
    """{"verdict": "pass" or "fail", "reason": text} for the workflow's answer to this question.
    values: the values step's results; calculations: the calculate step's results; answer: the draft answer;
    today: today's date, so the judge knows which periods have reports;
    data_note: what data the answer's author could read (AGENT_DATA for the agent), or nothing."""
    value_lines = "\n".join(f"- {v.get('company')}, {v.get('variable')}, {v.get('period')}: {value_text(v)}"
                            for v in values) or "- none"
    formula_lines = "\n".join(f"- {c['formula']}" for c in calculations) or "- none"
    prompt = PROMPT.format(question=question, values=value_lines, formulas=formula_lines, answer=answer, today=today)
    if data_note:
        prompt = prompt.replace("\n\nUsing your own knowledge", f"\n\n{data_note}\n\nUsing your own knowledge")
    reply = model.invoke(prompt)
    text = reply.content.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    try:
        result = json.loads(text)
    except json.JSONDecodeError:
        return {"verdict": "fail", "reason": "the judge's reply couldn't be read"}
    verdict = "pass" if result.get("verdict") == "pass" else "fail"
    return {"verdict": verdict, "reason": result.get("reason", "")}
