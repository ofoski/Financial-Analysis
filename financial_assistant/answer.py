"""Step 5 of the financial assistant: the model writes the reply from the
results of steps 1 to 4. It doesn't calculate anything: every number it needs
(values and calculation results) is already in the results.

format_results: turns the results into plain text lines for the prompt, in the
    user's words: the company as the user wrote it (legal name in brackets),
    the year as asked (report date in brackets), and plain reasons when
    something is missing.
answer: asks the model for the reply.
"""
from wording import company_name, long_date, plain_period, variable_text

ANSWER_PROMPT = """Answer the user's question using only the results below. Don't calculate anything yourself: every number you need is in the results.

Rules:
- Answer in a natural, conversational way. Refer to each company by its legal name and ticker exactly as shown in the results, for example "Alphabet Inc. (GOOGL)", even if the question spells the name differently.
- Refer to each period the same way the question does (for example "2024", "FY 2024" or "Q3 2024"), and add its date in brackets only the first time the period is mentioned, for example "(fiscal year ended May 31, 2025)".
- Write numbers in a readable way, for example $11.5 billion or $4.2 million. Show ratios that are percentages (like a margin) as a percentage.
- Every result was calculated because the question needs it: include each one in the answer.
- A result that compares two periods (a growth or change) is the change from the earlier period to the later one: mention it with the later period and name both, for example "a decrease of 8.7% from 2022 to 2023". Never describe it as a change compared to a period the results don't include.
- When the answer has several periods or companies, put each on its own line in a short list, with its changes on the same line.
- If something isn't available, say so with the reason shown.
- If a company has several share classes, give the total and the classes.
- If a result isn't meaningful (for example a P/E ratio with negative earnings), say so.
- Keep the answer short and direct.

Question: {question}

Results:
{results}

Answer:"""

def number(value):
    """A number as text: 11500000000 -> '11,500,000,000', 0.1304 -> '0.1304'."""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.4g}"


def period_text(period, report_date=None):
    """'FY 2025' -> '2025 (fiscal year ended May 31, 2025)', 'Q3 2024' -> 'Q3 2024 (quarter ended ...)'."""
    text = plain_period(period)
    if report_date:
        kind = "fiscal year" if period.startswith("FY") else "quarter"
        text += f" ({kind} ended {long_date(report_date)})"
    return text


def company_text(legal_name, names, tickers=None):
    """The company by its legal name (the softer form, wording.company_name) and
    ticker: 'Alphabet Inc. (GOOGL)', also when the user wrote 'Google' or 'Googel'."""
    ticker = (tickers or {}).get(legal_name)
    if ticker:
        return f"{company_name(legal_name)} ({ticker})"
    return company_name(legal_name)


def format_results(values, calculations, problems, names=None, tickers=None):
    """The results as plain text lines.

    values: get_value results. calculations: calculator.calculate_all results
    (already written out, e.g. 'a decrease of 14.2%'). problems: what step 2 couldn't find,
    as dicts with company, period and the find_filing / find_company "message";
    no period means the company itself wasn't found; "item" means something the
    question asked for that isn't a supported financial value. Every "not found" message
    comes from the step that knows why.
    names: {legal company name: name the user wrote}. tickers: {legal company name: ticker}."""
    names = names or {}
    lines = []
    for v in values:
        text = (f"- {company_text(v['company'], names, tickers)}, {variable_text(v['variable'])}, "
                f"{period_text(v['period'], v.get('report_date'))}: ")
        if v["status"] == "found":
            text += number(v["value"])
            if v["variable"] == "Shares Outstanding":
                text += f" (as of {long_date(v['as_of'])})"
                if len(v["classes"]) > 1:
                    classes = ", ".join(f"{name.split(':')[-1].replace('Member', '')} {number(count)}"
                                        for name, count in v["classes"].items())
                    text += f", classes: {classes}"
            if v["variable"] == "Price":
                text += f" (closing price on {long_date(v['date'])})"
            if v.get("source"):
                text += f" (from the {v['source']} report, since this period has no report of its own)"
        else:
            text += v.get("message", "this value isn't found in the company's report")
        lines.append(text)
    for c in calculations:
        lines.append(f"- {c['formula']} = {c.get('text') or c.get('message')}")
    for p in problems:
        if p.get("item"):
            # something the question asked for that isn't a supported financial value (from step 1)
            lines.append(f"- {p['item']}: {p['message']}")
            continue
        if not p.get("period"):
            lines.append(f"- {p['company']}: {p['message']}")
            continue
        lines.append(f"- {company_text(p['company'], names, tickers)}, {period_text(p['period'])}: {p['message']}")
    return "\n".join(lines)


def answer(model, question, values, calculations, problems, names=None, tickers=None):
    """The model's reply to the question, written from the results.
    tickers: {legal company name: ticker}, so each company is named 'Alphabet Inc. (GOOGL)'."""
    results = format_results(values, calculations, problems, names, tickers)
    prompt = ANSWER_PROMPT.format(question=question, results=results)
    return model.invoke(prompt).content.strip()
