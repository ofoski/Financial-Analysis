"""Checked before step 3 (get values): which of the asked variables apply to
the company's type. Banks, brokers, insurers and investment companies have no
cost of revenue, gross profit, operating income or current assets and
liabilities (the FASB US GAAP taxonomy statement templates,
xbrl.fasb.org/us-gaap/2024/stm/).

The model gets the rules, the company's industry (SEC's SIC description) and
its income statement lines, and decides. The lines show what the company
actually does when the industry name is misleading (Euronet, a payments
company, is listed as "Functions Related To Depository Banking") or missing.
Variables that don't apply aren't searched for in step 3; they get a plain
message for the user instead, e.g. "this doesn't apply to this type of company (bank)".
"""
from typing import Literal

from pydantic import BaseModel, Field

import cache
from monitoring import note_cache_hit
from errors import ask_for

from structure import industry, structured_list
from values import get_candidates

FORMAT_VARIABLES = ["Cost of Revenue", "Gross Profit", "Operating Income", "Total Current Assets",
                    "Total Current Liabilities"]

FORMAT_PROMPT = """Here is information about a company that files reports with the SEC.

Rules from the FASB US GAAP financial reporting taxonomy, which defines the statement formats companies use:
- Commercial and industrial companies: the income statement can have cost of revenue, gross profit and operating income. The balance sheet has total current assets and total current liabilities.
- Real estate companies, including REITs: the income statement can have cost of revenue, gross profit and operating income. The balance sheet may or may not split assets and liabilities into current and non-current.
- Banks and savings institutions: the income statement is built from interest income, interest expense, noninterest income and noninterest expense. It has no cost of revenue, gross profit or operating income. The balance sheet has no total current assets or total current liabilities.
- Broker-dealers: revenue comes from commissions, fees, trading and interest. The income statement has no cost of revenue, gross profit or operating income. The balance sheet has no total current assets or total current liabilities.
- Insurance companies: revenue comes from premiums and investment income. The income statement has no cost of revenue, gross profit or operating income. The balance sheet has no total current assets or total current liabilities.
- Investment companies, including business development companies (BDCs): income comes from investments and leads to net investment income. The income statement has no cost of revenue, gross profit or operating income. The balance sheet has no total current assets or total current liabilities.

Company industry: {industry}
{statement_lines}

Which of these formats does the company use: commercial and industrial, real estate, bank, broker-dealer, insurance, or investment company? Decide from the industry and the statement lines. If they don't agree, the statement lines show what the company actually does.
Then, following the rules above, say whether each of these lines is part of that format: cost of revenue, gross profit, operating income, total current assets, total current liabilities. Answer this from the rules for that format, not from which lines you see in the statement.

Answer with JSON only:
{{"format": "...", "cost of revenue": "yes or no", "gross profit": "yes or no", "operating income": "yes or no", "total current assets": "yes or no", "total current liabilities": "yes or no"}}"""


class Format(BaseModel):
    """The answer to FORMAT_PROMPT; the names with spaces are the prompt's own."""
    format: str
    cost_of_revenue: Literal["yes", "no"] = Field(alias="cost of revenue")
    gross_profit: Literal["yes", "no"] = Field(alias="gross profit")
    operating_income: Literal["yes", "no"] = Field(alias="operating income")
    total_current_assets: Literal["yes", "no"] = Field(alias="total current assets")
    total_current_liabilities: Literal["yes", "no"] = Field(alias="total current liabilities")


def statement_lines(company, filing):
    """The income statement lines as step 3 shows them, without the industry line."""
    candidates = get_candidates(company, filing, "income_statement")
    if not candidates:
        return ""
    text = structured_list(list(candidates), company["cik"], filing["filing_id"])
    lines = [line for line in text.splitlines() if not line.startswith("Company industry:")]
    return "Income statement lines:\n" + "\n".join(lines).strip()


def not_applicable(model, company, filing, variables):
    """Which of the asked variables don't apply to this company's type:
    {variable: format}, e.g. {"Cost of Revenue": "bank"}. Asks the model only
    when one of the asked variables is in FORMAT_VARIABLES. If the answer
    can't be read, nothing is marked, so step 3 searches as before."""
    asked = [v for v in variables if v in FORMAT_VARIABLES]
    if not asked:
        return {}
    key = f"format:{filing['filing_id']}:{cache.PROMPT_VERSION}"
    saved = cache.get(key)
    if saved is None:
        saved = cache.put(key, ask_format(model, company, filing))
    else:
        note_cache_hit()   # monitoring: this step reused a saved result
    return {v: saved["format"] for v in asked if v in saved["not_part"]}


def ask_format(model, company, filing):
    """The model's answer for all five lines: {"format", "not_part": [variables]}.
    An answer that can't be read marks nothing."""
    sec_industry = industry(company["cik"])
    lines = statement_lines(company, filing)
    prompt = FORMAT_PROMPT.format(industry=sec_industry or "not listed", statement_lines=lines)
    try:
        answer = ask_for(model, prompt, Format).model_dump(by_alias=True)
    except ValueError:
        return {"format": "", "not_part": []}
    kind = str(answer.get("format", "")).strip()
    return {"format": kind,
            "not_part": [v for v in FORMAT_VARIABLES if str(answer.get(v.lower(), "yes")).strip().lower() == "no"]}


def format_rule(kind):
    """The FASB rule from FORMAT_PROMPT for a format, e.g. the "Banks and savings institutions: ..." line
    for "bank", so other steps (the judge) can see why a line doesn't apply. Empty if none matches."""
    word = str(kind).strip().lower()[:5]
    rules = [line[2:] for line in FORMAT_PROMPT.splitlines() if line.startswith("- ")]
    return next((rule for rule in rules if word and word in rule.lower()[:40]), "")


def not_applicable_result(company, filing, variable, kind):
    """The result for a variable that doesn't apply, in the same shape as get_value's."""
    return {"company": company["name"], "period": f"{filing['period']} {filing['year']}",
            "report_date": filing["report_date"], "variable": variable, "value": None,
            "status": "not_applicable", "message": f"this doesn't apply to this type of company ({kind})",
            "rule": format_rule(kind)}
