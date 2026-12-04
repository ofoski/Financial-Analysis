"""Step 3 of the financial assistant: gets a variable's value from the filing
that resolver.find_filing found.

For one company, filing and variable:
  1. build the candidate list (tag names and their values) for the statement
     the variable is on, using the existing xbrl_pipeline code. It is handed
     the one filing directly, so it doesn't search SEC's filing list again.
  2. ask the model which tag(s) match, with the structured prompt in tag_prompt.py:
     the candidate list with the company's industry, each tag's plain English
     name and which lines add up to which total (structure.py)
  3. add up the value(s) of the chosen tag(s)

The candidate list is kept for each filing and statement, so asking for
several variables from the same statement only downloads it once.
"""
import sys
from pathlib import Path

from pydantic import BaseModel

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT / "xbrl_pipeline"))
from collect_statement_xbrl import collect_statement_candidates  # noqa: E402
from xbrl_method import (  # noqa: E402
    _fact_value, _soup_cache, build_context_map, fetch_xbrl_soup, find_annual_period, find_cumulative_period,
    find_quarter_period,
)

import cache  # noqa: E402
from monitoring import note_cache_hit  # noqa: E402
from errors import ask_for  # noqa: E402
from structure import structured_list  # noqa: E402
from tag_prompt import STATEMENT_BY_VARIABLE, make_structured_tag_prompt  # noqa: E402

_candidates = {}  # (filing ID, column date, statement) -> {tag name: value}

# written before each company name in the tag step's list. Gemma 4 31B (the app's model): nothing, its
# original prompt (97.99% on the 1,440 test; with 'simple name = ' it got Acadia's operating income wrong).
# With Gemma 4 26B (Cloudflare) use "simple name = ": it stopped 26B from answering with a label such as
# "Total assets" instead of a tag (Total Assets cases 89 -> 94 of 96, 2026-11-23).
NAME_PREFIX = ""


def forget_reports():
    """Drops the parsed reports from memory once a question's values are read. Only the small
    results are needed later, and they are saved in the cache (cache.py)."""
    _soup_cache.clear()


def get_candidates(company, filing, statement):
    """The statement's candidate list from the filing: {tag name: value}.

    The report date picks the right column (this year, not the comparison
    year). A 10-K uses the full-year period; a 10-Q uses the quarter for the
    income statement and the year-to-date period for the cash flow statement,
    the same way the existing pipeline does."""
    key = (filing["filing_id"], filing["report_date"], statement)
    if key in _candidates:
        return _candidates[key]
    saved = cache.get(f"candidates:{filing['filing_id']}:{filing['report_date']}:{statement}")
    if saved is not None:
        _candidates[key] = saved
        return saved

    def this_filing(cik_int):
        # hands the pipeline the one filing find_filing found
        return [(filing["filing_id"].replace("-", ""), filing["report_date"], filing["document"])]

    if filing["period"] == "FY":
        income_period, cash_flow_period = find_annual_period, find_annual_period
    else:
        income_period, cash_flow_period = find_quarter_period, find_cumulative_period

    rows = collect_statement_candidates(
        company["ticker"], int(company["cik"]), this_filing, income_period, cash_flow_period,
        period_ends={filing["report_date"]}, statements={statement}, raise_on_error=True,
    )
    candidates = dict(rows[0][statement]) if rows else {}
    candidates = own_lines(company, filing, candidates)
    _candidates[key] = candidates
    if candidates:
        cache.put(f"candidates:{filing['filing_id']}:{filing['report_date']}:{statement}", candidates)
    return candidates


SUBSIDIARY_AXES = ("dei:LegalEntityAxis", "srt:ConsolidatedEntitiesAxis")
SEGMENT_AXES = ("us-gaap:StatementBusinessSegmentsAxis", "srt:ConsolidationItemsAxis")


def own_lines(company, filing, candidates):
    """The candidate lines that belong to the company itself. Removes the lines
    whose number the filing marks as a subsidiary's or a segment's, and keeps
    product splits (e.g. 'Cost of sales (Electricity)').

    Real example, Duke Energy's 2024 10-K: it holds Duke's own income statement
    and those of 7 subsidiaries, so 'CostOfGoodsAndServicesSold' appears 30 times
    ('(DukeEnergyFlorida)', '(DukeEnergyCarolinas)', segment versions...).
    Only '(Electricity)' $9,206M and '(NaturalGasReserves)' $565M are Duke's own."""
    if not any(" (" in name for name in candidates):
        return candidates
    soup = fetch_xbrl_soup(int(company["cik"]), filing["filing_id"].replace("-", ""), filing["document"])
    contexts = build_context_map(soup)
    # the kind of note on each one-note line: (tag, member) -> {axes}, e.g.
    # ("CostOfGoodsAndServicesSold", "DukeEnergyFlorida") -> {"dei:LegalEntityAxis"}
    notes = {}
    for fact in soup.find_all("ix:nonfraction"):
        context = contexts.get(fact.get("contextref"))
        if not context or len(context["dimensions"]) != 1:
            continue
        axis, member = next(iter(context["dimensions"].items()))
        tag = fact.get("name", "").split(":", 1)[-1]
        notes.setdefault((tag, member.split(":", 1)[-1].removesuffix("Member")), set()).add(axis)

    drop = SUBSIDIARY_AXES + SEGMENT_AXES
    kept = {}
    for name, value in candidates.items():
        if " (" in name:
            tag, member = name.split(" (", 1)
            member = member[:-1]
            if member.startswith("{"):   # several notes at once: the axes are in the text
                if any(axis in member for axis in drop):
                    continue
            elif notes.get((tag, member)) and notes[(tag, member)] <= set(drop):
                continue
        kept[name] = value
    return kept


class Tags(BaseModel):
    """The answer to the tag prompt: {"tags": ["+ Revenues", "- CostOfRevenue"]}."""
    tags: list[str]


def read_tags(model, prompt):
    """The tags the model chose, or [] if no answer in the Tags shape came back."""
    try:
        return ask_for(model, prompt, Tags).tags
    except ValueError:
        return []


def add_up(tags, candidates):
    """The value of the chosen tag(s). '+ A' adds, '- B' subtracts, no prefix adds.
    Returns None if nothing was chosen or a tag isn't in the candidate list."""
    if not tags:
        return None
    total = 0.0
    for chosen in tags:
        sign = -1 if chosen.startswith("- ") else 1
        tag = chosen[2:] if chosen.startswith(("+ ", "- ")) else chosen
        if tag not in candidates:
            return None
        total += sign * candidates[tag]
    return total


NOT_COMMON_STOCK = ("preferred", "note", "debenture", "warrant")


def get_shares(company, filing):
    """The number of shares from the filing's cover page
    (dei:EntityCommonStockSharesOutstanding), code only, no model.

    1. numbers for subsidiaries are skipped
    2. a number with no label is the total
    3. otherwise every share class is added, except entries that aren't
       common stock (preferred, notes, debentures, warrants)

    The count is "as of" a date shortly before the filing was made, not the
    report date, so that date is returned too."""
    soup = fetch_xbrl_soup(int(company["cik"]), filing["filing_id"].replace("-", ""), filing["document"])
    contexts = build_context_map(soup)

    total = None
    classes = {}
    as_of = None
    for fact in soup.find_all("ix:nonfraction", attrs={"name": "dei:EntityCommonStockSharesOutstanding"}):
        context = contexts.get(fact.get("contextref"))
        value = _fact_value(fact)
        if context is None or value is None:
            continue
        labels = context["dimensions"]
        if any(axis in labels for axis in SUBSIDIARY_AXES):
            continue
        as_of = context["end"]
        if not labels:
            total = value
            continue
        name = next(iter(labels.values()))
        if any(word in name.lower() for word in NOT_COMMON_STOCK):
            continue
        classes[name] = value

    result = {"company": company["name"], "period": f"{filing['period']} {filing['year']}",
              "report_date": filing["report_date"], "variable": "Shares Outstanding", "as_of": as_of,
              "classes": classes}
    if total is not None:
        result["value"] = total
    elif classes:
        result["value"] = sum(classes.values())
    else:
        result["value"] = None
    result["status"] = "found" if result["value"] is not None else "not_found"
    if result["value"] is None:
        result["message"] = "the share count isn't found in the company's report"
    return result


def get_price(company, filing):
    """The stock's closing price on the filing's report date (the end of the
    fiscal year or quarter), from yfinance. If the market was closed that day,
    the last trading day before it is used.

    yfinance rewrites past prices for later stock splits (after NVIDIA's 10-for-1
    split in June 2024, its January 2023 price shows as $20.36 instead of $203.65),
    but the report's shares and EPS are on the share basis of the day it was filed.
    So the price is multiplied back by every split after the filing date, from
    yfinance's own split list (the one it used to rewrite the prices)."""
    import datetime
    import yfinance
    from resolver import filing_date

    end = datetime.date.fromisoformat(filing["report_date"])
    start = end - datetime.timedelta(days=10)
    stock = yfinance.Ticker(company["ticker"])
    history = stock.history(start=start.isoformat(), end=(end + datetime.timedelta(days=1)).isoformat(),
                            auto_adjust=False)
    result = {"company": company["name"], "period": f"{filing['period']} {filing['year']}",
              "report_date": filing["report_date"], "variable": "Price"}
    if history.empty:
        result.update(value=None, status="not_found", message="no share price was found for this date")
        return result
    trading_day = history.index[-1].date()
    filed = filing_date(company["cik"], filing["filing_id"])
    basis_day = datetime.date.fromisoformat(filed) if filed else trading_day
    factor = 1.0
    for day, ratio in stock.splits.items():
        if day.date() > basis_day:
            factor *= float(ratio)
    result.update(value=round(float(history["Close"].iloc[-1]) * factor, 4), date=trading_day.isoformat(),
                  split_factor=factor, status="found")
    return result


def add_signs(text, candidates):
    """Adds the sign of each line's amount at the end of its line, '| sign: +'
    or '| sign: -'. The model never sees the amounts, only whether each is
    positive or negative. Without it, a "net" line like Acadia's
    InterestIncomeExpenseNet (an expense recorded as -82.1M) can't be told
    apart from income, and the model picked a total that still contained
    interest in 2 of 5 runs; with the sign, 5 of 5 were right."""
    lines = []
    for line in text.splitlines():
        tag = line.strip().lstrip("+- ").split(" | ")[0]
        if tag in candidates and candidates[tag] is not None:
            lines.append(f"{line} | sign: {'-' if candidates[tag] < 0 else '+'}")
        else:
            lines.append(line)
    return "\n".join(lines)


def get_value(model, company, filing, variable):
    """Gets one variable's value. company comes from find_company, filing from
    find_filing. Returns a dict with status 'found', 'no_statement' (the
    statement couldn't be read from the filing) or 'not_found' (the model
    found no matching tag); anything not found also has a plain "message" for
    the user. Lines that don't apply to the company's type are checked before
    this step (formats.py). Shares Outstanding comes from the cover page, without the model.
    Results are saved in the cache (cache.py) under the filing, variable and prompt version."""
    key = f"value:{filing['filing_id']}:{filing['report_date']}:{variable}:{cache.PROMPT_VERSION}"
    saved = cache.get(key)
    if saved is not None:
        note_cache_hit()   # monitoring: this value reused a saved result
        return saved
    result = find_value(model, company, filing, variable)
    if result.get("status") in ("found", "not_found"):
        # a statement that couldn't be read may be a passing SEC problem, so it isn't saved
        cache.put(key, result)
    return result


def find_value(model, company, filing, variable):
    """get_value without the cache."""
    result = find_value_in_report(model, company, filing, variable)
    if filing.get("source"):
        # the period has no report of its own; the value is from the next year's comparison column
        result["source"] = filing["source"]
    return result


def find_value_in_report(model, company, filing, variable):
    """find_value without the note on which report the value came from."""
    if filing.get("source") and (variable == "Shares Outstanding" or
                                 (filing["period"] != "FY" and STATEMENT_BY_VARIABLE.get(variable) == "balance_sheet")):
        # the cover page only counts today's shares, and a 10-Q compares its balance sheet to the year end
        return {"company": company["name"], "period": f"{filing['period']} {filing['year']}",
                "report_date": filing["report_date"], "variable": variable, "value": None, "status": "not_found",
                "message": "this period has no report of its own, and the next year's report doesn't show this value for it"}
    if variable == "Shares Outstanding":
        return get_shares(company, filing)
    if variable == "Price":
        return get_price(company, filing)
    statement = STATEMENT_BY_VARIABLE[variable]
    candidates = get_candidates(company, filing, statement)
    result = {"company": company["name"], "period": f"{filing['period']} {filing['year']}",
              "report_date": filing["report_date"], "variable": variable}
    if not candidates:
        result["status"] = "no_statement"
        result["message"] = "this value isn't found in the company's report"
        return result

    # the candidate list with the industry, plain English names and grouping (structure.py),
    # and the sign of each line's amount
    text = add_signs(structured_list(list(candidates), company["cik"], filing["filing_id"],
                                     name_prefix=NAME_PREFIX), candidates)
    tags = read_tags(model, make_structured_tag_prompt(text, variable))
    value = add_up(tags, candidates)
    result["tags"] = tags
    result["value"] = value
    result["status"] = "found" if value is not None else "not_found"
    if value is None:
        if variable == "Total Debt" and tags == []:
            # the tag prompt returns [] for debt when no debt is reported at all
            result["message"] = "no debt reported"
        else:
            result["message"] = "this value isn't found in the company's report"
    return result
