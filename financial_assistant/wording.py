"""How companies, variables and periods are written for the models, in the
user's words. Used by step 4 (the names the formulas use) and step 5 (the
results the answer is written from), so both use the same wording.

names: {legal company name from SEC: the name the user wrote}, e.g.
    {"Alphabet Inc.": "Google"}. Without it, the legal name is used.
"""
import datetime
import re

import resolver

VARIABLE_TEXT = {"EPS Diluted": "diluted EPS", "Shares Outstanding": "shares outstanding", "Price": "share price"}


_display_names = {}  # SEC name -> the softer name from the company list


def company_name(legal_name, names=None):
    """The company by its legal name, never the user's spelling, so a typo
    ('Googel') or a nickname ('Google') doesn't reach the answer. The softer
    name from the company list is used, without state tags:
    'HERON THERAPEUTICS, INC. /DE/' -> 'Heron Therapeutics, Inc.'.
    names is kept so the callers don't change."""
    if not _display_names:
        for entry in resolver.load_companies().values():
            _display_names[entry["name"]] = entry["display_name"]
    name = _display_names.get(legal_name, legal_name)
    return re.sub(r"\s*/\s*[A-Za-z]*/?\s*$", "", name).strip()


def variable_text(variable):
    """'Net Income' -> 'net income', 'EPS Diluted' -> 'diluted EPS'."""
    return VARIABLE_TEXT.get(variable, variable.lower())


def plain_period(period):
    """'FY 2024' -> '2024', 'Q3 2024' -> 'Q3 2024'."""
    name, year = period.split()
    return year if name == "FY" else f"{name} {year}"


def money(value):
    """5,000,000 -> '$5.00 million', -1,559,000 -> '-$1.56 million', 1.4 -> '$1.40'."""
    sign = "-" if value < 0 else ""
    size = abs(value)
    for limit, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if size >= limit:
            return f"{sign}${size / limit:.2f} {word}"
    if size >= 1000:
        return f"{sign}${size:,.0f}"
    return f"{sign}${size:.2f}"


def format_result(value, kind):
    """A calculation result written out by its type:
    change -0.1415 -> 'a decrease of 14.1%', percent 0.4559 -> '45.6%',
    ratio -9.2857 -> '-9.29', amount 2890587279 -> '$2.89 billion'."""
    if kind == "change":
        if value < 0:
            return f"a decrease of {abs(value) * 100:.1f}%"
        if value > 0:
            return f"an increase of {value * 100:.1f}%"
        return "no change"
    if kind == "percent":
        return f"{value * 100:.1f}%"
    if kind == "ratio":
        return f"{value:.2f}"
    return money(value)


def long_date(text):
    """'2025-05-31' -> 'May 31, 2025'."""
    day = datetime.date.fromisoformat(text)
    return f"{day:%B} {day.day}, {day.year}"
