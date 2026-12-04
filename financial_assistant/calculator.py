"""Step 4 of the financial assistant: the calculations the question needs.
All math is done here, in code, never by the model.

1. get_formulas: the model reads the question and the names of the values
   found in step 3, in the user's words (each with its company and period,
   e.g. [Hershey, revenue, 2025]) and writes a formula for each calculation the
   question needs: a metric, a difference, or a growth between years or
   companies. It sees no numbers. Each formula is checked before it is used.
2. calculate: puts the values into a formula and works it out.

A question that needs no calculation (e.g. "What was Hershey's revenue in
2025?") gets no formulas.
"""
import re
from typing import Literal

from pydantic import BaseModel

from errors import ask_for
from wording import company_name, format_result, plain_period, variable_text

FORMULA_PROMPT = """Here is a user's question about companies' financial data, and the values that were found to answer it. Each value has a name in square brackets.

Question: {question}

Values:
{names}

What the question asks to calculate (from reading the question): {metrics}

Write formulas for these calculations, and only for these. Use only the names above, written exactly as shown, numbers, + - * / and parentheses. Write every name in square brackets [ ], exactly as above; round brackets ( ) are only for grouping, for example ([A] - [B]) / [A]. Give ratios and growth as plain ratios: don't multiply by 100.

Write each calculation for every company and period it applies to. When a calculation is a change or growth and the values cover a series of periods, a financial analyst looks at the change from each period to the next and over the whole span.

For each formula, also give the unit a financial analyst would show its result in: "percent" (a share of something or a rate of change), "ratio" (how many times one value is another), or "amount" (money).

Answer with JSON only:
{{"formulas": [{{"formula": "...", "type": "..."}}]}}"""

ALLOWED_CHARACTERS = set("0123456789.+-*/() ")


def value_name(value, names=None):
    """The name of a value from step 3, in the user's words: 'Hershey, revenue, 2025'.
    names: {legal company name: the name the user wrote}."""
    return (f"{company_name(value['company'], names)}, {variable_text(value['variable'])}, "
            f"{plain_period(value['period'])}")


def names_in(formula):
    """The names in a formula: '[A, Revenue, FY 2025] / [A, Assets, FY 2025]' -> the two names."""
    return re.findall(r"\[([^\]]+)\]", formula)


def check_formula(formula, names):
    """True if the formula only uses the given names in brackets, numbers,
    + - * / and parentheses."""
    used = names_in(formula)
    if not used:
        return False
    for name in used:
        if name not in names:
            return False
    rest = formula
    for name in used:
        rest = rest.replace(f"[{name}]", "1")
    return all(character in ALLOWED_CHARACTERS for character in rest)


class Formula(BaseModel):
    formula: str
    type: Literal["percent", "ratio", "amount"]


class Formulas(BaseModel):
    """The answer to FORMULA_PROMPT: {"formulas": [{"formula": "...", "type": "percent"}]}."""
    formulas: list[Formula]


def read_formulas(model, prompt):
    """The model's formulas as a list of dicts, or None if no answer in the Formulas shape came back."""
    try:
        return [item.model_dump() for item in ask_for(model, prompt, Formulas).formulas]
    except ValueError:
        return None


def metrics_text(metrics):
    """Step 1's calculations in words: 'free cash flow (from Operating Cash Flow,
    Capital Expenditures); net margin (from Net Income, Revenue)'."""
    return "; ".join(f"{m['name']} (from {', '.join(m['variables'])})" for m in metrics)


def get_formulas(model, question, values, company_names=None, metrics=None):
    """Asks the model for the formulas of the calculations step 1 found in the
    question (metrics), so step 4 doesn't decide again what to calculate. When
    step 1 found none, the model isn't asked and there are no formulas.
    values: the step 3 results. company_names: {legal company name: the name the user wrote}.
    Returns the formulas that pass check_formula; asks once more if the answer
    can't be read or none of its formulas pass."""
    if not metrics:
        return []
    names = [value_name(v, company_names) for v in values]
    prompt = FORMULA_PROMPT.format(question=question, names="\n".join(f"[{name}]" for name in names),
                                   metrics=metrics_text(metrics))
    for attempt in range(2):
        items = read_formulas(model, prompt)
        if items is None:
            continue
        good = [item for item in items if check_formula(item["formula"], names)]
        if good or not items:
            return good
    return []


# a number in an expression, e.g. 12, 3.5 or 3.9e+11
NUMBER = re.compile(r"\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?")


def evaluate(expression):
    """Works out an expression of numbers and + - * / ** ( ). Every number is made a decimal (float)
    first: Python's whole numbers have no size limit, so 9**9**9 would run for minutes and freeze the
    app, while a float result above about 1e308 stops at once with OverflowError."""
    expression = NUMBER.sub(lambda number: repr(float(number.group())), expression)
    return eval(expression, {"__builtins__": {}}, {})  # noqa: S307


def calculate(formula, numbers):
    """Works out a checked formula. numbers: {name: value or None}.

    Returns {"value": ..., "status": ...} where status is 'found', 'missing'
    (a value isn't available, the names are in "missing") or
    'division_by_zero' or 'too_large' (the result is too large to work out)."""
    missing = [name for name in names_in(formula) if numbers.get(name) is None]
    if missing:
        return {"value": None, "status": "missing", "missing": missing}

    expression = formula
    for name in names_in(formula):
        expression = expression.replace(f"[{name}]", f"({float(numbers[name])})")
    try:
        # check_formula made sure only numbers and + - * / ( ) are left
        value = evaluate(expression)
    except ZeroDivisionError:
        return {"value": None, "status": "division_by_zero"}
    except OverflowError:
        return {"value": None, "status": "too_large"}
    return {"value": value, "status": "found"}


def calculate_all(model, question, values, company_names=None, metrics=None):
    """Step 4: the formulas the question needs, each worked out.
    company_names: {legal company name: the name the user wrote}.
    metrics: step 1's calculations, [{"name", "variables"}].
    Returns a list of {"formula", "type", "value", "status"}, plus
    "text" (the result written out, e.g. 'a decrease of 14.2%' or '$2.89 billion') or a
    plain "message" when it can't be calculated."""
    numbers = {}
    for v in values:
        numbers[value_name(v, company_names)] = v.get("value") if v.get("status") == "found" else None
    results = []
    for item in get_formulas(model, question, values, company_names, metrics):
        result = {"formula": item["formula"], "type": item.get("type", "amount")}
        result.update(calculate(item["formula"], numbers))
        if result["status"] == "found":
            result["text"] = format_result(result["value"], result["type"])
        else:
            result["message"] = "can't be calculated, because a value it needs isn't available"
        results.append(result)
    return results
