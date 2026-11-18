"""The chart step, after the answer: charts for a change over time or a comparison of companies.

1. chart_values: the found values and the calculation results, each with a name in brackets,
   e.g. [Apple Inc., revenue, 2024] or [Microsoft Corp, net margin, 2021].
2. chart_plans: the model reads the question and the names (never the numbers) and describes
   the charts a financial analyst would draw: none, or one per unit. It decides whether a chart
   helps, its type, title and unit.
3. draw: the code draws each plan with the real numbers, so a chart can't show a number that
   isn't in the filings. It also checks the chart rules again, so they hold every time (periods
   earliest first, no gaps, no company with one period in a chart over time, a line only for
   3 or more periods). Each time a check changes the model's plan, a "chart check" line is
   written to logs/errors.log, to see how often the model doesn't follow a rule.

Tested on 40 questions (WORKFLOW.md, "Charts").
"""
from itertools import pairwise
from typing import Literal
import re

import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pydantic import BaseModel

from calculator import names_in, value_name
from errors import ask_for, log

PROMPT = """Here is a user's question about companies' financial data, and the values that were found to answer it. Each value has a name in square brackets.

Question: {question}

Values:
{names}

A chart is useful when the question is about a change over time (a value over several periods) or a comparison of companies (the same value for two or more companies). For one value, or several values of one company in one period, return {{"charts": []}}. Put only values with the same unit (money, per share, percent, ratio) on one chart.

A line shows a trend: use it for three or more periods in a row. For two periods in a row, use grouped bars (one bar per period). A change between periods that are not next to each other (for example 2021 and 2024 only) needs no chart. A chart needs at least two values to compare: don't draw a chart with only one value, and leave out a company with only one value in a trend. List periods in time order, earliest first.

Otherwise, describe the chart a financial analyst would draw to answer the question. Choose its type:
- "line": a value over time (years or quarters), one line per company or value
- "bar": companies or values compared at one point in time
- "grouped bar": a few values for a few companies at one point in time, bars side by side
If the user asks for a type, use that type.

Use only the names above, written exactly as shown. Don't write any numbers.

For each chart, also give the unit of its values: "money", "per share", "percent" or "ratio".

Answer with JSON only, with a list of charts (one chart per unit), or an empty list if no chart is useful:
{{"charts": [{{"type": "...", "title": "...", "y_axis": "...", "unit": "...", "series": [{{"name": "...", "points": [["label on the x axis", "[value name]"], ...]}}]}}]}}"""

class Series(BaseModel):
    name: str
    points: list[list[str]]   # [label on the x axis, [value name]]


class Chart(BaseModel):
    type: Literal["line", "bar", "grouped bar"]
    title: str
    y_axis: str
    unit: Literal["money", "per share", "percent", "ratio"]
    series: list[Series]


class Charts(BaseModel):
    """The answer to PROMPT: {"charts": [...]}, an empty list when no chart helps."""
    charts: list[Chart]


# the look, approved by the user (WORKFLOW.md, "Charts: the look")
CHART_WIDTH, CHART_HEIGHT = 900, 350   # every chart the same size, whatever the answer above it
MARGIN = dict(l=60, r=70, t=40, b=40)
FONT = "Source Sans Pro, Arial, sans-serif"   # the app's font
BLACK, GRID = "#111827", "#EEF0F3"
COLOURS = ["#2E5EAA", "#E07B39", "#8E5BB5", "#5B7083", "#C9A227", "#8C564B"]   # no green or red:
UP, DOWN = "#1E8E3E", "#C5221F"   # those mean up and down in the change labels
MAX_LINES_WITH_CHANGES = 2        # more lines: the change labels would crowd each other
LABEL_OFFSET = 16                 # pixels between a change label and its segment


def chart_values(values, calculations, metrics):
    """{name: number} of the found values and the calculation results. A result is named after
    step 1's calculation and its period: [Microsoft Corp, net margin, 2021]; a change between
    two periods in a row is named after the later one ([Apple Inc., revenue growth, 2021]),
    a change over a longer span after both ([Apple Inc., revenue growth, 2020 to 2025])."""
    named = {value_name(v): v["value"] for v in values if v.get("status") == "found"}
    for c in calculations:
        if c.get("status") != "found" or not metrics:
            continue
        used = names_in(c["formula"])
        company = used[0].rsplit(", ", 2)[0]
        # the calculation from step 1 whose variables the formula uses
        variables = {name.rsplit(", ", 2)[1].lower() for name in used}
        metric = next((m for m in metrics if {v.lower() for v in m["variables"]} == variables), metrics[0])
        periods = sorted({name.rsplit(", ", 2)[2] for name in used}, key=lambda p: period_order(p) or (0, 0))
        if len(periods) == 1 or in_a_row(periods):
            period = periods[-1]
        else:
            period = f"{periods[0]} to {periods[-1]}"
        named[f"{company}, {metric['name']}, {period}"] = c["value"]
    return named


def chart_plans(model, question, named):
    """The model's chart descriptions: a list, empty when no chart helps. Fewer than 2 values
    means nothing to compare, so the model isn't asked."""
    if len(named) < 2:
        return []
    names = "\n".join(f"[{name}]" for name in named)
    try:
        plans = [chart.model_dump() for chart in ask_for(model, PROMPT.format(question=question, names=names), Charts).charts]
    except ValueError:
        return []
    return [plan for plan in plans if plan.get("series")]


def period_order(label):
    """Sorts period labels earliest first: '2023' < 'Q1 2024' < 'Q2 2024' < '2024'.
    A label that isn't a period (a company name on a bar chart) gives None."""
    year = re.search(r"(19|20)\d\d", str(label))
    quarter = re.search(r"Q([1-4])", str(label))
    if not year:
        return None
    return (int(year.group(0)), int(quarter.group(1)) if quarter else 5)


def in_a_row(labels):
    """True if the periods follow each other with no gap: 2022, 2023, 2024, or Q1, Q2, Q3 2025."""
    steps = []
    for label in labels:
        year, quarter = period_order(label)
        # a full year counts 1 step per year; a quarter 1 step per quarter (Q1, Q2, Q3 in a year)
        steps.append(year if quarter == 5 else year * 3 + quarter - 1)
    return all(later - earlier == 1 for earlier, later in pairwise(steps))


def value_text(value, unit):
    """A value as it's written on a bar: $51.4B, $720.7M, 36.5%, $1.40, 538.65."""
    if unit == "percent":
        return f"{value * 100:.1f}%"
    if unit == "per share":
        return f"${value:,.2f}"
    if unit == "ratio":
        return f"{value:,.2f}"
    sign, size = ("-" if value < 0 else ""), abs(value)
    for limit, letter in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if size >= limit:
            return f"{sign}${size / limit:.1f}{letter}"
    return f"{sign}${size:,.0f}"


def set_unit(figure, unit):
    """Writes the axis numbers in the chart's unit: money as $ with M and B, percent as %."""
    if unit == "money":
        # exponentformat "B": 1,000,000 shows as 1M and 1,000,000,000 as 1B (not the SI "G")
        figure.update_yaxes(tickprefix="$", exponentformat="B")
    elif unit == "percent":
        figure.update_yaxes(tickformat=".1%")
    elif unit == "per share":
        figure.update_yaxes(tickprefix="$", tickformat=".2f")
    elif unit == "ratio":
        figure.update_yaxes(tickformat=".2f")


def change_text(earlier, later, unit):
    """The change between two periods: +33.3% (percent change), or +0.2 pts for a percentage
    like a margin (a change in percentage points). None when it can't be worked out."""
    if unit == "percent":
        return f"{(later - earlier) * 100:+.1f} pts"
    if earlier == 0 or (earlier < 0) != (later < 0):
        return None   # no meaningful % change from zero or across a loss and a profit
    return f"{(later - earlier) / abs(earlier) * 100:+.1f}%"


def change_labels(figure, unit):
    """The change between each pair of periods, written next to the middle of each segment of a line,
    green for an increase and red for a decrease; only for 1 or 2 lines. Worked out here from the
    plotted values, like all the math. Each label is moved away from its segment, at a right angle to
    it, far enough for the whole label, so it never covers the line: above the line, or below it where
    the line is the lower of two, so it doesn't run into the other line."""
    lines = [trace for trace in figure.data if trace.type == "scatter"]
    if not lines or len(lines) > MAX_LINES_WITH_CHANGES:
        return
    plot_width = CHART_WIDTH - MARGIN["l"] - MARGIN["r"]
    plot_height = CHART_HEIGHT - MARGIN["t"] - MARGIN["b"] - 20   # minus the legend
    all_y = [y for trace in lines for y in trace.y]
    low, high = min(all_y), max(all_y)
    for trace in lines:
        n = len(trace.y)
        step_px = plot_width / max(n - 1, 1)   # pixels between two periods
        for i in range(n - 1):
            text = change_text(trace.y[i], trace.y[i + 1], unit)
            if text is None:
                continue
            rise_px = (trace.y[i + 1] - trace.y[i]) / ((high - low) or 1) * plot_height
            # the direction at a right angle to the segment, pointing up
            length = (step_px ** 2 + rise_px ** 2) ** 0.5
            nx, ny = -rise_px / length, step_px / length
            # far enough that the whole label clears the line: half its width counts on steep
            # segments, half its height on flat ones
            distance = LABEL_OFFSET / 2 + 6.5 * len(text) / 2 * abs(nx) + 7 * abs(ny)
            # with two lines, the lower one there gets its label below it, away from the other line
            middle = (trace.y[i] + trace.y[i + 1]) / 2
            others = [(o.y[i] + o.y[i + 1]) / 2 for o in lines if o is not trace and len(o.y) > i + 1]
            side = -1 if any(other > middle for other in others) else 1
            # x is the position between two periods (0.5, 1.5 ...), not a label like "2025"
            figure.add_annotation(x=i + 0.5, y=middle, text=text, showarrow=False,
                                  xshift=side * nx * distance, yshift=side * ny * distance,
                                  font=dict(size=11, color=UP if trace.y[i + 1] >= trace.y[i] else DOWN))


def style(figure, unit, subplots=False):
    """The approved look: white background, light horizontal grid, black axes, the app's font,
    a fixed palette, the legend above the chart, no title and no axis name (the question says what
    the chart shows), thicker lines with the change between periods, bars with their values, the
    hover in the labels' format, and one fixed size."""
    figure.update_layout(
        template="plotly_white", font=dict(family=FONT, size=13, color=BLACK), colorway=COLOURS,
        title=None, width=CHART_WIDTH, height=CHART_HEIGHT, margin=MARGIN, hoverlabel=dict(font_family=FONT),
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom", title=None),
        plot_bgcolor="white", paper_bgcolor="white", bargap=0.25, bargroupgap=0.05)
    # type "category": periods are labels, not numbers
    figure.update_xaxes(type="category", showgrid=False, showline=True, linecolor=BLACK, ticks="outside",
                        tickcolor=BLACK, tickfont=dict(color=BLACK), title=None)
    figure.update_yaxes(gridcolor=GRID, zerolinecolor=BLACK, showline=True, linecolor=BLACK,
                        tickfont=dict(color=BLACK), title=None)
    for trace in figure.data:
        # the hover: the period, the value written like the labels ($391.0B, 36.0%) and the company;
        # plotly's own number format would write billions as "G"
        trace.customdata = [value_text(y, unit) if y is not None else "" for y in trace.y]
        trace.hovertemplate = "%{x}: %{customdata}<extra>%{fullData.name}</extra>"
        if trace.type == "scatter":
            trace.update(mode="lines+markers", line=dict(width=3), marker=dict(size=8), cliponaxis=False)
        elif trace.type == "bar":
            trace.update(textfont=dict(size=12, color=BLACK), cliponaxis=False)
    if not subplots:
        change_labels(figure, unit)
    return figure


def log_check(question, change):
    """One 'chart check' line: a code check changed the model's chart plan."""
    log.info(f"chart check | {change} | question: {question}")


def draw(plan, named, question=""):
    """Draws one chart the model described, with the real numbers from named. Returns None
    when there's nothing to compare (fewer than 2 values left after the checks).

    Checked in code too, so it holds every time: periods run earliest first; a line is a trend
    (3 or more periods in a row); 2 periods in a row become grouped bars; periods with a gap
    get no chart; a company with one value is left out of a chart over time. Lines of companies
    of very different sizes (largest more than 20 times the smallest) get one small chart each."""
    unit = plan.get("unit")
    kind = plan.get("type")
    groups = []   # (series name, [(label, value)])
    for series in plan["series"]:
        # only names of found values: a point the model named that wasn't found is left out
        points = [(label, named[name.strip("[]")]) for label, name in series["points"] if name.strip("[]") in named]
        missing = [name for label, name in series["points"] if name.strip("[]") not in named]
        if missing:
            log_check(question, f"left out names that weren't found: {', '.join(missing)}")
        if points and all(period_order(label) for label, value in points):
            in_order = sorted(points, key=lambda point: period_order(point[0]))
            if in_order != points:
                log_check(question, f"sorted the periods of {series['name']}")
            points = in_order
            if len(points) < 2:
                log_check(question, f"left out {series['name']}: only one period")
                continue
            if not in_a_row([label for label, value in points]):
                log_check(question, f"left out {series['name']}: a gap between the periods")
                continue
        if points:
            groups.append((series["name"], points))
    if sum(len(points) for name, points in groups) < 2:
        log_check(question, f"no chart for '{plan.get('title')}': fewer than 2 values to compare")
        return None
    if kind == "line" and max(len(points) for name, points in groups) < 3:
        log_check(question, f"'{plan.get('title')}': a line with 2 periods drawn as grouped bars")
        kind = "two periods"

    if kind == "line":
        sizes = [max(abs(v) for label, v in points) for name, points in groups]
        if len(groups) > 1 and min(sizes) > 0 and max(sizes) > 20 * min(sizes):
            # very different sizes: one small chart per company, each with its own scale
            figure = make_subplots(rows=1, cols=len(groups), subplot_titles=[name for name, points in groups])
            for n, (name, points) in enumerate(groups, 1):
                figure.add_trace(go.Scatter(x=[label for label, v in points], y=[v for label, v in points], name=name,
                                            mode="lines+markers"), row=1, col=n)
            figure.update_layout(showlegend=False)
            set_unit(figure, unit)
            return style(figure, unit, subplots=True)
        figure = go.Figure([go.Scatter(x=[label for label, v in points], y=[v for label, v in points], name=name,
                                       mode="lines+markers") for name, points in groups])
    elif kind == "two periods":
        # one bar per period, side by side for each company
        periods = [label for label, value in groups[0][1]]
        figure = go.Figure([go.Bar(x=[name for name, points in groups],
                                   y=[dict(points).get(period) for name, points in groups], name=period,
                                   text=[value_text(dict(points)[period], unit) if period in dict(points) else ""
                                         for name, points in groups], textposition="outside")
                            for period in periods])
    else:
        # each bar shows its value
        figure = go.Figure([go.Bar(x=[label for label, v in points], y=[v for label, v in points], name=name,
                                   text=[value_text(v, unit) for label, v in points], textposition="outside")
                            for name, points in groups])
    figure.update_layout(barmode="group")
    set_unit(figure, unit)
    return style(figure, unit)


def figures(state):
    """The charts of a finished question, drawn from the state the chart step saved."""
    drawn = [draw(plan, state.get("chart_values", {}), state.get("question", "")) for plan in state.get("charts", [])]
    return [figure for figure in drawn if figure is not None]
