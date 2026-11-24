"""The charts for an answer, built by fixed rules from the values already found: no model is asked.
The numbers always come from the filings, and the same answer always gets the same chart.

What is charted: what the user asked for, the values asked for directly and the calculated values
(free cash flow, gross margin). Values fetched only to calculate something (operating cash flow and
capex for free cash flow) aren't charted, and a change between periods isn't a value of its own:
it's shown as a label on the line.

The rules (agreed with the user, 2026-11-23), one chart per unit (money, percent, per share, ratio):
- 2 or more periods in a row: a line, one per company and value; periods earliest first
- 1 period, several companies: bars, one per company (grouped bars for several values)
- 1 company in 1 period: no chart (bars only compare the same value between companies)
- periods with a gap (only 2022 and 2025): no chart
Companies of very different sizes on a line (largest more than 20 times the smallest) get one
small chart each. Before 2026-11-23 a model planned each chart; with the smaller model the plans
varied (a muddled or missing chart now and then), so the rules replaced it.
"""
import re
from itertools import pairwise

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from calculator import names_in
from wording import company_name, plain_period, variable_text

# the look, approved by the user (WORKFLOW.md, "Charts: the look")
CHART_WIDTH, CHART_HEIGHT = 900, 350   # every chart the same size, whatever the answer above it
MARGIN = dict(l=60, r=70, t=40, b=40)
FONT = "Source Sans Pro, Arial, sans-serif"   # the app's font
BLACK, GRID = "#111827", "#EEF0F3"
COLOURS = ["#2E5EAA", "#E07B39", "#8E5BB5", "#5B7083", "#C9A227", "#8C564B"]   # no green or red:
UP, DOWN = "#1E8E3E", "#C5221F"   # those mean up and down in the change labels
MAX_LINES_WITH_CHANGES = 2        # more lines: the change labels would crowd each other
LABEL_OFFSET = 16                 # pixels between a change label and its segment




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


# the unit of a value from the filings (everything not listed is money), and of a calculated value
# (the calculate step's type)
UNIT_OF_VARIABLE = {"EPS Diluted": "per share", "Price": "per share", "Shares Outstanding": "ratio"}
UNIT_OF_TYPE = {"percent": "percent", "ratio": "ratio", "amount": "money"}


def chart_series(state):
    """What the user asked for, by unit: {unit: {(company, value name): {period: number}}}."""
    extraction = state.get("extraction", {})
    asked = set(extraction.get("variables", []))
    metrics = extraction.get("metrics", [])
    series = {}
    for v in state.get("values", []):
        if v.get("status") == "found" and v["variable"] in asked:
            key = (company_name(v["company"]), variable_text(v["variable"]))
            unit = UNIT_OF_VARIABLE.get(v["variable"], "money")
            series.setdefault(unit, {}).setdefault(key, {})[plain_period(v["period"])] = v["value"]
    for c in state.get("calculations", []):
        if c.get("status") != "found" or not metrics:
            continue
        used = names_in(c["formula"])
        if c["formula"].strip() == f"[{used[0]}]":
            continue   # the "calculation" is one value already found: nothing new to chart
        if len({name.rsplit(", ", 2)[0] for name in used}) > 1:
            continue   # compares companies (Nike's revenue / Under Armour's): the value bars already show it
        periods = {name.rsplit(", ", 2)[2] for name in used}
        if len(periods) != 1:
            continue   # a change between periods: a label on the line, not a value of its own
        # the calculation from step 1 whose variables the formula uses
        variables = {name.rsplit(", ", 2)[1].lower() for name in used}
        metric = next((m for m in metrics if {x.lower() for x in m["variables"]} == variables), metrics[0])
        key = (company_name(used[0].rsplit(", ", 2)[0]), metric["name"].lower())
        unit = UNIT_OF_TYPE.get(c.get("type"), "money")
        series.setdefault(unit, {}).setdefault(key, {})[periods.pop()] = c["value"]
    return series


def series_name(key, companies, names):
    """The name of a line or bar: the company, the value, or both when there are several of each."""
    company, name = key
    if len(names) == 1:
        return company
    if len(companies) == 1:
        return name
    return f"{company}, {name}"


def line_chart(groups, unit, companies, names):
    """2 or more periods in a row: one line per series; a series with a gap or one period is left out.
    None when no line is left."""
    lines = []
    for key, points in groups.items():
        periods = sorted(points, key=period_order)
        if len(periods) >= 2 and in_a_row(periods):
            lines.append((series_name(key, companies, names), periods, [points[p] for p in periods]))
    if not lines:
        return None
    sizes = [max(abs(v) for v in numbers) for name, periods, numbers in lines]
    if len(lines) > 1 and min(sizes) > 0 and max(sizes) > 20 * min(sizes):
        # very different sizes: one small chart per line, each with its own scale
        figure = make_subplots(rows=1, cols=len(lines), subplot_titles=[name for name, periods, numbers in lines])
        for n, (name, periods, numbers) in enumerate(lines, 1):
            figure.add_trace(go.Scatter(x=periods, y=numbers, name=name), row=1, col=n)
        figure.update_layout(showlegend=False)
        set_unit(figure, unit)
        return style(figure, unit, subplots=True)
    figure = go.Figure([go.Scatter(x=periods, y=numbers, name=name) for name, periods, numbers in lines])
    set_unit(figure, unit)
    return style(figure, unit)


def bar_chart(groups, unit, companies, names):
    """1 period, several companies: one bar per company, grouped by value when there are several values."""
    companies = sorted(companies)
    names = sorted(names)
    if len(names) == 1:
        numbers = [next(iter(groups[(company, names[0])].values())) for company in companies]
        figure = go.Figure([go.Bar(x=companies, y=numbers, text=[value_text(v, unit) for v in numbers],
                                   textposition="outside")])
    else:
        figure = go.Figure()
        for company in companies:
            numbers = [next(iter(groups[(company, name)].values()), None) if (company, name) in groups else None
                       for name in names]
            figure.add_trace(go.Bar(x=names, y=numbers, name=company, textposition="outside",
                                    text=[value_text(v, unit) if v is not None else "" for v in numbers]))
        figure.update_layout(barmode="group")
    set_unit(figure, unit)
    return style(figure, unit)


def figures(state):
    """The charts for a finished question, by the rules above: a list, empty when no chart fits."""
    drawn = []
    for unit, groups in chart_series(state).items():
        companies = {company for company, name in groups}
        names = {name for company, name in groups}
        periods = {period for points in groups.values() for period in points}
        if len(periods) >= 2:
            drawn.append(line_chart(groups, unit, companies, names))
        elif len(companies) >= 2:
            drawn.append(bar_chart(groups, unit, companies, names))
    return [figure for figure in drawn if figure is not None]
