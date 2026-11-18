"""The tag-selection prompt for step 3 (get values): the model gets a
statement's candidate list and the description of one variable, and answers
with the matching tag(s) as JSON: {"tags": [...]}.

STATEMENT_BY_VARIABLE: which statement each of the 15 variables is on, so only
    that statement's candidate list is built.
VARIABLE_DESCRIPTIONS: what each variable means, shown to the model.
FINANCIAL_NOTES: extra sentences added to some descriptions in the structured prompt.
make_structured_tag_prompt: the prompt the assistant uses. The list shows the
    company's industry, each tag's plain English name and the grouping
    (structure.py). Gemma 4 31B: about 97% on the 1,440 test cases.
The original prompt (a flat list of tag names) is recorded in WORKFLOW.md.
"""

STATEMENT_BY_VARIABLE = {
    "Revenue": "income_statement", "Cost of Revenue": "income_statement", "Gross Profit": "income_statement",
    "Operating Income": "income_statement", "Net Income": "income_statement", "EPS Diluted": "income_statement",
    "Operating Cash Flow": "cash_flow", "Capital Expenditures": "cash_flow",
    "Total Assets": "balance_sheet", "Total Current Assets": "balance_sheet", "Total Current Liabilities": "balance_sheet",
    "Total Liabilities": "balance_sheet", "Total Stockholders Equity": "balance_sheet",
    "Cash and Cash Equivalents": "balance_sheet", "Total Debt": "balance_sheet",
}

VARIABLE_DESCRIPTIONS = {
    "Revenue": "Total Revenue (or Net Sales) -- the top-line amount the company earned from its core business this period",
    "Cost of Revenue": "Cost of Revenue (also called Cost of Goods Sold or Cost of Sales) -- the direct cost of producing what was sold",
    "Operating Income": "Operating Income (also called Income from Operations) -- the profit the company earns from running its business: its revenue minus the costs and expenses of running the business, including gains or losses on selling its own assets. It is measured before financing (interest earned or paid), before income from investments in other companies, before other income or expense that does not come from running the business, and before income taxes. A company's total of all expenses may include interest or other items that are not part of running the business; if so, that total is not operating income, and operating income has to be built from the individual operating lines. If the statement shows no operating income line, derive it from the lines so that the result has this meaning",
    "Net Income": "Net Income (or Net Loss) attributable to the parent: the company's profit or loss after the part that belongs to noncontrolling (minority) interests, and before preferred dividends",
    "EPS Diluted": "Diluted Earnings Per Share -- the company's net income available to common shareholders per share, counting the shares that options and convertible securities could add. Use the figure for the whole company, not only continuing operations, when both are reported. If the company reports one figure for basic and diluted earnings per share together, that figure is the diluted earnings per share.",
    "Cash and Cash Equivalents": "Cash and Cash Equivalents -- exclude restricted cash if a plain, non-restricted line item is available. Only use a combined 'cash and restricted cash' line if no plain cash-only line item exists.",
    "Operating Cash Flow": "Net Cash Provided by (or Used in) Operating Activities from the company's continuing operations. If cash flows of discontinued operations are reported separately, leave them out.",
    "Capital Expenditures": "Capital Expenditures -- cash the company spent on its own long-lived assets: purchases of property, plant and equipment, building or developing its own properties, and capitalized software (a company may report only some of these, as one line or separate lines to be summed; if it reports its own line called capital expenditures, use it). Do not include acquisitions of businesses, purchases of existing properties or assets the company reports separately as acquisitions, other capitalized costs such as contract or commission costs, or investments in securities. Use the capital expenditures of the company's continuing operations; leave out those of discontinued operations if reported separately.",
    "Gross Profit": "Gross Profit (also called Gross Margin) -- prefer a line item literally labeled Gross Profit or Gross Margin if one exists. If none exists, it may be derived by subtracting Cost of Revenue from Revenue, prefixing '+ ' on Revenue and '- ' on Cost of Revenue.",
    "Total Assets": "Total Assets -- the company's total resources reported on the balance sheet",
    "Total Current Assets": "Total Current Assets -- assets expected to be converted to cash or used within one year. If the balance sheet is unclassified (does not separate current from noncurrent), return [].",
    "Total Current Liabilities": "Total Current Liabilities -- obligations due within one year. If the balance sheet is unclassified (does not separate current from noncurrent), return [].",
    "Total Liabilities": "Total Liabilities -- the company's total obligations. If no line item is literally labeled Liabilities, it may be derived from the balance sheet identity: Total Liabilities and Stockholders Equity (or Total Assets) minus Total Stockholders Equity (including any noncontrolling interest) minus any temporary equity (redeemable noncontrolling interest or redeemable stock), which is neither a liability nor equity, prefixing '+ ' on the asset/total side and '- ' on each component subtracted.",
    "Total Stockholders Equity": "Total Stockholders Equity -- the parent company's own equity, excluding any noncontrolling (minority) interest. If only a combined figure including noncontrolling interest is reported, along with a separate noncontrolling interest line, derive it by subtracting the noncontrolling interest, prefixing '+ ' and '- ' accordingly.",
    "Total Debt": "Total Debt -- all the money the company has borrowed and must repay with interest, whether due within a year or later. Operating leases, accounts payable and other obligations that are not borrowings are not debt; for banks and other financial companies, customer deposits, repurchase agreements and securities loaned are their normal funding, not debt. If no debt is reported at all, return [].",
}


# Added to the description in the structured prompt only, following how
# professional data providers and SEC guidance handle these cases: companies
# with no reported cost of revenue line, which lines count as capital
# expenditures, and how bank revenue and financial companies' debt are counted.
# Whether a line exists at all for a type of company is checked before step 3 (formats.py).
FINANCIAL_NOTES = {
    "Cost of Revenue": "Only use a line reported as cost of "
                       "revenue, cost of sales or cost of goods sold. If there is none, don't build one from "
                       "operating expenses like salaries, fuel or supplies, and don't use total operating expenses; "
                       "return []. If it's reported without depreciation, don't add the separate depreciation line.",
    "Capital Expenditures": "Count payments for intangible assets only if their name says software. Don't count "
                            "capital expenditures incurred but not yet paid.",
    "Gross Profit": "Use a reported gross profit line if there is one. Otherwise, gross profit can only be "
                    "derived from revenue minus the cost of revenue line, chosen exactly as for cost of revenue: "
                    "only a line reported as cost of revenue, cost of sales or cost of goods sold. If there is "
                    "none, don't use operating expenses like salaries, fuel, supplies or direct operating costs, "
                    "and don't use total operating expenses; return [].",
    "Revenue": "For a bank with no total revenue line, revenue is net interest income (interest income minus interest expense) plus noninterest income.",
}


def make_structured_tag_prompt(structured_text, variable):
    """The same prompt, but the list comes from structure.structured_list: the
    company's industry, each tag with its plain English name, and the parts of
    each total indented under it."""
    description = VARIABLE_DESCRIPTIONS[variable]
    if variable in FINANCIAL_NOTES:
        if not description.endswith("."):
            description += "."
        description += " " + FINANCIAL_NOTES[variable]
    return (
        "Here is the list of line items from a financial statement in a SEC filing. Each line shows the tag name, "
        "then the company's own name for that line in quotes, then, when the tag has one, its official FASB "
        "definition after 'FASB:'. A line indented under another line is one of its "
        "parts: the indented lines add up (+) or are subtracted (-) to make the line above them. "
        "The company's industry is given at the top. The company's names, the indentation and the industry "
        "are extra information that can help explain what each tag means. The + and - in the list only show "
        "how lines add up in the statement; they are not the sign of your answer.\n\n"
        f"{structured_text}\n\n"
        f"Which line item(s) represent: {description}?\n"
        "Return the exact matching tag name(s), copied verbatim from the list above (the text before ' | ', "
        'without any + or - in front of it), as JSON: {"tags": [...]}.\n\n'
        "If a single line matches, return a list with just that one item, no sign prefix needed.\n\n"
        "If the value is derived by combining multiple line items -- summed together, or a subtotal "
        "that needs some lines added and others subtracted -- prefix each item with a literal '+ ' or "
        "'- ' to say whether it should be added or subtracted, e.g. '+ Revenues', '- Cost of goods sold'. "
        "Use '- ' only to subtract a line from other lines you also selected; never put '- ' in front of a "
        "single line or in front of every line.\n\n"
        'If none match, return {"tags": []}.'
    )
