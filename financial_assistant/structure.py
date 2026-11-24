"""Extra information for the tag-selection step, so the model sees more than a
flat list of tag names:

1. the company's industry (from SEC's company data, e.g. "State Commercial Banks")
2. each tag's plain English name, as printed on the statement (the filing's
   label file, *_lab.xml)
3. which lines add up to which total (the filing's calculation file, *_cal.xml)
4. each tag's official FASB definition (fasb_definitions.py), when it has one

structured_list turns a candidate list into lines like:

    Company industry: Savings Institutions, Not Federally Chartered

    InterestAndDividendIncomeOperating | "Total interest income" | FASB: Amount of operating interest income ...
        + InterestAndFeeIncomeLoansAndLeases | "Loans, including fees" | FASB: ...
        + InterestIncomeSecuritiesTaxable | "Taxable interest" | FASB: ...

A line indented under another line is one of its parts (+ added, - subtracted).
If a file is missing, the lines still appear, just without that information.
"""
import re

from bs4 import BeautifulSoup

import cache
from fasb_definitions import definition
from resolver import get_from_sec

_structure = {}  # filing ID -> (parent of each tag, plain name of each tag)
_industry = {}   # CIK -> industry text


def industry(cik):
    """The company's industry from SEC, e.g. 'Security Brokers, Dealers & Flotation Companies'."""
    if cik not in _industry and cache.get(f"industry:{cik}") is not None:
        _industry[cik] = cache.get(f"industry:{cik}")
    if cik not in _industry:
        response = get_from_sec(f"https://data.sec.gov/submissions/CIK{str(cik).zfill(10)}.json")
        _industry[cik] = response.json().get("sicDescription", "") if response else ""
        if response:
            cache.put(f"industry:{cik}", _industry[cik])
    return _industry[cik]


def tag_of(href):
    """The tag name in a link like 'https://xbrl.fasb.org/...#us-gaap_Revenues' -> 'Revenues'."""
    name = href.split("#")[-1]
    if "_" in name:
        name = name.split("_", 1)[1]
    return name


def read_file(folder, names, ending):
    """Downloads the filing's file that ends with `ending` (e.g. '_cal.xml'), or None."""
    for name in names:
        if name.endswith(ending):
            response = get_from_sec(f"{folder}/{name}")
            if response:
                return BeautifulSoup(response.text, "html.parser")
    return None


def tags_by_label(link):
    """In one link section: {locator label: tag name}."""
    tags = {}
    for loc in link.find_all(re.compile(r"(^|:)loc$")):
        tags[loc.get("xlink:label")] = tag_of(loc.get("xlink:href", ""))
    return tags


def read_parents(calculation):
    """{tag: (its total, +1 or -1)} from the calculation file."""
    parents = {}
    if calculation is None:
        return parents
    for link in calculation.find_all(re.compile(r"(^|:)calculationlink$")):
        tags = tags_by_label(link)
        for arc in link.find_all(re.compile(r"(^|:)calculationarc$")):
            child = tags.get(arc.get("xlink:to"))
            parent = tags.get(arc.get("xlink:from"))
            if child and parent and child not in parents:
                parents[child] = (parent, float(arc.get("weight", "1")))
    return parents


def read_names(labels, presentation):
    """{tag: plain English name} from the label file. The name printed on the
    statement is used when the presentation file says which one it is."""
    names = {}
    if labels is None:
        return names
    printed_role = {}
    if presentation is not None:
        for link in presentation.find_all(re.compile(r"(^|:)presentationlink$")):
            tags = tags_by_label(link)
            for arc in link.find_all(re.compile(r"(^|:)presentationarc$")):
                child = tags.get(arc.get("xlink:to"))
                if child and arc.get("preferredlabel") and child not in printed_role:
                    printed_role[child] = arc.get("preferredlabel")
    texts = {}  # tag -> {role: text}
    for link in labels.find_all(re.compile(r"(^|:)labellink$")):
        tags = tags_by_label(link)
        resources = {}
        for label in link.find_all(re.compile(r"(^|:)label$")):
            resources.setdefault(label.get("xlink:label"), []).append((label.get("xlink:role"), label.text.strip()))
        for arc in link.find_all(re.compile(r"(^|:)labelarc$")):
            tag = tags.get(arc.get("xlink:from"))
            for role, text in resources.get(arc.get("xlink:to"), []):
                texts.setdefault(tag, {})[role] = text
    for tag, roles in texts.items():
        role = printed_role.get(tag)
        names[tag] = roles.get(role) or roles.get("http://www.xbrl.org/2003/role/label") or next(iter(roles.values()))
    return names


def filing_structure(cik, filing_id):
    """(parents, names) for one filing, downloaded once and kept."""
    if filing_id in _structure:
        return _structure[filing_id]
    saved = cache.get(f"structure:{filing_id}")
    if saved is not None:
        _structure[filing_id] = (saved[0], saved[1])
        return _structure[filing_id]
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{filing_id.replace('-', '')}"
    response = get_from_sec(folder + "/index.json")
    names_in_folder = [item["name"] for item in response.json()["directory"]["item"]] if response else []
    calculation = read_file(folder, names_in_folder, "_cal.xml")
    labels = read_file(folder, names_in_folder, "_lab.xml")
    presentation = read_file(folder, names_in_folder, "_pre.xml")
    if calculation is None or labels is None:
        # some filers put these sections inside the schema file (.xsd) instead
        schema = read_file(folder, names_in_folder, ".xsd")
        calculation = calculation or schema
        labels = labels or schema
        presentation = presentation or schema
    parents = read_parents(calculation)
    names = read_names(labels, presentation)
    _structure[filing_id] = (parents, names)
    if parents or names:
        cache.put(f"structure:{filing_id}", [parents, names])
    return parents, names


def base_tag(candidate):
    """'RevenueFromContract... (CreditCard)' -> 'RevenueFromContract...'"""
    return candidate.split(" (")[0]


def structured_list(candidates, cik, filing_id, name_prefix=""):
    """The candidate list as text: industry, then each tag with its plain name,
    parts indented under their total. name_prefix is written before each plain
    name: the tag step uses 'simple name = ', so the model reads the name as a
    description of the tag, not as an answer (it stopped writing "Total assets"
    for Assets: Total Assets cases 89 -> 94 of 96, 2026-11-23)."""
    parents, names = filing_structure(cik, filing_id)
    in_list = {base_tag(c) for c in candidates}

    def parent_in_list(candidate):
        parent = parents.get(base_tag(candidate))
        if parent and parent[0] in in_list and parent[0] != base_tag(candidate):
            return parent
        return None

    lines = [f"Company industry: {industry(cik) or 'unknown'}", ""]
    written = set()

    def write(candidate, depth):
        if candidate in written or depth > 8:
            return
        written.add(candidate)
        sign = ""
        parent = parent_in_list(candidate)
        if parent:
            sign = "- " if parent[1] < 0 else "+ "
        name = names.get(base_tag(candidate), "")
        member = candidate[len(base_tag(candidate)):].strip()
        if name and member:
            name = f"{name} {member}"
        text = f'{sign}{candidate} | {name_prefix}"{name}"' if name else f"{sign}{candidate}"
        fasb = definition(base_tag(candidate))
        if fasb:
            text += f" | FASB: {fasb['definition']}"
        lines.append("    " * depth + text)
        for other in candidates:
            other_parent = parent_in_list(other)
            if other_parent and other_parent[0] == base_tag(candidate) and other != candidate:
                write(other, depth + 1)

    for candidate in candidates:
        if not parent_in_list(candidate):
            write(candidate, 0)
    for candidate in candidates:   # anything left out by an unusual structure
        write(candidate, 0)
    return "\n".join(lines)
