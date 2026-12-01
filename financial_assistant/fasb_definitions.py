"""The official FASB label and definition of each US GAAP XBRL tag, e.g.
NetIncomeLoss -> "Net Income (Loss) Attributable to Parent", "The portion of
profit or loss for the period, net of income taxes, which is attributable to
the parent."

The definitions come from the FASB US GAAP taxonomy (xbrl.fasb.org/us-gaap/2024/elts/):
us-gaap-doc-2024.xml (definitions) and us-gaap-lab-2024.xml (labels). build()
downloads them once and saves fasb_definitions.json next to this file;
definition() looks a tag up, and calls build() first when the file isn't there
yet (it's not in the repo, since it's 5 MB). Company-specific tags (e.g. duk_...)
aren't in the taxonomy, so they have no definition.
"""
import html
import json
import os
import re
from pathlib import Path

import requests

FILE = Path(__file__).parent / "fasb_definitions.json"
SOURCE = "https://xbrl.fasb.org/us-gaap/2024/elts/us-gaap-{}-2024.xml"
# the contact SEC asks every program to send: the SEC_USER_AGENT setting (name and email), never written in the code
HEADERS = {"User-Agent": os.environ.get("SEC_USER_AGENT", "financial-analysis research@example.com")}

_definitions = None  # {tag: {"label", "definition"}}, read from FILE once


def build():
    """Downloads the FASB label and definition files and saves
    {tag: {"label", "definition"}} as fasb_definitions.json."""
    doc = requests.get(SOURCE.format("doc"), headers=HEADERS, timeout=120).text
    lab = requests.get(SOURCE.format("lab"), headers=HEADERS, timeout=120).text
    definitions = {m.group(1): html.unescape(m.group(2)).strip()
                   for m in re.finditer(r"id='lab_([A-Za-z0-9]+)_documentation_en-US'[^>]*>([^<]*)<", doc)}
    labels = {m.group(1): html.unescape(m.group(2)).strip()
              for m in re.finditer(r"id='lab_([A-Za-z0-9]+)_label_en-US'[^>]*>([^<]*)<", lab)}
    table = {tag: {"label": labels.get(tag, ""), "definition": text} for tag, text in sorted(definitions.items())}
    FILE.write_text(json.dumps(table, indent=1), encoding="utf-8")
    return len(table)


def definition(tag):
    """The tag's FASB entry, {"label", "definition"}, or None for a tag that
    isn't in the taxonomy: definition("NetIncomeLoss")["label"] ->
    'Net Income (Loss) Attributable to Parent'."""
    global _definitions  # noqa: PLW0603
    if _definitions is None:
        if not FILE.exists():
            build()   # the first time: download the FASB files and save them
        _definitions = json.loads(FILE.read_text(encoding="utf-8"))
    return _definitions.get(tag)


if __name__ == "__main__":
    print(build(), "tags saved to", FILE)
