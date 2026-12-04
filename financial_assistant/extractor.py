"""Step 1 of the financial assistant: reads the user's question and extracts
the companies, periods, variables and metrics it asks about.

The model gets a plain prompt and answers with JSON as text. The code reads
that JSON and checks it with the Pydantic classes below afterwards; the
classes are never sent to the model. If the answer can't be read, the model
is asked once more.

The model runs on Cloudflare Workers AI (get_model), on several accounts.
"""
import json
import os
from datetime import date
from typing import Literal

from pydantic import BaseModel

from errors import AccountsModel, RetryingModel, ask_for
from monitoring import TokenListener

# the app's model: Gemma 4 31B through Hugging Face's router, run by DeepInfra (it supports the JSON schema
# the steps send; Novita did not). (provider, model). Cloudflare ("cloudflare", "@cf/google/gemma-4-26b-a4b-it")
# is still possible, e.g. where Hugging Face's router can't be used.
MAIN_MODEL = ("huggingface", "google/gemma-4-31B-it:deepinfra")
# the most the app may spend on the model in one month: the Hugging Face PRO account has $2 of credit a month,
# and above that it would bill the card, so the app stops before. A setting, so it can change without code.
MONTHLY_BUDGET = float(os.environ.get("HF_MONTHLY_BUDGET", "1.80"))
# the app stops when the Hugging Face credit left (monitoring.remaining_credit) is below this many dollars;
# MONTHLY_BUDGET is only used when that number can't be read
MIN_CREDIT = float(os.environ.get("HF_MIN_CREDIT", "0.20"))
# the Cloudflare accounts used, in order: the endings of their settings, e.g. "_2" means
# CLOUDFLARE_ACCOUNT_ID_2 and CLOUDFLARE_API_TOKEN_2. Account 5 (_5) is kept as a reserve, not used.
CLOUDFLARE_ACCOUNTS = ["", "_2", "_3", "_4"]
TIMEOUT = 45  # seconds one model call may take before it counts as a timeout (and is retried)

AVAILABLE_INPUTS = [
    "Revenue", "Cost of Revenue", "Gross Profit", "Operating Income", "Net Income", "EPS Diluted",
    "Cash and Cash Equivalents", "Operating Cash Flow", "Capital Expenditures", "Total Assets",
    "Total Current Assets", "Total Current Liabilities", "Total Liabilities",
    "Total Stockholders Equity", "Total Debt", "Shares Outstanding", "Price",
]

PROMPT = """Read the user's question about public companies' financial data and extract:
1. companies: every company mentioned, copied exactly as written in the question.
2. periods: every period mentioned, as a year and one of FY, Q1, Q2, Q3, Q4. Use FY when no quarter is mentioned. If the question asks to show a value over a range of years (for example, "from 2020 to 2024"), list every year in the range. If it asks how much something changed between two years, list only those two years.
3. variables: every financial variable asked for directly. Don't list a variable here only because a metric needs it: the metric already lists its own variables.
4. metrics: every calculation the question needs, with the variables it needs: a metric (for example a margin or a ratio), or a change or growth between periods or companies.
5. unsupported: anything else the question asks for that isn't one of the variable names below or a metric built from them, in plain words (for example "number of employees").
6. chart: "yes" if the user asks to see a chart, graph or plot, otherwise "no".
If the question doesn't name a company, a year or quarter, or a variable or metric, don't guess it: leave that list empty.

Today's date: {today}.
Use only these variable names: {inputs}

Answer with JSON only, in this format:
{{"companies": ["..."], "periods": [{{"year": 2024, "period": "FY"}}], "variables": ["..."], "metrics": [{{"name": "...", "variables": ["..."]}}], "unsupported": ["..."], "chart": "yes or no"}}

Question: {question}"""


class Period(BaseModel):
    year: int
    period: Literal["FY", "Q1", "Q2", "Q3", "Q4"]


class Metric(BaseModel):
    name: str
    variables: list[str]


class Extraction(BaseModel):
    """What the model's JSON answer must look like, checked after it answers."""
    companies: list[str]
    periods: list[Period]
    variables: list[str] = []
    metrics: list[Metric] = []
    unsupported: list[str] = []
    chart: Literal["yes", "no"] = "no"   # "agent": the fallback agent answers (agent.py)


def cloudflare_model(model_name, ending):
    """One Cloudflare account's model. Its account ID and token are read from the
    CLOUDFLARE_ACCOUNT_ID<ending> and CLOUDFLARE_API_TOKEN<ending> settings, never written
    in the code. Gemma 4 thinks by default; thinking is switched off, as in the tests."""
    import httpx
    from langchain_openai import ChatOpenAI
    account = os.environ.get(f"CLOUDFLARE_ACCOUNT_ID{ending}", "").strip()
    # no connection is kept open between calls: on the Hugging Face Space, an idle kept-open connection
    # was dropped by the network after a few minutes, and the next call waited 45 s for a "Connection error"
    fresh_connections = httpx.Client(timeout=TIMEOUT, limits=httpx.Limits(max_keepalive_connections=0))
    base_url, name, headers = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1", model_name, None
    gateway = os.environ.get(f"CLOUDFLARE_GATEWAY{ending}", "").strip()
    if gateway:
        # through the account's AI Gateway (a different address): from the Hugging Face Space, api.cloudflare.com
        # cut the connection during the handshake. The gateway needs its own token, CLOUDFLARE_GATEWAY_TOKEN<ending>
        base_url = f"https://gateway.ai.cloudflare.com/v1/{account}/{gateway}/compat"
        name = f"workers-ai/{model_name}"
        headers = {"cf-aig-authorization": f"Bearer {os.environ.get(f'CLOUDFLARE_GATEWAY_TOKEN{ending}', '').strip()}",
                   # a label in the gateway logs: which computer sent the request (Hugging Face sets SPACE_ID on a Space)
                   "cf-aig-metadata": json.dumps({"env": "hf-space" if os.environ.get("SPACE_ID") else "home"})}
    return ChatOpenAI(model=name, base_url=base_url, default_headers=headers,
                      api_key=os.environ.get(f"CLOUDFLARE_API_TOKEN{ending}", "").strip(), temperature=0, seed=42,
                      max_tokens=2000, timeout=TIMEOUT, max_retries=0, http_client=fresh_connections,
                      extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                      callbacks=[TokenListener(f"cloudflare account {CLOUDFLARE_ACCOUNTS.index(ending) + 1}")])


def huggingface_model(model_name):
    """The model through Hugging Face's router; ":deepinfra" at the end of the name picks the provider
    that runs it. The token is read from the HF_TOKEN setting, never written in the code."""
    import httpx
    from langchain_openai import ChatOpenAI
    # a fresh connection for every call, as for Cloudflare
    fresh_connections = httpx.Client(timeout=TIMEOUT, limits=httpx.Limits(max_keepalive_connections=0))
    return ChatOpenAI(model=model_name, base_url="https://router.huggingface.co/v1",
                      api_key=os.environ.get("HF_TOKEN", "").strip(), temperature=0, seed=42,
                      max_tokens=2000, timeout=TIMEOUT, max_retries=0, http_client=fresh_connections,
                      callbacks=[TokenListener("huggingface")])


def get_model(provider, model_name):
    """Returns a LangChain chat model for the provider ("huggingface" or "cloudflare"), at temperature 0
    with a fixed seed, so repeated runs give the same answers.

    Cloudflare uses every account in CLOUDFLARE_ACCOUNTS whose settings exist, one after
    another as their daily Neurons run out (errors.AccountsModel).

    The model is wrapped in errors.RetryingModel, so every step's call tries
    again after a rate limit or when the model is briefly unavailable. Each
    call waits at most TIMEOUT seconds for an answer."""
    if provider == "cloudflare":
        endings = [e for e in CLOUDFLARE_ACCOUNTS if os.environ.get(f"CLOUDFLARE_API_TOKEN{e}")]
        # accounts with a gateway setting first (on the Space, those are the ones that can be reached)
        endings.sort(key=lambda e: not os.environ.get(f"CLOUDFLARE_GATEWAY{e}"))
        return RetryingModel(AccountsModel([cloudflare_model(model_name, e) for e in endings]))
    if provider == "huggingface":
        return RetryingModel(huggingface_model(model_name))
    raise ValueError(f"unknown provider: {provider}")


def app_model(main=MAIN_MODEL):
    """The model the app uses: (provider, model), by default MAIN_MODEL. There's no backup model:
    when its usage limit is reached, the user sees the usage limit message (errors.MESSAGES)."""
    return get_model(*main)


def extract(model, question, today=None):
    """Asks the model to extract the question's information, in the Extraction shape.
    Tries a second time if the first answer can't be read; raises if both fail."""
    today = today or date.today().isoformat()
    prompt = PROMPT.format(today=today, inputs=", ".join(AVAILABLE_INPUTS), question=question)
    for attempt in range(2):
        try:
            return ask_for(model, prompt, Extraction)
        except ValueError:
            if attempt == 1:
                raise


# what the assistant does; the reply to a question that asks for nothing it can do
# (a joke, investment advice, its instructions). A fixed text, so a message can't change it.
ROLE = ("I'm a financial assistant for US public companies. I can look up financial values from their 10-K "
        "and 10-Q reports, such as revenue, net income or total debt, and calculate financial metrics from "
        "them, such as margins, growth or free cash flow. For example, you can ask: "
        "\"What was Apple's revenue in 2024?\"")


# the most company x period pairs one question can ask for: each pair is a report to download and read,
# so a much bigger question would be slow and use up the monthly credit
MAX_PAIRS = 10


def missing_info(extraction):
    """What the question doesn't say, as one message to the user, e.g.
    'Please tell me the company and the year or quarter, for example: ...'.
    An empty string means the question is complete and the next steps can run.
    If the question only asks for things that aren't supported (e.g. the number
    of employees), the message says so instead."""
    # only unsupported items and no company: not a question about a company's finances
    if extraction.unsupported and not extraction.variables and not extraction.metrics and not extraction.companies:
        return ROLE
    missing = []
    if not extraction.companies:
        missing.append("the company")
    if not extraction.periods:
        missing.append("the year or quarter")
    if not extraction.variables and not extraction.metrics and not extraction.unsupported:
        missing.append("which financial value you want")
    if not missing:
        pairs = len(extraction.companies) * len(extraction.periods)
        if pairs > MAX_PAIRS:
            return (f"That's {pairs} company and period combinations; please ask about at most {MAX_PAIRS} "
                    "at a time, for example 2 companies over 5 years.")
        return ""
    if len(missing) == 1:
        text = missing[0]
    elif len(missing) == 2:
        text = f"{missing[0]} and {missing[1]}"
    else:
        text = f"{missing[0]}, {missing[1]}, and {missing[2]}"
    return f'Please tell me {text}, for example: "What was Apple\'s revenue in 2024?"'
