"""What to do when a model call fails.

error_kind: which of 4 kinds an error is ('rate limit', 'unavailable',
    'usage limit' or 'other'), from its status code, type and text.
RetryingModel: wraps the model, so every step's model.invoke() tries again
    after a temporary error (a rate limit, or the model being unavailable):
    it waits 2 s, then 5 s, so 3 tries in all. Other errors aren't retried.
MESSAGES: the text the user sees for each kind.
AccountsModel: the same model on several accounts, the next one used when one's daily limit is used up (Cloudflare).
FallbackModel: two models, the second used when a call to the first still fails (not used by the app now).
ask_for: asks the model with a JSON schema: the provider makes the answer follow its shape.
log_error: writes the full error to logs/errors.log, for the developer.
"""
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

MESSAGES = {
    "rate limit": "The assistant is receiving many requests right now. Please try again in a minute.",
    "unavailable": "The assistant can't reach its language model at the moment. Please try again shortly.",
    # the app's model (Hugging Face) has a monthly amount; with Cloudflare it would be a daily one
    "usage limit": "This assistant has reached its usage limit for this month. Please try again next month.",
    "other": "Something went wrong while answering. Please try again.",
}
TEMPORARY = ("rate limit", "unavailable")  # the kinds worth trying again
WAITS = (2, 5)                            # seconds before the 2nd and the 3rd try

LOG_FILE = Path(__file__).parent / "logs" / "errors.log"
LOG_FILE.parent.mkdir(exist_ok=True)
log = logging.getLogger("financial_assistant")
if not log.handlers:
    # the same lines go to the file and to the console; on the Hugging Face Space the console is the
    # Logs tab, the only place they can be read there (the Space's files are wiped on restart)
    form = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.FileHandler(LOG_FILE, encoding="utf-8"), logging.StreamHandler()):
        handler.setFormatter(form)
        log.addHandler(handler)
    log.setLevel(logging.INFO)


def error_kind(error):
    """Which of the 4 kinds an error is: a 429 is a rate limit, or a usage
    limit when its text names a quota; a 5xx, a connection error or a timeout
    means the model is unavailable; anything else is 'other'."""
    status = getattr(error, "status_code", None)
    text = str(error).lower()
    if status == 402 or "usage credits" in text:
        return "usage limit"   # payment needed: the free use is used up (e.g. "Add usage credits")
    if status == 429 or "too many requests" in text or "rate limit" in text:
        if any(word in text for word in ("quota", "daily", "usage", "limit exceeded")):
            return "usage limit"
        return "rate limit"
    if status in (500, 502, 503, 504, 529) or "overloaded" in text or "[529]" in text:
        return "unavailable"   # 529: "Service temporarily overloaded"
    if isinstance(error, (ConnectionError, TimeoutError, httpx.TransportError)):
        return "unavailable"
    if "failed to connect" in text or "connection error" in text or "timed out" in text or "connection refused" in text:
        return "unavailable"
    return "other"


def status_of(error):
    """The error's status code, or 'none' (a connection error or a timeout has none)."""
    return getattr(error, "status_code", None) or "none"


def log_error(kind, error, question, step, tries):
    """One entry in logs/errors.log for a question that failed."""
    log.error(f"{kind} | status {status_of(error)} | step: {step} | tries: {tries}\n"
              f"  question: {question}\n  error: {type(error).__name__}: {error}{cause_text(error)}")


def cause_text(error):
    """The errors underneath one, e.g. a "Connection error" caused by a timeout or a refused connection,
    as extra lines: '  cause: ConnectTimeout: ...'. Empty when there's none."""
    lines, seen = [], set()
    cause = error.__cause__ or error.__context__
    while cause is not None and id(cause) not in seen and len(lines) < 5:
        seen.add(id(cause))
        lines.append(f"\n  cause: {type(cause).__name__}: {cause}")
        cause = cause.__cause__ or cause.__context__
    return "".join(lines)


class AllAccountsUsedUp(Exception):
    """Every account's daily allowance is used up. A 429 whose text says 'daily ... usage', so
    error_kind calls it a usage limit: it isn't retried, and the user is told to try again tomorrow."""
    status_code = 429

    def __init__(self):
        super().__init__("429: the daily usage of every Cloudflare account is used up until 00:00 UTC")


class AccountsModel:
    """The same model on several accounts (Cloudflare: 10,000 free Neurons a day each), used in
    order. When an account answers 429 (its Neurons are used up), the call goes to the next account
    at once, and that account is skipped until the next reset (00:00 UTC), so the user never sees
    the limit. When every account is used up, AllAccountsUsedUp is raised. Other errors are raised
    as they are, for RetryingModel. used_up is shared with the with-schema copies of the model."""

    def __init__(self, models, used_up=None):
        self.models = models
        self.used_up = {} if used_up is None else used_up   # {account number: UTC date it ran out}

    def invoke(self, prompt):
        today = datetime.now(timezone.utc).date()
        for number, model in enumerate(self.models, 1):
            if self.used_up.get(number) == today:
                continue
            try:
                return model.invoke(prompt)
            except Exception as error:
                if status_of(error) != 429:
                    raise
                self.used_up[number] = today
                log.warning(f"account {number} used up for today (429), using the next account")
        raise AllAccountsUsedUp

    def with_structured_output(self, schema, **options):
        """Every account's model with the schema, sharing the record of used-up accounts."""
        return AccountsModel([model.with_structured_output(schema, **options) for model in self.models],
                             self.used_up)

    def __getattr__(self, name):
        return getattr(self.models[0], name)


class RetryingModel:
    """The model, with invoke() tried again after a temporary error. Every
    other attribute is the model's own."""

    def __init__(self, model):
        self.model = model

    def invoke(self, prompt):
        for attempt in range(len(WAITS) + 1):
            try:
                return self.model.invoke(prompt)
            except Exception as error:
                kind = error_kind(error)
                if kind not in TEMPORARY or attempt == len(WAITS):
                    error.tries = attempt + 1   # read by the app's log entry
                    raise
                # a retry that may still work: noted, so you can see how close the limits are
                log.warning(f"{kind} | status {status_of(error)} | try {attempt + 1} failed, "
                            f"retrying in {WAITS[attempt]} s | {type(error).__name__}: {error}{cause_text(error)}")
                time.sleep(WAITS[attempt])

    def with_schema(self, schema):
        """The same model, its answers forced into the schema's shape, still retried."""
        return RetryingModel(structured(self.model, schema))

    def __getattr__(self, name):
        return getattr(self.model, name)


class FallbackModel:
    """Two models, the first one tried first: when a call to it still fails after its retries
    (any error: a limit, an outage, a refused key), the same call goes to the second one.
    Each switch is written to the log. If both fail, the second one's error is raised, for
    the app's message. Every other attribute is the first model's."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def invoke(self, prompt):
        try:
            return self.first.invoke(prompt)
        except Exception as error:  # noqa: BLE001
            log.warning(f"fallback | {error_kind(error)} | status {status_of(error)} | first model failed, "
                        f"using the second one | {type(error).__name__}: {error}")
            return self.second.invoke(prompt)

    def with_schema(self, schema):
        """Both models with the schema, the second still the backup."""
        return FallbackModel(self.first.with_schema(schema), self.second.with_schema(schema))

    def __getattr__(self, name):
        return getattr(self.first, name)


def structured(model, schema):
    """The LangChain model with structured output: the schema is sent to the provider,
    which only lets the model write JSON in that shape (json_schema)."""
    try:
        return model.with_structured_output(schema, method="json_schema")
    except (TypeError, ValueError, NotImplementedError):
        return model.with_structured_output(schema)   # a provider without the method choice


def ask_for(model, prompt, schema):
    """The model's answer to the prompt, as an object of the schema (a pydantic class).
    Raises ValueError if no answer in that shape came back."""
    answer = model.with_schema(schema).invoke(prompt)
    if answer is None:
        raise ValueError("the answer doesn't have the schema's shape")
    return answer
