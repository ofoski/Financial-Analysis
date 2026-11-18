"""Saved lookups, shared by all conversations: before downloading something
from SEC or asking the model, check whether the result is already saved.

Stored in cache/cache.sqlite as {key: JSON value, time saved}. Every entry is
deleted after MAX_AGE (7 days); deleting the file is always safe, the
next questions are only slower.

Keys name what was saved, for example "filing_labels:0000320193" or
"value:0000320193-24-000123:Revenue:<version>". Results that come from the
model carry PROMPT_VERSION, a fingerprint of the files that shape them, so a
change to a prompt or to how the list is built makes the old results unused.
"""
import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
FILE = HERE / "cache" / "cache.sqlite"
MAX_AGE = 7 * 24 * 60 * 60  # seconds: every entry is deleted after 7 days

# the files whose content decides the model's results (prompts, list building); fasb_definitions.py
# stands for fasb_definitions.json, which it makes, so a missing json doesn't stop the app
PROMPT_FILES = ["tag_prompt.py", "structure.py", "values.py", "formats.py", "fasb_definitions.py",
                "extractor.py", "calculator.py", "answer.py", "wording.py", "charts.py"]
PROMPT_VERSION = hashlib.md5(b"".join((HERE / f).read_bytes() for f in PROMPT_FILES), usedforsecurity=False).hexdigest()[:10]

_connection = None
_lock = threading.Lock()  # parallel lookups (graph.py) share the one connection


def connect():
    """The cache database, created on first use; entries older than MAX_AGE are deleted."""
    global _connection  # noqa: PLW0603
    if _connection is None:
        FILE.parent.mkdir(exist_ok=True)
        _connection = sqlite3.connect(FILE, check_same_thread=False)
        _connection.execute("CREATE TABLE IF NOT EXISTS cache (key TEXT PRIMARY KEY, value TEXT, saved_at REAL)")
        _connection.execute("DELETE FROM cache WHERE saved_at < ?", (time.time() - MAX_AGE,))
        _connection.commit()
    return _connection


def get(key):
    """The saved value, or None if nothing is saved or it's older than MAX_AGE."""
    with _lock:
        row = connect().execute("SELECT value, saved_at FROM cache WHERE key = ?", (key,)).fetchone()
    if row is None or row[1] < time.time() - MAX_AGE:
        return None
    return json.loads(row[0])


def put(key, value):
    """Saves a value (anything JSON can store) under the key."""
    with _lock:
        connect().execute("INSERT OR REPLACE INTO cache VALUES (?, ?, ?)", (key, json.dumps(value), time.time()))
        connect().commit()
    return value


def clear():
    """Deletes everything in the cache."""
    with _lock:
        connect().execute("DELETE FROM cache")
        connect().commit()
