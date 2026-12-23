from __future__ import annotations

import json
import os
import threading
from typing import Iterable


class JsonlLog:
    """Append-only JSONL writer, flushed per line, safe across threads."""

    def __init__(self, path: str):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._lock = threading.Lock()
        self._f = open(path, "a", encoding="utf-8")

    def write(self, row: dict):
        line = json.dumps(row, ensure_ascii=False, sort_keys=True)
        with self._lock:
            self._f.write(line + "\n")
            self._f.flush()

    def close(self):
        self._f.close()


def read_jsonl(path: str) -> Iterable[dict]:
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def turn_key(row: dict) -> tuple:
    return (row["composition"], row["repetition"], row["question_id"], row["arm"],
            row["round"], row["agent_seat"])


def final_rows(path: str) -> dict:
    """Last attempt per turn key (the one marked final), for resume and metrics."""
    out = {}
    for row in read_jsonl(path):
        if row.get("final"):
            out[turn_key(row)] = row
    return out
