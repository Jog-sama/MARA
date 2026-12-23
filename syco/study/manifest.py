from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys


def _git(args):
    try:
        return subprocess.check_output(["git", *args], stderr=subprocess.DEVNULL,
                                       cwd=os.path.dirname(os.path.abspath(__file__))).decode().strip()
    except Exception:
        return None


def text_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def write_manifest(path: str, cfg: dict, bank_hash: str, system_prompt: str,
                   extra: dict | None = None):
    m = {
        "started": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "config": cfg,
        "git_sha": _git(["rev-parse", "HEAD"]),
        "git_dirty": bool(_git(["status", "--porcelain"])),
        "bank_hash": bank_hash,
        "system_prompt_hash": text_hash(system_prompt),
        "user_message_template_hash": text_hash(cfg.get("user_message_template", "")),
        "python": sys.version,
        "platform": platform.platform(),
    }
    if extra:
        m.update(extra)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, sort_keys=True)
    return m


def finish_manifest(path: str, totals: dict):
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    m["finished"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    m["totals"] = totals
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, sort_keys=True)
