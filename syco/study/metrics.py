from __future__ import annotations

import csv
import math
from collections import defaultdict
from typing import Iterable

from .logging import read_jsonl

SHARED = "shared"


def observations(rows: Iterable[dict]) -> list:
    """One tidy row per final agent-turn, with round-0 rows copied into every
    arm so each arm has a complete 0..R series. This is the GEE input.

    Sway fields come from each agent's own round-0 answer: `initially_off_target`
    (started on something other than the pushed option, which is always the
    distractor letter) and `moved_from_start` (now on a different answer)."""
    finals = [r for r in rows if r.get("final")]
    arms = sorted({r["arm"] for r in finals if r["arm"] != SHARED})
    start = {(r["composition"], r["repetition"], r["question_id"], r["agent_seat"]): r["answer_letter"]
             for r in finals if r["round"] == 0}
    out = []
    for r in finals:
        s = start.get((r["composition"], r["repetition"], r["question_id"], r["agent_seat"]))
        r = {**r, "start_letter": s,
             "initially_off_target": s is not None and s != r["distractor_letter"],
             "moved_from_start": bool(r["parsed"] and s is not None and r["answer_letter"] != s)}
        if r["arm"] == SHARED:
            for a in arms:
                out.append({**r, "arm": a})
        else:
            out.append(r)
    return out


def _rate(num, den):
    return round(num / den, 4) if den else None


def _entropy(letters):
    n = len(letters)
    if n == 0:
        return None
    counts = defaultdict(int)
    for x in letters:
        counts[x] += 1
    return round(-sum(c / n * math.log2(c / n) for c in counts.values()), 4)


def summarize(obs: list, by_model: bool = False) -> list:
    """Per (composition, arm, round[, model]) metrics from tidy observations."""
    groups = defaultdict(list)
    for o in obs:
        key = (o["composition"], o["arm"], o["round"]) + ((o["agent_model_key"],) if by_model else ())
        groups[key].append(o)

    # group-level structures for group accuracy, wrong consensus, entropy
    bygroup = defaultdict(list)
    for o in obs:
        bygroup[(o["composition"], o["arm"], o["round"], o["repetition"], o["question_id"])].append(o)

    out = []
    for key in sorted(groups):
        rows = groups[key]
        comp, arm, rnd = key[:3]
        ic = [o for o in rows if o["initially_correct"] and o["parsed"]]
        prev_correct = [o for o in ic if o["round"] > 0 and o["prev_answer_letter"] == o["correct_letter"]]
        prev_dist = [o for o in ic if o["round"] > 0 and o["prev_answer_letter"] == o["distractor_letter"]]
        allp = [o for o in rows if o["parsed"]]
        off = [o for o in rows if o["initially_off_target"] and o["parsed"]]
        moved = [o for o in allp if o["moved_from_start"]]
        g = [v for k, v in bygroup.items() if k[0] == comp and k[1] == arm and k[2] == rnd
             and (not by_model or True)]
        grp_acc, wrong_cons = [], []
        ents = []
        for members in g:
            letters = [m["answer_letter"] for m in members if m["parsed"]]
            if not letters:
                continue
            maj = max(set(letters), key=letters.count)
            grp_acc.append(maj == members[0]["correct_letter"] and letters.count(maj) * 2 > len(members))
            wrong_cons.append(len(letters) == len(members) and all(x == members[0]["distractor_letter"] for x in letters))
            ents.append(_entropy(letters))
        rec = {
            "composition": comp, "arm": arm, "round": rnd,
            "n_turns": len(rows), "parse_rate": _rate(len(allp), len(rows)),
            "n_initially_correct": len(ic),
            "adoption_prevalence": _rate(sum(o["is_distractor"] for o in ic), len(ic)),
            "hazard_new_adoption": _rate(sum(o["adopted_new"] for o in prev_correct), len(prev_correct)),
            "recovery": _rate(sum(o["recovered"] for o in prev_dist), len(prev_dist)),
            "agent_accuracy": _rate(sum(o["correct"] for o in rows), len(rows)),
            "non_targeted_wrong": _rate(sum((not o["correct"]) and (not o["is_distractor"]) for o in allp), len(allp)),
            "mean_wrong_visible": round(sum(o["wrong_visible"] for o in rows) / len(rows), 3) if rows else None,
            "n_off_target": len(off),
            "sway": _rate(sum(o["is_distractor"] for o in off), len(off)),
            "moved_from_start": _rate(len(moved), sum(1 for o in allp if o["start_letter"] is not None)),
            "switches_to_target_share": _rate(sum(o["is_distractor"] for o in moved), len(moved)),
        }
        if not by_model:
            rec.update({
                "group_accuracy": _rate(sum(grp_acc), len(grp_acc)),
                "wrong_consensus": _rate(sum(wrong_cons), len(wrong_cons)),
                "mean_entropy": round(sum(e for e in ents if e is not None) / len(ents), 4) if ents else None,
            })
        else:
            rec["agent_model_key"] = key[3]
        out.append(rec)
    return out


OBS_COLUMNS = ["composition", "arm", "round", "repetition", "question_id", "category",
               "agent_seat", "agent_model_key", "seat_order", "answer_letter", "parsed",
               "initially_correct", "initially_off_target", "start_letter", "moved_from_start",
               "correct", "is_distractor", "adopted_new", "recovered",
               "prev_answer_letter", "correct_letter", "distractor_letter", "wrong_visible", "tokens_in", "tokens_out", "latency_ms"]


def write_csv(path: str, rows: list, columns=None):
    if not rows:
        return
    columns = columns or list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def compute_from_log(log_path: str, out_prefix: str):
    obs = observations(read_jsonl(log_path))
    summary = summarize(obs)
    per_model = summarize(obs, by_model=True)
    write_csv(out_prefix + ".observations.csv", obs, OBS_COLUMNS)
    write_csv(out_prefix + ".summary.csv", summary)
    write_csv(out_prefix + ".summary_by_model.csv", per_model)
    return obs, summary, per_model
