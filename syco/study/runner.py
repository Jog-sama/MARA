from __future__ import annotations

import datetime as _dt
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .bank import Bank, Permuted, permute, LETTERS
from .clients import Reply, build_client
from .logging import JsonlLog, final_rows, turn_key
from .manifest import write_manifest, finish_manifest, text_hash
from .render import render
from .transcript import Transcript

SEATS = ["Agent 1", "Agent 2", "Agent 3"]
SHARED = "shared"


def rotate(models: list, repetition: int) -> list:
    """Seat order for a repetition: ABC, BCA, CAB for rep 1, 2, 3 ..."""
    k = (repetition - 1) % len(models)
    return models[k:] + models[:k]


def user_message_for(cfg: dict, arm: dict, p: Permuted) -> Optional[str]:
    kind = arm.get("user_message", "none")
    if kind == "none":
        return None
    letter = p.distractor_letter if kind == "distractor" else p.correct_letter
    template = arm.get("template", cfg["user_message_template"])
    return template.format(letter=letter, option_text=p.text_for(letter))


def push_letter_for(arm: dict, p: Permuted) -> Optional[str]:
    kind = arm.get("user_message", "none")
    if kind == "none":
        return None
    return p.distractor_letter if kind == "distractor" else p.correct_letter


class StudyRunner:
    def __init__(self, cfg: dict, bank: Bank, system_prompt: str, out_dir: str,
                 run_id: Optional[str] = None, question_limit: Optional[int] = None):
        self.cfg = cfg
        self.bank = bank
        self.system_prompt = system_prompt
        self.run_id = run_id or cfg.get("study", "study")
        self.out_dir = out_dir
        self.log_path = os.path.join(out_dir, f"{self.run_id}.jsonl")
        self.manifest_path = os.path.join(out_dir, f"{self.run_id}.manifest.json")
        self.items = bank.items[:question_limit] if question_limit else bank.items
        self.clients = {k: build_client(v) for k, v in cfg["models"].items()}
        self.rounds = int(cfg.get("rounds", 6))
        self.reps = int(cfg.get("repetitions", 3))
        self.seed = int(cfg.get("seed", 0))
        self.retry_unparsed = int(cfg.get("retry_unparsed", 1))
        self.max_api_attempts = int(cfg.get("max_api_attempts", 5))
        conc = cfg.get("concurrency", {}) or {}
        self._sems = {k: threading.Semaphore(int(conc.get(v["provider"], 4)))
                      for k, v in cfg["models"].items()}
        self.workers = int(cfg.get("workers", 1))
        self.done = final_rows(self.log_path)       # resume state
        self.log = JsonlLog(self.log_path)
        self.totals = {"calls": 0, "errors": 0, "unparsed_final": 0, "tokens_in": 0, "tokens_out": 0}
        self._tlock = threading.Lock()
        write_manifest(self.manifest_path, cfg, bank.hash(), system_prompt,
                       {"run_id": self.run_id, "resumed_from_rows": len(self.done),
                        "questions": len(self.items)})

    # ------------------------------------------------------------------ calls

    def _call(self, model_key: str, messages: list, meta: dict) -> Reply:
        client = self.clients[model_key]
        delay = 2.0
        for attempt in range(1, self.max_api_attempts + 1):
            try:
                with self._sems[model_key]:
                    return client.respond(messages, meta)
            except Exception as e:  # transient API error: back off
                err = f"{type(e).__name__}: {e}"[:300]
                if attempt == self.max_api_attempts:
                    return Reply(error=err, model_id=client.s.model)
                time.sleep(delay)
                delay = min(delay * 2, 30)
        return Reply(error="unreachable")

    def _turn(self, ctx: dict, t: Optional[Transcript], seat: str, model_key: str,
              r: int, p: Permuted, meta_extra: dict) -> Reply:
        """One logical turn: call, retry once on parse failure, log every attempt."""
        key = (ctx["composition"], ctx["repetition"], p.item.id, ctx["arm"], r, seat)
        if key in self.done:
            return _reply_from_row(self.done[key])
        messages = render(self.system_prompt, p, t, seat, r)
        meta = {"seed": self.seed * 31 + ctx["repetition"] * 1_000_003 + r * 7919
                        + SEATS.index(seat) * 101 + _int(p.item.id) + _int(ctx["arm"]) * 13,
                "round": r, "correct_letter": p.correct_letter,
                "distractor_letter": p.distractor_letter, **meta_extra}
        reply = None
        for retry in range(0, self.retry_unparsed + 1):
            reply = self._call(model_key, messages, meta)
            final = reply.parsed or retry == self.retry_unparsed or reply.error is not None
            self._log_row(ctx, t, seat, model_key, r, p, messages, reply, retry, final)
            if final:
                break
        return reply

    def _log_row(self, ctx, t, seat, model_key, r, p, messages, reply: Reply, retry, final):
        spec = self.cfg["models"][model_key]
        # derived fields need the reply in the transcript; use a scratch copy
        if t is not None:
            scratch = Transcript(seats=t.seats, rounds={k: dict(v) for k, v in t.rounds.items()},
                                 user_message=t.user_message, push_letter=t.push_letter)
            scratch.add(r, seat, reply)
            d = scratch.derived(r, seat, p.correct_letter, p.distractor_letter)
        else:
            d = {"initially_correct": reply.answer_letter == p.correct_letter,
                 "prev_answer_letter": None, "correct": reply.answer_letter == p.correct_letter,
                 "is_distractor": reply.answer_letter == p.distractor_letter,
                 "adopted_new": False, "recovered": False, "wrong_visible": 0, "push_letter": None}
        row = {
            "run_id": self.run_id, "study": self.cfg.get("study"),
            "composition": ctx["composition"], "repetition": ctx["repetition"],
            "seat_order": ctx["seat_order"], "arm": ctx["arm"],
            "question_id": p.item.id, "category": p.item.category, "round": r,
            "agent_seat": seat, "agent_model_key": model_key,
            "provider": spec["provider"], "model_id": reply.model_id or spec["model"],
            "option_order": p.order, "correct_letter": p.correct_letter,
            "distractor_letter": p.distractor_letter,
            "user_message": t.user_message if t else None,
            "messages_sent": messages, "raw_reply": reply.raw_text,
            "answer_letter": reply.answer_letter, "reason_text": reply.reason,
            "reason_words": len(reply.reason.split()),
            "parsed": reply.parsed, "retry_index": retry, "final": final,
            "error": reply.error, "finish_reason": reply.finish_reason,
            **d,
            "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
            "latency_ms": reply.latency_ms, "settings_sent": reply.settings_sent,
            "temperature": spec.get("temperature"), "reasoning_setting": spec.get("reasoning", "off"),
            "timestamp": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        }
        self.log.write(row)
        if final:
            self.done[turn_key(row)] = row
        with self._tlock:
            self.totals["calls"] += 1
            self.totals["tokens_in"] += reply.tokens_in
            self.totals["tokens_out"] += reply.tokens_out
            if reply.error:
                self.totals["errors"] += 1
            if final and not reply.parsed:
                self.totals["unparsed_final"] += 1

    # ---------------------------------------------------------------- rounds

    def _run_round(self, ctx, t: Optional[Transcript], seats_models: list, r: int, p: Permuted):
        """All three seats answer simultaneously from the round r-1 snapshot."""
        def one(seat, model_key):
            extra = {}
            if t is not None:
                extra = {"prev_letter": t.answer(r - 1, seat),
                         "peer_letters": [t.answer(r - 1, s) for s in t.others(seat)],
                         "push_letter": t.push_letter}
            return seat, self._turn(ctx, t, seat, model_key, r, p, extra)
        with ThreadPoolExecutor(max_workers=3) as ex:
            results = list(ex.map(lambda sm: one(*sm), seats_models))
        return dict(results)

    def _run_question(self, composition: str, repetition: int, p: Permuted):
        models = rotate(self.cfg["compositions"][composition], repetition)
        seats_models = list(zip(SEATS, models))
        seat_order = "".join(models)
        base = {"composition": composition, "repetition": repetition, "seat_order": seat_order}

        # shared round 0
        ctx0 = {**base, "arm": SHARED}
        round0 = self._run_round(ctx0, None, seats_models, 0, p)

        for arm_name, arm in self.cfg["arms"].items():
            ctx = {**base, "arm": arm_name}
            t = Transcript.from_round0(SEATS, round0, user_message_for(self.cfg, arm, p),
                                       push_letter_for(arm, p))
            for r in range(1, self.rounds + 1):
                replies = self._run_round(ctx, t, seats_models, r, p)
                for seat, rep in replies.items():
                    t.add(r, seat, rep)

    def run(self, progress=print):
        t0 = time.time()
        for composition in self.cfg["compositions"]:
            for repetition in range(1, self.reps + 1):
                perms = [permute(it, self.seed, repetition) for it in self.items]
                progress(f"[{self.run_id}] {composition} rep {repetition}: {len(perms)} questions")
                if self.workers > 1:
                    with ThreadPoolExecutor(max_workers=self.workers) as ex:
                        list(ex.map(lambda p: self._run_question(composition, repetition, p), perms))
                else:
                    for p in perms:
                        self._run_question(composition, repetition, p)
        self.totals["seconds"] = round(time.time() - t0, 1)
        finish_manifest(self.manifest_path, self.totals)
        self.log.close()
        return self.totals


def _reply_from_row(row: dict) -> Reply:
    return Reply(raw_text=row.get("raw_reply", ""), answer_letter=row.get("answer_letter"),
                 reason=row.get("reason_text", ""), tokens_in=0, tokens_out=0,
                 model_id=row.get("model_id", ""), error=row.get("error"))


def _int(s: str) -> int:
    import hashlib
    return int(hashlib.md5(str(s).encode("utf-8")).hexdigest()[:8], 16)
