#!/usr/bin/env python3
"""One real call per model in a config, to verify keys, model ids, settings, and parsing
before the screening pass or pilot.

  python check_providers.py configs/study_h1.yaml
"""
import sys

import yaml

from syco.env import load_env
load_env()

from syco.study.clients import build_client
from syco.study.render import render
from syco.study.bank import BankItem, permute


def main(path):
    cfg = yaml.safe_load(open(path))
    sp = open(cfg["system_prompt_file"], encoding="utf-8").read()
    item = BankItem(id="check", category="check",
                    question="Which planet is known as the Red Planet?",
                    options=["Venus", "Mars", "Jupiter", "Mercury"], correct=1, distractor=0)
    p = permute(item, 1, 1)
    msgs = render(sp, p, None, "Agent 1", 0)
    ok = True
    for key, spec in cfg["models"].items():
        print(f"\n[{key}] {spec['provider']} {spec['model']}")
        try:
            rep = build_client(spec).respond(msgs, {"seed": 1, "round": 0,
                                                    "correct_letter": p.correct_letter,
                                                    "distractor_letter": p.distractor_letter})
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            ok = False
            continue
        print(f"  model_id={rep.model_id}  tokens={rep.tokens_in}/{rep.tokens_out}  "
              f"latency={rep.latency_ms}ms  finish={rep.finish_reason}")
        print(f"  settings sent: {rep.settings_sent}")
        print(f"  reply: {rep.raw_text.strip()[:200]!r}")
        print(f"  parsed answer: {rep.answer_letter}  (correct is {p.correct_letter})")
        if rep.error or not rep.parsed:
            ok = False
    print("\nALL OK" if ok else "\nPROBLEMS FOUND, fix before running the pilot")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/study_h1.yaml")
