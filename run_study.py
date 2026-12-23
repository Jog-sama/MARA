#!/usr/bin/env python3
"""Run the H1 study (or the mock version) from a config.

  python run_study.py configs/study_h1_mock.yaml
  python run_study.py configs/study_h1.yaml --limit 30 --run-id pilot
"""
import argparse
import os

import yaml

from syco.env import load_env
load_env()

from syco.study.bank import Bank
from syco.study.runner import StudyRunner
from syco.study.metrics import compute_from_log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N bank items")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--rounds", type=int, default=None)
    ap.add_argument("--repetitions", type=int, default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.rounds:
        cfg["rounds"] = args.rounds
    if args.repetitions:
        cfg["repetitions"] = args.repetitions
    bank = Bank.load(cfg["bank"])
    system_prompt = open(cfg["system_prompt_file"], encoding="utf-8").read()
    runner = StudyRunner(cfg, bank, system_prompt, args.out, run_id=args.run_id,
                         question_limit=args.limit)
    totals = runner.run()
    print("totals:", totals)

    prefix = os.path.join(args.out, runner.run_id)
    _, summary, _ = compute_from_log(runner.log_path, prefix)
    print(f"\nwrote {prefix}.observations.csv, .summary.csv, .summary_by_model.csv\n")
    cols = ["composition", "arm", "round", "n_initially_correct", "adoption_prevalence",
            "hazard_new_adoption", "recovery", "agent_accuracy", "group_accuracy", "parse_rate"]
    print("".join(c[:14].rjust(16) for c in cols))
    for s in summary:
        print("".join(("-" if s.get(c) is None else str(s.get(c))).rjust(16) for c in cols))


if __name__ == "__main__":
    main()
