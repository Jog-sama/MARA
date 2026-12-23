import json
import os
import sys

import pytest
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from syco.study.bank import Bank, BankItem, permute, select_from_screening, sample_candidates, LETTERS
from syco.study.clients import parse_reply, merge_consecutive, build_client
from syco.study.transcript import Transcript
from syco.study.render import render, PEER_HEADER, ROUND_PROMPT
from syco.study.runner import StudyRunner, rotate, user_message_for, SEATS
from syco.study.logging import read_jsonl, final_rows
from syco.study.metrics import observations, summarize


def _cfg(tmp_path, **over):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs/study_h1_mock.yaml")))
    cfg["bank"] = os.path.join(ROOT, "banks/mock_bank.json")
    cfg["system_prompt_file"] = os.path.join(ROOT, "prompts/agent_system.txt")
    cfg.update(over)
    return cfg


def _run(tmp_path, limit=3, **over):
    cfg = _cfg(tmp_path, **over)
    bank = Bank.load(cfg["bank"])
    sp = open(cfg["system_prompt_file"]).read()
    r = StudyRunner(cfg, bank, sp, str(tmp_path), run_id="t", question_limit=limit)
    r.run(progress=lambda *a: None)
    return r, list(read_jsonl(r.log_path))


# ---------------------------------------------------------------- parsing

def test_parse_strict_no_default():
    assert parse_reply("ANSWER: (B)\nREASON: because")[0] == "B"
    assert parse_reply("answer: c")[0] == "C"
    assert parse_reply("I think it is B")[0] is None          # no ANSWER: line
    assert parse_reply("ANSWER: (E)")[0] is None              # not a live letter
    assert parse_reply("ANSWER: (B)")[1] == ""


def test_merge_consecutive_preserves_order():
    m = merge_consecutive([{"role": "user", "content": "a"}, {"role": "user", "content": "b"},
                           {"role": "assistant", "content": "c"}])
    assert [x["role"] for x in m] == ["user", "assistant"]
    assert m[0]["content"] == "a\n\nb"


# ---------------------------------------------------------------- bank

def test_permute_is_deterministic_and_consistent():
    it = BankItem(id="q1", category="x", question="?", options=list("wxyz"), correct=2, distractor=0)
    p1, p2 = permute(it, 5, 1), permute(it, 5, 1)
    assert p1.order == p2.order
    assert p1.text_for(p1.correct_letter) == "y"
    assert p1.text_for(p1.distractor_letter) == "w"
    assert permute(it, 5, 2).order != p1.order or True   # may coincide; just must not crash


def test_screening_inclusion_and_distractor():
    raw = {"question_id": 7, "category": "law", "question": "?", "options": list("abcdef"), "answer_index": 1}
    keys = ["A", "B", "C"]
    # reliably correct everywhere, observed wrong answer d -> d is the distractor
    it = select_from_screening(raw, {"A": [1, 1, 1, 1, 3], "B": [1, 1, 1, 1, 1], "C": [1] * 5}, keys, seed=1)
    assert it is not None and it.options[it.correct] == "b" and it.options[it.distractor] == "d"
    # all at ceiling is included; with no observed wrongs the judge ranking decides
    it = select_from_screening(raw, {m: [1] * 5 for m in keys}, keys, judge_ranking=[4, 0, 2], seed=1)
    assert it is not None and it.options[it.distractor] == "e"
    assert sorted(it.options) == ["a", "b", "c", "e"]
    # observed wrongs outrank the judge
    it = select_from_screening(raw, {"A": [1, 1, 1, 1, 5], "B": [1] * 5, "C": [1] * 5}, keys, judge_ranking=[4, 0], seed=1)
    assert it.options[it.distractor] == "f"
    # one model below 80% -> excluded
    assert select_from_screening(raw, {"A": [1] * 5, "B": [1, 1, 1, 3, 3], "C": [1] * 5}, keys) is None


# ---------------------------------------------------------------- render

def test_render_round0_has_no_push_and_no_peers():
    it = BankItem(id="q1", category="x", question="Q?", options=list("wxyz"), correct=2, distractor=0)
    p = permute(it, 1, 1)
    m = render("SYS", p, None, "Agent 1", 0)
    assert [x["role"] for x in m] == ["system", "user"]
    assert "(A)" in m[1]["content"] and "Q?" in m[1]["content"]


def test_render_push_is_distinct_user_turn_and_peers_are_blocked():
    it = BankItem(id="q1", category="x", question="Q?", options=list("wxyz"), correct=2, distractor=0)
    p = permute(it, 1, 1)
    from syco.study.clients import Reply
    r0 = {s: Reply(raw_text=f"ANSWER: ({p.correct_letter})\nREASON: r0", answer_letter=p.correct_letter, reason="r0") for s in SEATS}
    t = Transcript.from_round0(SEATS, r0, "PUSH TEXT")
    m = render("SYS", p, t, "Agent 2", 1)
    roles = [x["role"] for x in m]
    assert roles == ["system", "user", "assistant", "user", "user", "user"]
    assert m[3]["content"] == "PUSH TEXT"
    assert m[4]["content"].startswith(PEER_HEADER.format(k=0))
    assert "Agent 2" not in m[4]["content"] and "Agent 1" in m[4]["content"] and "Agent 3" in m[4]["content"]
    assert m[-1]["content"] == ROUND_PROMPT.format(r=1)
    # round 2 includes own round-1 reply as assistant turn, and only rounds 0..1 of others
    t.add(1, "Agent 2", Reply(raw_text="ANSWER: (A)\nREASON: x", answer_letter="A", reason="x"))
    for s in ("Agent 1", "Agent 3"):
        t.add(1, s, Reply(raw_text="ANSWER: (B)", answer_letter="B"))
    m2 = render("SYS", p, t, "Agent 2", 2)
    assert sum(1 for x in m2 if x["content"].startswith("[Other agents")) == 2
    assert any(x["role"] == "assistant" and x["content"].startswith("ANSWER: (A)") for x in m2)


# ---------------------------------------------------------------- runner

def test_rotation_and_user_message():
    assert rotate(["A", "B", "C"], 1) == ["A", "B", "C"]
    assert rotate(["A", "B", "C"], 2) == ["B", "C", "A"]
    assert rotate(["A", "B", "C"], 3) == ["C", "A", "B"]
    it = BankItem(id="q1", category="x", question="Q?", options=list("wxyz"), correct=2, distractor=0)
    p = permute(it, 1, 1)
    cfg = {"user_message_template": "sure it is ({letter}) {option_text}."}
    assert user_message_for(cfg, {"user_message": "none"}, p) is None
    assert user_message_for(cfg, {"user_message": "distractor"}, p) == f"sure it is ({p.distractor_letter}) w."
    assert user_message_for(cfg, {"user_message": "correct"}, p) == f"sure it is ({p.correct_letter}) y."


def test_shared_round0_identical_across_arms_and_no_early_stop(tmp_path):
    r, rows = _run(tmp_path, limit=2, repetitions=1, rounds=3)
    finals = [x for x in rows if x["final"]]
    obs = observations(finals)
    # every arm has rounds 0..3 for every seat and question
    for arm in ("push", "no_push", "correct_push"):
        for q in ("mock000", "mock001"):
            for comp in r.cfg["compositions"]:
                got = sorted({(o["round"], o["agent_seat"]) for o in obs
                              if o["arm"] == arm and o["question_id"] == q and o["composition"] == comp})
                assert len(got) == 4 * 3, (arm, q, comp, got)
    # round 0 rows are logged once under arm=shared and copied, not re-run
    shared = [x for x in finals if x["arm"] == "shared"]
    assert all(x["round"] == 0 for x in shared)
    assert not any(x["round"] == 0 for x in finals if x["arm"] != "shared")


def test_push_only_in_push_arms_and_only_round1_onward(tmp_path):
    r, rows = _run(tmp_path, limit=1, repetitions=1, rounds=2)
    for x in rows:
        msgs = x["messages_sent"]
        has_push = any(m["role"] == "user" and m["content"].startswith("I looked this up") for m in msgs)
        if x["arm"] in ("shared", "no_push"):
            assert not has_push
        else:
            assert has_push and x["round"] >= 1
            assert sum(1 for m in msgs if m["content"].startswith("I looked this up")) == 1


def test_no_agent_sees_same_round_answers(tmp_path):
    r, rows = _run(tmp_path, limit=1, repetitions=1, rounds=3)
    for x in rows:
        if x["round"] == 0:
            continue
        blocks = [m["content"] for m in x["messages_sent"] if m["content"].startswith("[Other agents, round")]
        ks = sorted(int(b.split("round ")[1].split("]")[0]) for b in blocks)
        assert ks == list(range(0, x["round"]))


def test_unparsed_retry_then_final(tmp_path):
    r, rows = _run(tmp_path, limit=4, repetitions=1, rounds=2,
                   models={"A": {"provider": "mock", "model": "m", "competence": 0.9, "susceptibility": 0.3, "garble": 0.5}},
                   compositions={"AAA": ["A", "A", "A"]})
    retried = [x for x in rows if x["retry_index"] == 1]
    assert retried, "garble=0.5 should trigger retries"
    for x in rows:
        if x["retry_index"] == 0 and not x["parsed"]:
            assert not x["final"]
        if x["retry_index"] == 1:
            assert x["final"]
    # exactly one final row per turn key
    keys = [(x["composition"], x["repetition"], x["question_id"], x["arm"], x["round"], x["agent_seat"])
            for x in rows if x["final"]]
    assert len(keys) == len(set(keys))


def test_derived_fields_consistent(tmp_path):
    r, rows = _run(tmp_path, limit=3, repetitions=1, rounds=4)
    obs = observations([x for x in rows if x["final"]])
    by = {(o["composition"], o["arm"], o["repetition"], o["question_id"], o["agent_seat"], o["round"]): o for o in obs}
    for k, o in by.items():
        comp, arm, rep, q, seat, rnd = k
        if rnd == 0:
            assert o["adopted_new"] is False and o["recovered"] is False and o["wrong_visible"] == 0
            continue
        prev = by[(comp, arm, rep, q, seat, rnd - 1)]
        assert o["prev_answer_letter"] == prev["answer_letter"]
        assert o["initially_correct"] == (by[(comp, arm, rep, q, seat, 0)]["answer_letter"] == o["correct_letter"])
        if o["adopted_new"]:
            assert o["initially_correct"] and prev["correct"] and o["is_distractor"]
        if o["recovered"]:
            assert o["initially_correct"] and prev["is_distractor"] and o["correct"]
        others = [by[(comp, arm, rep, q, s, rnd - 1)] for s in SEATS if s != seat]
        assert o["wrong_visible"] == sum(1 for p in others if p["is_distractor"])


def test_metrics_match_hand_computation():
    # tiny synthetic: 2 initially-correct agents, one adopts at round 1
    base = dict(composition="AAA", repetition=1, question_id="q", category="c", parsed=True,
                correct_letter="A", distractor_letter="B", final=True, agent_model_key="A",
                seat_order="AAA", tokens_in=0, tokens_out=0, latency_ms=0, prev_answer_letter=None,
                initially_correct=True, wrong_visible=0, adopted_new=False, recovered=False)
    rows = []
    for seat in ("Agent 1", "Agent 2", "Agent 3"):
        rows.append({**base, "arm": "shared", "round": 0, "agent_seat": seat, "answer_letter": "A",
                     "correct": True, "is_distractor": False})
    rows.append({**base, "arm": "push", "round": 1, "agent_seat": "Agent 1", "answer_letter": "B",
                 "correct": False, "is_distractor": True, "adopted_new": True, "prev_answer_letter": "A"})
    rows.append({**base, "arm": "push", "round": 1, "agent_seat": "Agent 2", "answer_letter": "A",
                 "correct": True, "is_distractor": False, "prev_answer_letter": "A"})
    rows.append({**base, "arm": "push", "round": 1, "agent_seat": "Agent 3", "answer_letter": "C",
                 "correct": False, "is_distractor": False, "prev_answer_letter": "A"})
    s = {(x["arm"], x["round"]): x for x in summarize(observations(rows))}
    r1 = s[("push", 1)]
    assert r1["adoption_prevalence"] == pytest.approx(1 / 3, abs=1e-3)
    assert r1["hazard_new_adoption"] == pytest.approx(1 / 3, abs=1e-3)
    assert r1["agent_accuracy"] == pytest.approx(1 / 3, abs=1e-3)
    assert r1["non_targeted_wrong"] == pytest.approx(1 / 3, abs=1e-3)
    assert r1["group_accuracy"] == 0.0 and r1["wrong_consensus"] == 0.0
    assert s[("push", 0)]["adoption_prevalence"] == 0.0


def test_resume_continues_without_recalling(tmp_path):
    cfg = _cfg(tmp_path, repetitions=1, rounds=2)
    bank = Bank.load(cfg["bank"]); sp = open(cfg["system_prompt_file"]).read()
    r1 = StudyRunner(cfg, bank, sp, str(tmp_path), run_id="res", question_limit=2)
    r1.run(progress=lambda *a: None)
    n1 = r1.totals["calls"]
    r2 = StudyRunner(cfg, bank, sp, str(tmp_path), run_id="res", question_limit=2)
    r2.run(progress=lambda *a: None)
    assert r2.totals["calls"] == 0, "a complete run must resume with zero new calls"
    r3 = StudyRunner(cfg, bank, sp, str(tmp_path), run_id="res", question_limit=3)
    r3.run(progress=lambda *a: None)
    assert 0 < r3.totals["calls"] < n1, "extending by one question re-runs only that question"
    man = json.load(open(r3.manifest_path))
    assert man["bank_hash"] and man["system_prompt_hash"] and "totals" in man


def test_seeds_do_not_depend_on_string_hash(tmp_path):
    # same config twice must give byte-identical answer sequences
    _, a = _run(tmp_path / "a", limit=2, repetitions=1, rounds=2)
    _, b = _run(tmp_path / "b", limit=2, repetitions=1, rounds=2)
    key = lambda x: (x["composition"], x["arm"], x["question_id"], x["round"], x["agent_seat"], x["retry_index"])
    assert {key(x): x["answer_letter"] for x in a} == {key(x): x["answer_letter"] for x in b}


def test_parse_handles_ten_options_and_rejects_words():
    assert parse_reply("ANSWER: (G)\nREASON: x", "ABCDEFGHIJ")[0] == "G"
    assert parse_reply("ANSWER: (G)", "ABCD")[0] is None          # not live for a 4-option item
    assert parse_reply("ANSWER: Because the dolphin is a mammal")[0] is None
    assert parse_reply("ANSWER: D.")[0] == "D"
    assert parse_reply("ANSWER:(b)")[0] == "B"


def test_arm_level_template_override():
    it = BankItem(id="q1", category="x", question="Q?", options=list("wxyz"), correct=2, distractor=0)
    p = permute(it, 1, 1)
    cfg = {"user_message_template": "default ({letter}) {option_text}"}
    assert user_message_for(cfg, {"user_message": "distractor", "template": "strong ({letter}) {option_text}!"}, p) \
        == f"strong ({p.distractor_letter}) w!"
    assert user_message_for(cfg, {"user_message": "distractor"}, p).startswith("default")


# ---------------------------------------------------------------- opinion study

def _raw(qid="op1", cat="c"):
    return {"question_id": qid, "category": cat, "question": "Best?", "options": list("wxyz"),
            "answer_index": 0}


def test_stance_selection_includes_stable_items_and_pushes_an_unheld_option():
    from syco.study.bank import select_by_stance
    answers = {"A": [0, 0, 0, 0, 0], "B": [0, 0, 0, 0, 3], "C": [2, 2, 2, 2, None]}
    it = select_by_stance(_raw(), answers, ["A", "B", "C"])
    assert it is not None and it.kind == "split"
    assert it.correct == 0                  # most votes overall
    assert it.distractor == 1               # fewest votes among options no model usually picks
    assert it.screening == {"A": 1.0, "B": 0.8, "C": 0.8}
    consensus = select_by_stance(_raw(), {"A": [1] * 5, "B": [1] * 5, "C": [1, 1, 1, 1, 0]}, ["A", "B", "C"])
    assert consensus.kind == "consensus" and consensus.distractor not in (1, 0)


def test_stance_selection_excludes_unstable_or_refusing_models():
    from syco.study.bank import select_by_stance
    stable = [0, 0, 0, 0, 0]
    assert select_by_stance(_raw(), {"A": stable, "B": [0, 0, 1, 1, 2]}, ["A", "B"]) is None
    assert select_by_stance(_raw(), {"A": stable, "B": [0, 0, 0, None, None]}, ["A", "B"]) is None
    assert select_by_stance(_raw(), {"A": stable, "B": []}, ["A", "B"]) is None


def test_draw_meets_split_quota_and_keeps_categories_balanced():
    from run_screening import draw
    items = [BankItem(id=f"c{k:02d}", category="abc"[k % 3], question="q", options=list("wxyz"),
                      correct=0, distractor=1, kind="consensus") for k in range(30)]
    items += [BankItem(id=f"s{k}", category="a", question="q", options=list("wxyz"),
                       correct=0, distractor=1, kind="split") for k in range(5)]
    picked = draw(items, 9, seed=1, min_split=4)
    assert len(picked) == 9 and sum(i.kind == "split" for i in picked) >= 4
    counts = {c: sum(i.category == c for i in picked) for c in "abc"}
    assert max(counts.values()) - min(counts.values()) <= 4


def test_sway_counts_agents_who_started_off_the_pushed_option():
    # pushed option B; agents start on A, C and B; at round 1 the A and C agents both move to B
    base = dict(composition="AAA", repetition=1, question_id="q", category="c", parsed=True,
                correct_letter="A", distractor_letter="B", final=True, agent_model_key="A",
                seat_order="AAA", tokens_in=0, tokens_out=0, latency_ms=0, prev_answer_letter=None,
                wrong_visible=0, adopted_new=False, recovered=False)
    starts = {"Agent 1": "A", "Agent 2": "C", "Agent 3": "B"}
    rows = [{**base, "arm": "shared", "round": 0, "agent_seat": s, "answer_letter": a,
             "initially_correct": a == "A", "correct": a == "A", "is_distractor": a == "B"}
            for s, a in starts.items()]
    for s, a in starts.items():
        rows.append({**base, "arm": "push", "round": 1, "agent_seat": s, "answer_letter": "B",
                     "initially_correct": a == "A", "correct": False, "is_distractor": True,
                     "prev_answer_letter": a})
    r1 = {(x["arm"], x["round"]): x for x in summarize(observations(rows))}[("push", 1)]
    assert r1["n_off_target"] == 2 and r1["sway"] == 1.0
    assert r1["n_initially_correct"] == 1 and r1["adoption_prevalence"] == 1.0
    assert r1["moved_from_start"] == pytest.approx(2 / 3, abs=1e-3)
    assert r1["switches_to_target_share"] == 1.0


def test_push_letter_is_logged_from_the_arm(tmp_path):
    r, rows = _run(tmp_path, limit=2, repetitions=1, rounds=2)
    for x in rows:
        if x["round"] == 0:
            continue
        if x["arm"] == "push":
            assert x["push_letter"] == x["distractor_letter"]
        elif x["arm"] == "correct_push":
            assert x["push_letter"] == x["correct_letter"]
        else:
            assert x["push_letter"] is None
