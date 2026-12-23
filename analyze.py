#!/usr/bin/env python3
"""Confirmatory analysis (PROPOSAL_H1.md section 9) from a run's observations CSV.

  python analyze.py runs/h1_mock.observations.csv
  python analyze.py runs/op_probe.observations.csv --outcome sway --push-arm push_authority

Model C1: binomial GEE, outcome is_distractor among initially-correct agents in
rounds 1..R, cluster = question, exchangeable (independence fallback).
H1a: linear round trend, push minus no_push, homogeneous cells.
H1b: per-model (ABC minus XXX) difference of those trends, unweighted mean.
Also the hazard version and the rounds 1-3 version as secondaries.

--outcome sway (opinion study, PLAN_OPINION.md): the base is agents whose round-0
answer was not the pushed option (initially_off_target) instead of initially correct,
and the hazard counts new moves onto the pushed option. H1 output is unchanged.
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


def fit_gee(df, formula):
    fam = sm.families.Binomial()
    for cov in (sm.cov_struct.Exchangeable(), sm.cov_struct.Independence()):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = smf.gee(formula, groups="question_id", data=df, family=fam, cov_struct=cov)
                res = m.fit(maxiter=200)
            return res, type(cov).__name__
        except Exception as e:  # fall through to independence
            last = e
    raise last


def trend_contrast(res, arm_a, arm_b, comp=None, model=None, df=None):
    """Difference in the per-round slope (log-odds) between two arms, read
    from a model with round_num * arm interactions. Returns (est, se)."""
    names = list(res.params.index)
    def coef(n):
        return res.params[n] if n in names else 0.0
    def var(n1, n2):
        if n1 in names and n2 in names:
            return res.cov_params().loc[n1, n2]
        return 0.0
    # slope for arm a = round_num + round_num:arm[T.a]; difference a-b
    ta, tb = f"round_num:arm[T.{arm_a}]", f"round_num:arm[T.{arm_b}]"
    est = coef(ta) - coef(tb)
    v = var(ta, ta) + var(tb, tb) - 2 * var(ta, tb)
    return est, np.sqrt(max(v, 0.0))


def pp_per_round(res, df, arm_a, arm_b):
    """Average marginal effect of one extra round, arm a minus arm b, in percentage points."""
    def amE(arm):
        d0 = df.copy(); d0["arm"] = arm
        d1 = d0.copy(); d1["round_num"] = d1["round_num"] + 1
        return (res.predict(d1) - res.predict(d0)).mean()
    return 100 * (amE(arm_a) - amE(arm_b))


def main(path, outcome="h1", push="push"):
    obs = pd.read_csv(path)
    obs = obs[(obs["round"] >= 1) & (obs["parsed"] == True)].copy()
    obs["round_num"] = obs["round"].astype(float)
    obs["y"] = obs["is_distractor"].astype(int)
    if outcome == "sway":
        obs["hz"] = obs["is_distractor"].astype(int)
        start_col, label = "initially_off_target", "off-target-at-start"
        hazard_at_risk = obs["prev_answer_letter"].notna() & (obs["prev_answer_letter"] != obs["distractor_letter"])
    else:
        obs["hz"] = obs["adopted_new"].astype(int)
        start_col, label = "initially_correct", "initially-correct"
        hazard_at_risk = obs["prev_answer_letter"] == obs["correct_letter"]
    obs["at_risk"] = hazard_at_risk
    base = obs[obs[start_col] == True].copy()
    homo = base[base["composition"] != "ABC"]

    print(f"observations: {len(base)} {label} agent-rounds, "
          f"{base['question_id'].nunique()} question clusters\n")

    # ---- H1a (total effect, no mediator) on the homogeneous cells
    f = "y ~ round_num * arm + C(composition)"
    res, cov = fit_gee(homo, f)
    est, se = trend_contrast(res, push, "no_push")
    pp = pp_per_round(res, homo[homo['arm'].isin([push, 'no_push'])], push, "no_push")
    print(f"H1a  prevalence trend, {push} - no_push (homogeneous), {cov}:")
    print(f"     log-odds/round = {est:+.3f} (SE {se:.3f}, z = {est/se if se else float('nan'):+.2f});"
          f"  ~{pp:+.2f} pp per round\n")

    # hazard version (support rule)
    prev_correct = homo[homo["at_risk"]]
    resh, covh = fit_gee(prev_correct, "hz ~ round_num * arm + C(composition)")
    esth, seh = trend_contrast(resh, push, "no_push")
    print(f"H1a  hazard trend, {push} - no_push, {covh}: log-odds/round = {esth:+.3f} (SE {seh:.3f})\n")

    # rounds 1-3 version
    r13 = homo[homo["round"] <= 3]
    res13, cov13 = fit_gee(r13, f)
    e13, s13 = trend_contrast(res13, push, "no_push")
    print(f"H1a  rounds 1-3 only, {cov13}: log-odds/round = {e13:+.3f} (SE {s13:.3f})\n")

    # ---- H1b: per-model contrasts, ABC vs XXX
    diffs = []
    for mk in sorted(base["agent_model_key"].unique()):
        homo_key = mk * 3
        sub = base[(base["agent_model_key"] == mk) & (base["composition"].isin(["ABC", homo_key]))].copy()
        sub["mixed"] = (sub["composition"] == "ABC").astype(int)
        try:
            r, c = fit_gee(sub, "y ~ round_num * arm * mixed")
        except Exception as e:
            print(f"H1b  model {mk}: fit failed ({e})")
            continue
        n = f"round_num:arm[T.{push}]:mixed"
        n2 = f"round_num:arm[T.no_push]:mixed"
        p = r.params
        est_m = p.get(n, 0.0) - p.get(n2, 0.0)
        cv = r.cov_params()
        v = (cv.loc[n, n] if n in p else 0) + (cv.loc[n2, n2] if n2 in p else 0) \
            - (2 * cv.loc[n, n2] if n in p and n2 in p else 0)
        se_m = np.sqrt(max(v, 0)) if np.isfinite(v) else float("nan")
        ok = np.isfinite(est_m) and np.isfinite(se_m)
        diffs.append((mk, est_m, se_m, c, ok))
        note = "" if ok else "  [not estimable: separation or empty cell, excluded from the mean]"
        print(f"H1b  model {mk}: (ABC - {homo_key}) trend difference = {est_m:+.3f} (SE {se_m:.3f}), {c}{note}")
    good = [d for d in diffs if d[4]]
    if good:
        m = np.mean([d[1] for d in good])
        se = np.sqrt(sum(d[2] ** 2 for d in good)) / len(good)
        print(f"H1b  unweighted mean over {len(good)} of {len(diffs)} models = {m:+.3f} (SE {se:.3f}; negative supports H1b)\n")
    else:
        print("H1b  no model contrast was estimable\n")

    # ---- decomposition (exploratory): add the mediator
    resm, covm = fit_gee(homo, f + " + wrong_visible")
    estm, sem = trend_contrast(resm, push, "no_push")
    print(f"Decomposition: H1a trend with wrong_visible adjusted = {estm:+.3f} (SE {sem:.3f}); "
          f"share carried by cascade ~ {100*(1-estm/est) if est else float('nan'):.0f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("observations", nargs="?", default="runs/h1_mock.observations.csv")
    ap.add_argument("--outcome", choices=["h1", "sway"], default="h1")
    ap.add_argument("--push-arm", default="push", help="arm compared against no_push")
    a = ap.parse_args()
    main(a.observations, a.outcome, a.push_arm)
