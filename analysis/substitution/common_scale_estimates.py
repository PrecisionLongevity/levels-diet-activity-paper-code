"""Common-scale (per-SD) association table across food exchanges, physical activity, and 17 named diet scores.

Supports Manuscript Figures 4-5, Supplementary Figure S7, and Supplementary Tables S3, S9, and S15.
Recomputes all food-exchange and physical-activity estimates in the analytic sample S (n = 2,641),
verifies exact agreement with `substitution_markers_axes.csv`, and combines with standardized diet-score estimates.

Output:
  common_scale_estimates.csv (aggregates only; zero participant rows)
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from paths import table_path

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())


def fit_main(outcome_col: str, data: pd.DataFrame = S, extra: str = ""):
    formula = f"{outcome_col} ~ rf5+an5+ot5+un5+steps2k+exd+{ga.BASE}{extra}"
    return smf.ols(formula, data=data).fit(cov_type="HC3")


locked_sub = pd.read_csv(table_path("substitution_markers_axes.csv"))
locked_ds = pd.read_csv(table_path("diet_scores_markers_axes.csv"))

AXES_MAP = {
    "Axis: Lipoprotein (ApoB, LDL-C)": "LIPO",
    "Axis: Insulin-TG (insulin, TG, low HDL)": "IR",
    "Axis: Glycaemic (CGM, HbA1c, FPG)": "GLY",
    "Axis: Inflammatory (hsCRP)": "INFL",
}
ALL_OUTCOMES = {**MK, **AXES_MAP}

CONTRASTS = {
    "refined in place of whole plant": {"rf5": 1.0},
    "animal in place of whole plant": {"an5": 1.0},
    "whole plant in place of refined": {"rf5": -1.0},
    "animal in place of refined": {"an5": 1.0, "rf5": -1.0},
    "+2,000 steps/d": {"steps2k": 1.0},
    "+1 exercise day/wk": {"exd": 1.0},
}
SD_X = {k: S[k].std() for k in ["wp5", "rf5", "an5", "steps2k", "exd"]}
SD_VAR_FOR = {
    "refined in place of whole plant": "rf5",
    "animal in place of whole plant": "an5",
    "whole plant in place of refined": "wp5",
    "animal in place of refined": "an5",
    "+2,000 steps/d": "steps2k",
    "+1 exercise day/wk": "exd",
}

recomp_rows = []
for out_label, y_col in ALL_OUTCOMES.items():
    res = fit_main(y_col)
    cov = res.cov_params()
    for c_name, weights in CONTRASTS.items():
        vec = pd.Series(0.0, index=res.params.index)
        for k, w in weights.items():
            vec[k] = w
        beta = float(vec @ res.params)
        se = float(np.sqrt(vec @ cov @ vec))
        recomp_rows.append(dict(outcome=out_label, contrast=c_name, b=beta, se=se, n=int(res.nobs)))

R = pd.DataFrame(recomp_rows)
is_pct = ~R.outcome.str.startswith("Axis")
z_crit = 1.959964
R["est1"] = np.where(is_pct, P(R.b), R.b)
R["lo1"] = np.where(is_pct, P(R.b - z_crit * R.se), R.b - z_crit * R.se)
R["hi1"] = np.where(is_pct, P(R.b + z_crit * R.se), R.b + z_crit * R.se)

cmp_df = R.merge(locked_sub, on=["outcome", "contrast"])
assert len(cmp_df) == 72
assert (cmp_df.est1 - cmp_df.est).abs().max() < 1e-6
assert (cmp_df.n_x == cmp_df.n_y).all()

AXIS_LABELS = {
    "LIPO": "Lipoprotein axis",
    "IR": "Insulin-triglyceride axis",
    "GLY": "Glycemic axis",
    "INFL": "Inflammatory axis",
}
clean_outcome_label = lambda o: AXIS_LABELS[AXES_MAP[o]] if o in AXES_MAP else o

NATIVE_UNITS = {
    "wp5": ("% of energy", 5),
    "rf5": ("% of energy", 5),
    "an5": ("% of energy", 5),
    "steps2k": ("steps/d", 2000),
    "exd": ("exercise days/wk", 1),
}

out_rows = []
locked_q = locked_sub.set_index(["outcome", "contrast"])
for _, r in R.iterrows():
    sd_var = SD_VAR_FOR[r.contrast]
    sd_val = SD_X[sd_var]
    use_pct = not r.outcome.startswith("Axis")
    b_sd = r.b * sd_val
    se_sd = r.se * sd_val
    scale_fn = P if use_pct else (lambda x: x)
    exp_type = "activity" if sd_var in ("steps2k", "exd") else "food exchange"
    exp_label = {"+2,000 steps/d": "Steps", "+1 exercise day/wk": "Exercise days"}.get(
        r.contrast, r.contrast + " at equal energy"
    )
    out_rows.append(dict(
        exposure_type=exp_type,
        exposure=exp_label,
        outcome=clean_outcome_label(r.outcome),
        outcome_key=r.outcome,
        outcome_scale="% difference" if use_pct else "SD",
        sd_variable=sd_var,
        sd_model_units=round(sd_val, 4),
        sd_native=round(sd_val * NATIVE_UNITS[sd_var][1], 2),
        sd_native_unit=NATIVE_UNITS[sd_var][0],
        est_per_unit=r.est1,
        unit_definition="per 5% of energy" if exp_type == "food exchange" else r.contrast.replace("+", "per "),
        est_per_SD=scale_fn(b_sd),
        lo_per_SD=scale_fn(b_sd - z_crit * se_sd),
        hi_per_SD=scale_fn(b_sd + z_crit * se_sd),
        p=2.0 * stats.norm.sf(abs(r.b / r.se)),
        q_locked=locked_q.loc[(r.outcome, r.contrast), "q"],
        n=r.n,
        model="y ~ rf5+an5+ot5+un5+steps2k+exd+" + ga.BASE + "; OLS, HC3",
        source="recomputed in S; per-unit estimate matches substitution_markers_axes.csv (a0b38ca3)",
    ))

ds_scores = locked_ds[locked_ds.zcol != "shares"]
for _, r in ds_scores.iterrows():
    out_rows.append(dict(
        exposure_type="diet score",
        exposure=r.score,
        outcome=clean_outcome_label(r.outcome),
        outcome_key=r.outcome,
        outcome_scale="SD" if r.outcome.startswith("Axis") else "% difference",
        sd_variable=r.zcol,
        sd_model_units=1.0,
        sd_native=round(S[r.zcol].std(), 4),
        sd_native_unit="SD of z-score in S (standardized in full frame)",
        est_per_unit=r.est,
        unit_definition="per 1 SD of score",
        est_per_SD=r.est,
        lo_per_SD=r.lo,
        hi_per_SD=r.hi,
        p=r.p,
        q_locked=r.q,
        n=r.n,
        model="locked diet-score model (copied)",
        source="copied from diet_scores_markers_axes.csv (13339397)",
    ))

CS = pd.DataFrame(out_rows)
outcome_order = {
    o: idx
    for idx, o in enumerate([
        "Lipoprotein axis", "Insulin-triglyceride axis", "Glycemic axis", "Inflammatory axis",
        "ApoB", "LDL-C", "HDL-C", "Triglycerides", "Fasting insulin", "CGM mean glucose", "HbA1c", "hsCRP",
    ])
}
CS["_o"] = CS.outcome.map(outcome_order)
CS["_t"] = CS.exposure_type.map({"food exchange": 0, "activity": 1, "diet score": 2})
CS = CS.sort_values(["_t", "exposure", "_o"], kind="stable").drop(columns=["_o", "_t"]).reset_index(drop=True)

for col in ["est_per_unit", "est_per_SD", "lo_per_SD", "hi_per_SD"]:
    CS[col] = CS[col].round(4)
CS["p"] = CS.p.map(lambda x: float(f"{x:.3g}"))
CS["q_locked"] = CS.q_locked.map(lambda x: float(f"{x:.3g}") if pd.notna(x) else np.nan)

assert "USER_ID" not in CS.columns
CS.to_csv("common_scale_estimates.csv", index=False)
