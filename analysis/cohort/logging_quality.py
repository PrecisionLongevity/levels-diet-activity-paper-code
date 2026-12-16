"""Food-log credibility analyses (Supplementary Tables S16-S19).

Evaluates:
  A. Main-model ApoB and fasting insulin estimates across logging-plausibility tiers and AI-assisted thirds.
  B. Median food-category energy shares across logging tiers and AI-assisted thirds (verified in S).
  C. Blood omega-3 index validation against logged fish & seafood (both 29-group rules and diet-score dictionary).

Output:
  log_credibility.csv (aggregates only; n >= 10 in every stratum)
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf

from paths import table_path

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

locked_shares = pd.read_csv(table_path("shares_by_logging_quality.csv"))
omega3_val = pd.read_csv(table_path("score_omega3_validation.csv"))

# --- A. Main-model estimates by logging tier and AI-assisted third ---
base_no_tier = ga.BASE.replace("+C(logging_tier)", "")
assert base_no_tier != ga.BASE

rows_a = []


def add_strata(strat_name: str, col: str, levels: list[str], covars: str) -> None:
    for lv in levels:
        sub = S[S[col] == lv]
        for outcome_name in ["ApoB", "Fasting insulin"]:
            res = smf.ols(f"{MK[outcome_name]} ~ rf5+an5+ot5+un5+steps2k+exd+{covars}", data=sub).fit(cov_type="HC3")
            for term, label in [("rf5", "refined in place of whole plant"), ("an5", "animal in place of whole plant")]:
                beta = res.params[term]
                lo, hi = res.conf_int().loc[term]
                rows_a.append(dict(
                    section="A. main-model estimates by logging quality",
                    stratifier=strat_name,
                    level=str(lv),
                    outcome=outcome_name,
                    exposure=label + " at equal energy",
                    statistic="% difference per 5% of energy",
                    estimate=P(beta),
                    lo=P(lo),
                    hi=P(hi),
                    p=res.pvalues[term],
                    n=int(res.nobs),
                    sample="S (n = 2,641) stratum",
                    specification=f"y ~ rf5+an5+ot5+un5+steps2k+exd+{covars}; OLS HC3",
                    source="recomputed in S (this track)",
                ))


add_strata("logging tier", "logging_tier", ["low", "medium", "high"], base_no_tier)

for outcome_name in ["ApoB", "Fasting insulin"]:
    res = hc3(f"{MK[outcome_name]} ~ {MAINF}", S)
    for term, label in [("rf5", "refined in place of whole plant"), ("an5", "animal in place of whole plant")]:
        beta = res.params[term]
        lo, hi = res.conf_int().loc[term]
        rows_a.append(dict(
            section="A. main-model estimates by logging quality",
            stratifier="all",
            level="all (S)",
            outcome=outcome_name,
            exposure=label + " at equal energy",
            statistic="% difference per 5% of energy",
            estimate=P(beta),
            lo=P(lo),
            hi=P(hi),
            p=res.pvalues[term],
            n=int(res.nobs),
            sample="S (n = 2,641)",
            specification=f"y ~ rf5+an5+ot5+un5+steps2k+exd+{ga.BASE}; OLS HC3",
            source="recomputed in S; matches substitution_markers_axes.csv (a0b38ca3)",
        ))

S = S.copy()
S["ai3"] = pd.qcut(S.ai_share, 3, labels=["low AI", "mid AI", "high AI"])
add_strata("AI-assisted share third (cut in S)", "ai3", ["low AI", "mid AI", "high AI"], ga.BASE)
df_a = pd.DataFrame(rows_a)

# Verify locked median shares recompute identically in S
sh_pct = S[["an5", "wp5", "rf5"]] * 5.0
for col, strat_label in [("logging_tier", "logging tier"), ("ai3", "AI-assisted share third")]:
    meds = sh_pct.groupby(S[col], observed=True).median().round(1)
    counts = S.groupby(col, observed=True).size()
    for lv in meds.index:
        lr = locked_shares[(locked_shares.stratifier == strat_label) & (locked_shares.level == lv)].iloc[0]
        assert (meds.loc[lv, "an5"], meds.loc[lv, "wp5"], meds.loc[lv, "rf5"], counts[lv]) == (
            lr.animal_pctE_median, lr.whole_plant_pctE_median, lr.refined_pctE_median, lr.n
        )

# --- B. Median food shares by logging quality ---
rows_b = []
sub_shares = locked_shares[locked_shares.stratifier.isin(["logging tier", "AI-assisted share third"])]
for _, lr in sub_shares.iterrows():
    for col, label in [
        ("animal_pctE_median", "animal"),
        ("whole_plant_pctE_median", "whole plant"),
        ("refined_pctE_median", "refined or processed"),
    ]:
        rows_b.append(dict(
            section="B. median food shares by logging quality",
            stratifier=lr.stratifier,
            level=lr.level,
            outcome="share of total logged energy",
            exposure=label,
            statistic="median % of energy",
            estimate=lr[col],
            n=int(lr.n),
            sample="S (n = 2,641) stratum",
            specification="median of person-level share",
            source="shares_by_logging_quality.csv (381cfbe6); recomputed in S, exact match",
        ))

# --- C. Blood omega-3 index vs logged fish & seafood ---
pe_aligned = pe.reindex(G0["USER_ID"].values) if pe.index.isin(G0["USER_ID"]).mean() > 0.9 else pe.reindex(G0.index)
pe_aligned.index = G0.index

rows_c = []
for _, r in omega3_val.iterrows():
    rows_c.append(dict(
        section="C. blood omega-3 index vs logged fish",
        stratifier="none",
        level="all with omega-3 index",
        outcome="omega-3 index",
        exposure=r.exposure,
        statistic="Spearman rho",
        estimate=r.spearman,
        p=r.p,
        n=int(r.n),
        sample="full frame with omega-3 index (n = 103); NOT restricted to S",
        specification="Spearman; diet-score dictionary fish variables",
        source="score_omega3_validation.csv (7cc778fe, 28 Oct diet-score build)",
        note=(
            f"partial rho (age, sex) = {r.partial_spearman_age_sex:.3f}, "
            f"p = {r.p_partial:.4f}; share nonzero = {r.share_nonzero:.2f}"
        ),
    ))


def partial_spearman(df_sub: pd.DataFrame, col_x: str):
    rx = smf.ols("rx ~ C(age_c)+C(sex)", data=df_sub.assign(rx=df_sub[col_x].rank())).fit().resid
    ry = smf.ols("ry ~ C(age_c)+C(sex)", data=df_sub.assign(ry=df_sub.omega3_index.rank())).fit().resid
    return stats.pearsonr(rx, ry)


for frame_df, samp_label in [(S, "S with omega-3 index"), (G0, "full frame with omega-3 index; NOT restricted to S")]:
    d_om = (
        frame_df[["omega3_index", "age_c", "sex"]]
        .join(pe_aligned[["fish & seafood"]])
        .dropna()
        .rename(columns={"fish & seafood": "fish"})
    )
    rho_raw = stats.spearmanr(d_om.fish, d_om.omega3_index)
    rho_part = partial_spearman(d_om, "fish")
    rows_c.append(dict(
        section="C. blood omega-3 index vs logged fish",
        stratifier="none",
        level=samp_label,
        outcome="omega-3 index",
        exposure="fish & seafood share (29-group rules)",
        statistic="Spearman rho",
        estimate=rho_raw.statistic,
        p=rho_raw.pvalue,
        n=len(d_om),
        sample=f"{samp_label} (n = {len(d_om)})",
        specification="Spearman; 29-group food classification share of energy",
        source="recomputed (this track)",
        note=(
            f"partial rho (age, sex; rank residuals) = {rho_part.statistic:.3f}, "
            f"p = {rho_part.pvalue:.4f}; share nonzero = {(d_om.fish > 0).mean():.2f}"
        ),
    ))

LC = pd.concat([df_a, pd.DataFrame(rows_b), pd.DataFrame(rows_c)], ignore_index=True)
LC["note"] = LC["note"].fillna("")
is_sec_c = LC.section.str.startswith("C")
LC.loc[is_sec_c, "note"] = (
    LC.loc[is_sec_c, "note"]
    + ' | Previously quoted "n = 90, rho about 0.32" does NOT match the source table or the recomputation; do not quote it.'
)

for col in ["estimate", "lo", "hi"]:
    LC[col] = LC[col].round(3)
LC["p"] = LC.p.map(lambda x: float(f"{x:.3g}") if pd.notna(x) else np.nan)

assert LC.n.min() >= 10
assert "USER_ID" not in LC.columns
LC.to_csv("log_credibility.csv", index=False)
