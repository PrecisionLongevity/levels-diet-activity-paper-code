"""Core inferential tables underlying Manuscript Table 2, Figures 3-5, and Tables S3-S15.

Computes directly from the analytic sample S (n = 2,641):
  1. `substitution_markers_axes.csv` & `substitution_axes_q.csv`: 40 primary marker tests & 20 axis tests (BH FDR).
  2. `variance_partition.csv`: incremental R^2 uniquely attributable to diet shares, physical activity, and shared variance.
  3. `mutual_adjustment.csv`: diet coefficients with vs without physical activity, and activity with vs without diet.
  4. `interactions_prespecified.csv`: 16 prespecified food-share x physical-activity composite interaction tests.
  5. `activity_share_correlation.csv`: Spearman correlations between wearable steps / exercise days and food shares.
  6. `diet_scores_markers_axes.csv` & `diet_score_axis_summary.csv`: 17 standardized dietary indices across all 12 outcomes.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

OUTCOMES_12 = {
    "ApoB": "ln_apob",
    "LDL-C": "ln_ldl",
    "HDL-C": "ln_hdl",
    "Triglycerides": "ln_tg",
    "Fasting insulin": "ln_ins",
    "CGM mean glucose": "ln_cgm",
    "HbA1c": "ln_a1c",
    "hsCRP": "ln_crp",
    "Axis: Lipoprotein (ApoB, LDL-C)": "LIPO",
    "Axis: Insulin-TG (insulin, TG, low HDL)": "IR",
    "Axis: Glycaemic (CGM, HbA1c, FPG)": "GLY",
    "Axis: Inflammatory (hsCRP)": "INFL",
}
MARKERS = list(OUTCOMES_12)[:8]
AXES = list(OUTCOMES_12)[8:]
COVARS = ga.BASE
DIET_TERMS = "rf5+an5+ot5+un5"
ACT_TERMS = "steps2k+exd"
bh_fdr = lambda pvals: multipletests(pvals, method="fdr_bh")[1]

# ---------------------------------------------------------------------------
# 1. Primary food exchanges and physical activity across 8 markers + 4 axes
# ---------------------------------------------------------------------------
CONTRASTS = [
    ("refined in place of whole plant", "rf5 = 0"),
    ("animal in place of whole plant", "an5 = 0"),
    ("whole plant in place of refined", "-rf5 = 0"),
    ("animal in place of refined", "an5 - rf5 = 0"),
    ("+2,000 steps/d", "steps2k = 0"),
    ("+1 exercise day/wk", "exd = 0"),
]

sub_rows = []
for out_name, y_col in OUTCOMES_12.items():
    sub = S.dropna(subset=[y_col])
    res = hc3(f"{y_col} ~ {MAINF}", sub)
    is_log = y_col.startswith("ln_")
    for c_label, hyp in CONTRASTS:
        est, lo, hi, pval = contrast(res, hyp, is_log)
        sub_rows.append(dict(
            outcome=out_name,
            contrast=c_label,
            est=est,
            lo=lo,
            hi=hi,
            p=pval,
            n=len(sub),
            scale="%" if is_log else "SD",
        ))

SUB = pd.DataFrame(sub_rows)
SUB["q"] = np.nan
primary_40 = SUB.outcome.isin(MARKERS) & (SUB.contrast != "whole plant in place of refined")
SUB.loc[primary_40, "q"] = bh_fdr(SUB.loc[primary_40, "p"])
SUB.to_csv("substitution_markers_axes.csv", index=False)

AXQ = SUB[SUB.outcome.isin(AXES) & (SUB.contrast != "whole plant in place of refined")].copy()
AXQ["q"] = bh_fdr(AXQ.p)
AXQ.to_csv("substitution_axes_q.csv", index=False)
print("primary marker tests with q < 0.05:", int((SUB[SUB.outcome.isin(MARKERS)].q < 0.05).sum()), "of 40")

# ---------------------------------------------------------------------------
# 2. Incremental variance partition (percentage points of R^2 over covariates)
# ---------------------------------------------------------------------------
vp_rows = []
for out_name, y_col in OUTCOMES_12.items():
    sub = S.dropna(subset=[y_col])
    r2_pct = lambda rhs: smf.ols(f"{y_col} ~ {rhs}", data=sub).fit().rsquared * 100.0
    r_full = r2_pct(f"{DIET_TERMS}+{ACT_TERMS}+{COVARS}")
    r_base = r2_pct(COVARS)
    r_diet = r2_pct(f"{DIET_TERMS}+{COVARS}")
    r_act = r2_pct(f"{ACT_TERMS}+{COVARS}")
    vp_rows.append(dict(
        outcome=out_name,
        n=len(sub),
        R2_diet_only=r_full - r_act,
        R2_activity_only=r_full - r_diet,
        R2_shared=(r_full - r_base) - (r_full - r_act) - (r_full - r_diet),
        R2_total=r_full - r_base,
    ))
pd.DataFrame(vp_rows).to_csv("variance_partition.csv", index=False)

# ---------------------------------------------------------------------------
# 3. Mutual adjustment (diet + activity jointly vs each domain entered alone)
# ---------------------------------------------------------------------------
mut_rows = []
for out_name, y_col in OUTCOMES_12.items():
    sub = S.dropna(subset=[y_col])
    m_joint = hc3(f"{y_col} ~ {MAINF}", sub)
    m_diet = hc3(f"{y_col} ~ {DIET_TERMS}+{COVARS}", sub)
    m_act = hc3(f"{y_col} ~ {ACT_TERMS}+{COVARS}", sub)
    for term in ["rf5", "an5", "steps2k", "exd"]:
        m_alone = m_diet if term in ("rf5", "an5") else m_act
        mut_rows.append(dict(
            outcome=out_name,
            term=term,
            b_mutual=m_joint.params[term],
            b_alone=m_alone.params[term],
            p_mutual=m_joint.pvalues[term],
            p_alone=m_alone.pvalues[term],
            chg=(m_joint.params[term] / m_alone.params[term] - 1.0) * 100.0,
        ))
pd.DataFrame(mut_rows).to_csv("mutual_adjustment.csv", index=False)

# ---------------------------------------------------------------------------
# 4. Prespecified diet x physical-activity composite interactions (16 tests)
# ---------------------------------------------------------------------------
inter_rows = []
for out_name in MARKERS:
    y_col = OUTCOMES_12[out_name]
    sub = S.dropna(subset=[y_col])
    res = hc3(f"{y_col} ~ {MAINF}+rf5:act+an5:act", sub)
    ci = res.conf_int()
    for term in ["rf5:act", "an5:act"]:
        inter_rows.append(dict(
            outcome=out_name,
            term=term,
            b=res.params[term],
            lo=ci.loc[term, 0],
            hi=ci.loc[term, 1],
            p=res.pvalues[term],
            main=res.params[term.split(":")[0]],
            n=len(sub),
        ))
inter_df = pd.DataFrame(inter_rows)
inter_df["q"] = bh_fdr(inter_df.p)
inter_df.to_csv("interactions_prespecified.csv", index=False)

# ---------------------------------------------------------------------------
# 5. Spearman correlations between physical activity and broad food shares
# ---------------------------------------------------------------------------
wp5_series = 20.0 - S.rf5 - S.an5 - S.ot5 - S.un5
pd.DataFrame(
    {
        "wp5": [S[a].corr(wp5_series, method="spearman") for a in ["steps2k", "exd"]],
        "an5": [S[a].corr(S.an5, method="spearman") for a in ["steps2k", "exd"]],
        "rf5": [S[a].corr(S.rf5, method="spearman") for a in ["steps2k", "exd"]],
    },
    index=["steps2k", "exd"],
).to_csv("activity_share_correlation.csv")

# ---------------------------------------------------------------------------
# 6. Seventeen standardized dietary scores + three-share benchmark
# ---------------------------------------------------------------------------
SCORES = [
    ("Mediterranean", "z_med_score"),
    ("AHEI-2010", "z_ahei2010_partial_srv"),
    ("HEI-2020", "z_hei2020_partial_srv"),
    ("DASH", "z_dash7_partial_srv"),
    ("Planetary health (PHDI)", "z_phdi_es"),
    ("Plant-based (PDI)", "z_pdi"),
    ("Healthful plant-based (hPDI)", "z_hpdi"),
    ("Unhealthful plant-based (uPDI)", "z_updi"),
    ("Low-carb, overall", "z_lcd_overall"),
    ("Low-carb, animal", "z_lcd_animal"),
    ("Low-carb, plant", "z_lcd_plant"),
    ("Low-carb, healthy", "z_lcd_healthy"),
    ("Low-carb, unhealthy", "z_lcd_unhealthy"),
    ("Ultra-processed share", "z_upf_energy_share"),
    ("Inflammatory index (EDIP)", "z_edip_srv"),
    ("Hyperinsulinemia index (EDIH)", "z_edih_srv"),
    ("Fiber density", "z_fiber_g_per_1000kcal"),
    ("Primary food-share substitution model (4 terms)", "shares"),
]

ds_rows = []
for score_label, z_col in SCORES:
    for out_name, y_col in OUTCOMES_12.items():
        req_cols = [y_col] + ([z_col] if z_col != "shares" else [])
        sub = S.dropna(subset=req_cols)
        r2_base = smf.ols(f"{y_col} ~ {ACT_TERMS}+{COVARS}", data=sub).fit().rsquared
        if z_col == "shares":
            r2_shares = smf.ols(f"{y_col} ~ {MAINF}", data=sub).fit().rsquared
            ds_rows.append(dict(
                score=score_label, zcol=z_col, outcome=out_name,
                est=np.nan, lo=np.nan, hi=np.nan, p=np.nan,
                dR2=(r2_shares - r2_base) * 100.0, n=len(sub),
            ))
            continue
        res = hc3(f"{y_col} ~ {z_col}+{ACT_TERMS}+{COVARS}", sub)
        est, lo, hi, pval = contrast(res, f"{z_col} = 0", y_col.startswith("ln_"))
        ds_rows.append(dict(
            score=score_label, zcol=z_col, outcome=out_name,
            est=est, lo=lo, hi=hi, p=pval,
            dR2=(res.rsquared - r2_base) * 100.0, n=len(sub),
        ))

DS = pd.DataFrame(ds_rows)
DS["q"] = np.nan
for fam in (MARKERS, AXES):
    mask = DS.outcome.isin(fam) & DS.p.notna()
    DS.loc[mask, "q"] = bh_fdr(DS.loc[mask, "p"])
DS.to_csv("diet_scores_markers_axes.csv", index=False)

ax_only = DS[DS.outcome.isin(AXES) & DS.p.notna()]
print("score-axis tests with q < 0.05:", int((ax_only.q < 0.05).sum()), "of", len(ax_only))
summ_df = (
    ax_only.groupby("score", sort=False)
    .apply(lambda g: pd.Series({
        "n_axes_better": int(((g.q < 0.05) & (g.est < 0)).sum()),
        "n_axes_worse": int(((g.q < 0.05) & (g.est > 0)).sum()),
        "sum_sd": g.est.sum(),
    }))
    .reset_index()
)
summ_df[["n_axes_better", "n_axes_worse"]] = summ_df[["n_axes_better", "n_axes_worse"]].astype(int)
summ_df.sort_values("sum_sd").to_csv("diet_score_axis_summary.csv", index=False)

# ---------------------------------------------------------------------------
# 7. Adjusted and 10x10-fold CV incremental R^2 benchmark (Table S5B / Fig 4C)
# ---------------------------------------------------------------------------
import patsy

PRIMARY_12_CV = [
    ("Mediterranean", "z_med_score"),
    ("Plant-based (PDI)", "z_pdi"),
    ("Healthful plant-based (hPDI)", "z_hpdi"),
    ("Unhealthful plant-based (uPDI)", "z_updi"),
    ("Low-carb, overall", "z_lcd_overall"),
    ("Low-carb, animal", "z_lcd_animal"),
    ("Low-carb, plant", "z_lcd_plant"),
    ("Low-carb, healthy", "z_lcd_healthy"),
    ("Low-carb, unhealthy", "z_lcd_unhealthy"),
    ("Inflammatory index (EDIP)", "z_edip_srv"),
    ("Hyperinsulinemia index (EDIH)", "z_edih_srv"),
    ("Fiber density", "z_fiber_g_per_1000kcal"),
]
CV_OUTS = [
    ("ApoB", "ln_apob"),
    ("Fasting insulin", "ln_ins"),
    ("CGM mean glucose", "ln_cgm"),
    ("hsCRP", "ln_crp"),
    ("HDL-C", "ln_hdl"),
]


def _fast_cv_delta(df, f_base, f_full, n_splits=10, n_repeats=10, seed=42):
    yb, Xb = patsy.dmatrices(f_base, df, return_type="dataframe")
    yf, Xf = patsy.dmatrices(f_full, df, return_type="dataframe")
    y = np.asarray(yb).ravel()
    Xb_a = np.asarray(Xb, dtype=float)
    Xf_a = np.asarray(Xf, dtype=float)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    deltas = []
    for rep in range(n_repeats):
        rng = np.random.default_rng(seed + rep)
        folds = np.array_split(rng.permutation(len(y)), n_splits)
        pb = np.empty_like(y)
        pf = np.empty_like(y)
        for k in range(n_splits):
            te = folds[k]
            tr = np.concatenate([folds[j] for j in range(n_splits) if j != k])
            bb, *_ = np.linalg.lstsq(Xb_a[tr], y[tr], rcond=None)
            bf, *_ = np.linalg.lstsq(Xf_a[tr], y[tr], rcond=None)
            pb[te] = Xb_a[te] @ bb
            pf[te] = Xf_a[te] @ bf
        r2_b = 1.0 - float(np.sum((y - pb) ** 2)) / ss_tot
        r2_f = 1.0 - float(np.sum((y - pf) ** 2)) / ss_tot
        deltas.append((r2_f - r2_b) * 100.0)
    return float(np.mean(deltas)), float(np.std(deltas))


cv_rows = []
for out_name, y_col in CV_OUTS:
    sub = S.dropna(subset=[y_col]).reset_index(drop=True)
    fb = f"{y_col} ~ {ACT_TERMS}+{COVARS}"
    fsh = f"{y_col} ~ {MAINF}"
    mb = smf.ols(fb, data=sub).fit()
    msh = smf.ols(fsh, data=sub).fit()
    cv_m, cv_s = _fast_cv_delta(sub, fb, fsh)
    cv_rows.append(dict(
        outcome=out_name, model="Primary food-share substitution model (4 terms)", df_added=4,
        n=len(sub), dR2_insample=(msh.rsquared - mb.rsquared) * 100.0,
        dR2_adj=(msh.rsquared_adj - mb.rsquared_adj) * 100.0,
        dR2_cv10x10=cv_m, dR2_cv10x10_sd=cv_s,
    ))
    best_row = None
    for sname, zcol in PRIMARY_12_CV:
        sub_s = sub.dropna(subset=[zcol]).reset_index(drop=True)
        ff = f"{y_col} ~ {zcol}+{ACT_TERMS}+{COVARS}"
        mbs = smf.ols(fb, data=sub_s).fit()
        mfs = smf.ols(ff, data=sub_s).fit()
        dr2 = (mfs.rsquared - mbs.rsquared) * 100.0
        dar2 = (mfs.rsquared_adj - mbs.rsquared_adj) * 100.0
        cvm, cvs = _fast_cv_delta(sub_s, fb, ff)
        cand = dict(
            outcome=out_name, model=f"Best single score: {sname}", df_added=1,
            n=len(sub_s), dR2_insample=dr2, dR2_adj=dar2,
            dR2_cv10x10=cvm, dR2_cv10x10_sd=cvs,
        )
        if best_row is None or dr2 > best_row["dR2_insample"]:
            best_row = cand
    cv_rows.append(best_row)
pd.DataFrame(cv_rows).to_csv("diet_score_r2_cv_S.csv", index=False)
