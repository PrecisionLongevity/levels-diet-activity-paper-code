"""Itemization granularity, mixed-dish separation, and exercise-modality decomposition (Table S24, Figure 5D).

Computes two supplementary sensitivity and mechanistic analyses in S (n = 2,641):
  1. `logging_granularity_S.csv`: adjusts primary models for logged items/day and items/1,000 kcal,
     and separates `mixed dishes` from single-category refined or processed foods.
  2. `exercise_modalities_S.csv`: jointly models wearable daily steps alongside vigorous cardio,
     strength training, and logged walking (hours/week and per 1 SD).
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

# ---------------------------------------------------------------------------
# 1. Logging granularity & mixed-dish separation
# ---------------------------------------------------------------------------
it_s = load_items()
day_stats = it_s.groupby(["USER_ID", "ld"]).agg(n_items=("kcal", "count"), kcal=("kcal", "sum")).reset_index()
day_stats["ipk"] = day_stats["n_items"] / (day_stats["kcal"] / 1000.0)
ustats = day_stats.groupby("USER_ID").agg(
    items_per_day=("n_items", "mean"),
    items_per_1000kcal=("ipk", "mean"),
)
ustats["mixed5"] = pe.loc[ustats.index, "mixed dishes"] / 5.0
rf_nomix = [c for c in RF if c != "mixed dishes"]
ustats["rf_nomix5"] = pe.loc[ustats.index, rf_nomix].sum(axis=1) / 5.0
S_gran = S.set_index("USER_ID").join(ustats).reset_index()
assert len(S_gran) == 2641 and S_gran[["items_per_day", "items_per_1000kcal"]].notna().all().all()

gran_rows = []
for col, label in [
    ("items_per_day", "Logged items per complete day"),
    ("items_per_1000kcal", "Logged items per 1,000 kcal"),
]:
    q25, med, q75 = S_gran[col].quantile([0.25, 0.50, 0.75]).values
    gran_rows.append(dict(
        model="Descriptive (median, IQR)", outcome=label, exposure="Analytic sample",
        scale="items", n=len(S_gran), est=med, lo=q25, hi=q75, p=np.nan,
    ))

for col, label in [
    ("wp5", "Whole plant share"),
    ("an5", "Animal share"),
    ("rf5", "Refined or processed share"),
    ("mixed5", "Mixed dishes share"),
]:
    r_val = float(S_gran["items_per_1000kcal"].corr(S_gran[col]))
    gran_rows.append(dict(
        model="Pearson r with items per 1,000 kcal", outcome=label, exposure="items_per_1000kcal",
        scale="r", n=len(S_gran), est=r_val, lo=np.nan, hi=np.nan, p=np.nan,
    ))

KEY_OUTS = [
    ("Lipoprotein axis", "LIPO", False),
    ("Insulin-triglyceride axis", "IR", False),
    ("Glycemic axis", "GLY", False),
    ("Inflammatory axis", "INFL", False),
    ("ApoB", "ln_apob", True),
    ("Fasting insulin", "ln_ins", True),
    ("Triglycerides", "ln_tg", True),
    ("CGM mean glucose", "ln_cgm", True),
]

for out_nm, y_col, is_log in KEY_OUTS:
    dd = S_gran.dropna(subset=[y_col])
    m_main = hc3(f"{y_col} ~ {MAINF}", dd)
    m_gran = hc3(f"{y_col} ~ {MAINF} + items_per_1000kcal + items_per_day", dd)
    m_mix = hc3(f"{y_col} ~ rf_nomix5 + mixed5 + an5 + ot5 + un5 + steps2k + exd + {ga.BASE}", dd)
    unit_scale = "%" if is_log else "SD"
    for exp_nm, hyp in EXPOSURES[:3]:
        for mod_lbl, mod in [("Main model", m_main), ("Adjusted for items/day and items/1,000 kcal", m_gran)]:
            est, lo, hi, pval = contrast(mod, hyp, is_log)
            gran_rows.append(dict(
                model=mod_lbl, outcome=out_nm, exposure=exp_nm,
                scale=unit_scale, n=len(dd), est=est, lo=lo, hi=hi, p=pval,
            ))
    for exp_nm, hyp in [
        ("Whole plant in place of non-mixed refined or processed", "-rf_nomix5 = 0"),
        ("Whole plant in place of mixed dishes", "-mixed5 = 0"),
        ("Animal in place of non-mixed refined or processed", "an5 - rf_nomix5 = 0"),
        ("Animal in place of whole plant (mixed dishes separate)", "an5 = 0"),
    ]:
        est, lo, hi, pval = contrast(m_mix, hyp, is_log)
        gran_rows.append(dict(
            model="Mixed dishes separated", outcome=out_nm, exposure=exp_nm,
            scale=unit_scale, n=len(dd), est=est, lo=lo, hi=hi, p=pval,
        ))

pd.DataFrame(gran_rows).to_csv("logging_granularity_S.csv", index=False)

# ---------------------------------------------------------------------------
# 2. Exercise modalities (vigorous cardio, strength training, walking, steps)
# ---------------------------------------------------------------------------
ex_rows = []
MOD_COLS = [
    ("steps2k", "Daily steps", 2000.0, "per 2,000 steps/d"),
    ("vigo_h", "Vigorous cardio", 1.0, "per 1 h/wk"),
    ("stre_h", "Strength training", 1.0, "per 1 h/wk"),
    ("walk_h", "Logged walking", 1.0, "per 1 h/wk"),
]

for col, nm, mult, _ in MOD_COLS:
    nz = float((S[col] > 0).mean() * 100.0)
    sd_val = float(S[col].std() * mult)
    ex_rows.append(dict(
        outcome="Exposure summary", modality=nm, unit_scale="prevalence_gt0_pct_and_SD",
        n=len(S), est_unit=nz, lo_unit=np.nan, hi_unit=np.nan, p=np.nan,
        sd_native=sd_val, est_per_SD=np.nan, lo_per_SD=np.nan, hi_per_SD=np.nan,
    ))

ALL_OUTS = [
    ("Lipoprotein axis", "LIPO", False),
    ("Insulin-triglyceride axis", "IR", False),
    ("Glycemic axis", "GLY", False),
    ("Inflammatory axis", "INFL", False),
    ("ApoB", "ln_apob", True),
    ("LDL-C", "ln_ldl", True),
    ("HDL-C", "ln_hdl", True),
    ("Triglycerides", "ln_tg", True),
    ("Fasting insulin", "ln_ins", True),
    ("CGM mean glucose", "ln_cgm", True),
    ("HbA1c", "ln_a1c", True),
    ("hsCRP", "ln_crp", True),
]

for out_nm, y_col, is_log in ALL_OUTS:
    dd = S.dropna(subset=[y_col, "vigo_h", "stre_h", "walk_h", "steps2k"]).copy()
    assert len(dd) >= 10
    res = hc3(f"{y_col} ~ rf5+an5+ot5+un5+steps2k+vigo_h+stre_h+walk_h+{ga.BASE}", dd)
    unit_scale = "%" if is_log else "SD"
    for col, nm, mult, u_lbl in MOD_COLS:
        # Scale all outcomes on the common full analytic-sample SD (consistent with a02_common_scale.py)
        sd_c = float(S[col].std())
        eu, lou, hiu, pu = contrast(res, f"{col} = 0", is_log)
        es, los, his, _ = contrast(res, f"{sd_c} * {col} = 0", is_log)
        ex_rows.append(dict(
            outcome=out_nm, modality=nm, unit_scale=f"{unit_scale} ({u_lbl})", n=len(dd),
            est_unit=eu, lo_unit=lou, hi_unit=hiu, p=pu,
            sd_native=sd_c * mult, est_per_SD=es, lo_per_SD=los, hi_per_SD=his,
        ))

pd.DataFrame(ex_rows).to_csv("exercise_modalities_S.csv", index=False)
