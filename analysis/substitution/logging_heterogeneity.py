"""Heterogeneity of ApoB and fasting insulin associations by logging tier and AI-assisted share (Table S17).

Computes HC3 joint Wald tests for product terms between each stratifier (logging tier; AI-assisted share thirds
cut within the analytic sample, 881/880/880) and the animal or refined/processed food shares. Also reports
full-cohort AI-third cutpoints as a secondary check.

Outputs:
  heterogeneity_by_logging_quality.csv
  heterogeneity_ai_thirds_fullcohort.csv
"""
from __future__ import annotations

import os
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())


def heterogeneity_wald(y_col: str, strat_col: str, food_term: str, data: pd.DataFrame) -> tuple[int, float]:
    sub = data.dropna(subset=[y_col, strat_col])
    res = hc3(f"{y_col} ~ {MAINF}+C({strat_col})+C({strat_col}):{food_term}", sub)
    inter_names = [
        n for n in res.params.index
        if n.startswith(f"C({strat_col})") and n.endswith(":" + food_term)
    ]
    hyp = " , ".join(f"{n} = 0" for n in inter_names)
    pval = float(res.wald_test(hyp, scalar=True, use_f=False).pvalue)
    return len(inter_names), pval


S["ai3"] = pd.qcut(S.ai_share, 3, labels=["low", "mid", "high"]).astype(str)

rows_primary, rows_fullcohort = [], []
for marker_name, y_col in [("ApoB", "ln_apob"), ("Fasting insulin", "ln_ins")]:
    for strat_col in ["logging_tier", "ai3"]:
        for food_term in ["an5", "rf5"]:
            df_deg, p_het = heterogeneity_wald(y_col, strat_col, food_term, S)
            rows_primary.append(dict(marker=marker_name, stratifier=strat_col, term=food_term, df=df_deg, p_het=p_het))
    for food_term in ["an5", "rf5"]:
        df_deg, p_het = heterogeneity_wald(y_col, "ai_tert", food_term, S)
        rows_fullcohort.append(dict(
            marker=marker_name,
            stratifier="ai_tert (thirds cut in full cohort)",
            term=food_term,
            df=df_deg,
            p_het=p_het,
        ))

pd.DataFrame(rows_primary).to_csv("heterogeneity_by_logging_quality.csv", index=False)
pd.DataFrame(rows_fullcohort).to_csv("heterogeneity_ai_thirds_fullcohort.csv", index=False)
