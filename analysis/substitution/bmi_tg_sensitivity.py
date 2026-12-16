"""Sensitivity of the primary food-exchange and activity estimates to BMI and triglyceride adjustment (Table S20).

Refits the main model with and without linear BMI in identical participant subsets (those with recorded BMI),
and refits ApoB additionally adjusted for log triglycerides.

Outputs:
  bmi_adjustment_S.csv
  apob_tg_adjusted_S.csv
"""
from __future__ import annotations

import os
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

bmi_rows = []
for out_name, y_col in OUTCOMES.items():
    sub = S.dropna(subset=[y_col, "bmi"])
    is_log = y_col.startswith("ln_")
    m_base = hc3(f"{y_col} ~ {MAINF}", sub)
    m_bmi = hc3(f"{y_col} ~ {MAINF}+bmi", sub)
    for exp_label, hyp in EXPOSURES:
        e0, l0, h0, _ = contrast(m_base, hyp, is_log)
        e1, l1, h1, p1 = contrast(m_bmi, hyp, is_log)
        bmi_rows.append(dict(
            outcome=out_name,
            exposure=exp_label,
            n=len(sub),
            unit="%" if is_log else "SD",
            est_noBMI=e0,
            lo_noBMI=l0,
            hi_noBMI=h0,
            est_BMI=e1,
            lo_BMI=l1,
            hi_BMI=h1,
            p_BMI=p1,
        ))
pd.DataFrame(bmi_rows).to_csv("bmi_adjustment_S.csv", index=False)

m_tg = hc3(f"ln_apob ~ {MAINF}+ln_tg", S)
tg_rows = []
for exp_label, hyp in EXPOSURES:
    est, lo, hi, pval = contrast(m_tg, hyp, True)
    tg_rows.append(dict(exposure=exp_label, n=len(S), est=est, lo=lo, hi=hi, p=pval))
pd.DataFrame(tg_rows).to_csv("apob_tg_adjusted_S.csv", index=False)
