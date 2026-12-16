"""Glycemic axis component breakdown: CGM mean glucose, HbA1c, and fasting glucose (Table S21).

Evaluates food exchanges, physical activity, and all five low-carbohydrate diet indices across the three
individual glycemic biomarkers (n = 2,641 for CGM and HbA1c; n = 575 with fasting glucose).

Outputs:
  glycemic_components_S.csv
  lowcarb_glycemic_components_S.csv
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

S["ln_fg"] = np.log(S.fasting_glucose.where(S.fasting_glucose > 0))
GLYCEMIC_MARKERS = {
    "CGM mean glucose": "ln_cgm",
    "HbA1c": "ln_a1c",
    "Fasting glucose": "ln_fg",
}

comp_rows = []
for marker_name, y_col in GLYCEMIC_MARKERS.items():
    sub = S.dropna(subset=[y_col])
    res = hc3(f"{y_col} ~ {MAINF}", sub)
    for exp_label, hyp in EXPOSURES:
        est, lo, hi, pval = contrast(res, hyp, True)
        comp_rows.append(dict(marker=marker_name, exposure=exp_label, n=len(sub), est=est, lo=lo, hi=hi, p=pval))
pd.DataFrame(comp_rows).to_csv("glycemic_components_S.csv", index=False)

lcd_rows = []
LCD_SCORES = ["z_lcd_overall", "z_lcd_animal", "z_lcd_plant", "z_lcd_healthy", "z_lcd_unhealthy"]
for score_col in LCD_SCORES:
    for marker_name in ["HbA1c", "Fasting glucose", "CGM mean glucose"]:
        y_col = GLYCEMIC_MARKERS[marker_name]
        sub = S.dropna(subset=[y_col, score_col])
        res = hc3(f"{y_col} ~ {score_col}+steps2k+exd+{ga.BASE}", sub)
        est, lo, hi, pval = contrast(res, f"{score_col} = 0", True)
        lcd_rows.append(dict(score=score_col, marker=marker_name, n=len(sub), est=est, lo=lo, hi=hi, p=pval))
pd.DataFrame(lcd_rows).to_csv("lowcarb_glycemic_components_S.csv", index=False)
