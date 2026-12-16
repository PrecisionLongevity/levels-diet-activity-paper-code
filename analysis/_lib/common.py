"""Shared setup for Paper 2 analysis scripts (`analysis/a*.py`).

Builds `G0` (full non-diabetic cohort, n = 3,970) via `lib/cohort_setup.py`, defines the
primary analytic sample `S` (n = 2,641 with wearable steps and core biomarkers), specifies
the main HC3 OLS substitution formula `MAINF`, and locks sample size and headline ApoB effect.
"""
from __future__ import annotations

import os
import re  # noqa: F401 (used by downstream scripts)
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

warnings.filterwarnings("ignore")

if "G0" not in globals():
    _setup_path = os.path.join(REPO_ROOT, "lib", "cohort_setup.py")
    exec(compile(open(_setup_path).read(), "lib/cohort_setup.py", "exec"), globals())

S = G0.dropna(subset=CORE + ["rf5", "an5", "steps2k", "exd"]).copy()
assert len(S) == 2641, f"Expected analytic sample n = 2,641, got {len(S)}"

# Main model: energy shares per 5% of energy (whole plant omitted), physical activity, and covariates (OLS + HC3 SEs)
MAINF = f"rf5+an5+ot5+un5+steps2k+exd+{ga.BASE}"
hc3 = lambda formula, data: smf.ols(formula, data=data).fit(cov_type="HC3")

_m = hc3("ln_apob ~ " + MAINF, S)
assert abs((np.exp(_m.params["an5"]) - 1.0) * 100.0 - 2.72) < 0.005, "Headline ApoB contrast check failed"

EXPOSURES = [
    ("Whole plant in place of refined or processed", "-rf5 = 0"),
    ("Animal in place of refined or processed", "an5 - rf5 = 0"),
    ("Animal in place of whole plant", "an5 = 0"),
    ("Daily steps (per 2,000)", "steps2k = 0"),
    ("Exercise days (per 1/wk)", "exd = 0"),
]

OUTCOMES = {
    "ApoB": "ln_apob",
    "LDL-C": "ln_ldl",
    "HDL-C": "ln_hdl",
    "Triglycerides": "ln_tg",
    "Fasting insulin": "ln_ins",
    "CGM mean glucose": "ln_cgm",
    "HbA1c": "ln_a1c",
    "hsCRP": "ln_crp",
    "Lipoprotein axis": "LIPO",
    "Insulin-triglyceride axis": "IR",
    "Glycemic axis": "GLY",
    "Inflammatory axis": "INFL",
}

pct = lambda v: (np.exp(v) - 1.0) * 100.0


def contrast(res, hypothesis: str, log_outcome: bool) -> tuple[float, float, float, float]:
    """Return (estimate, 95% CI low, 95% CI high, P) for a linear contrast (% for log markers, SD for axes)."""
    t_res = res.t_test(hypothesis)
    eff = float(np.ravel(t_res.effect)[0])
    lo, hi = np.ravel(t_res.conf_int())
    pval = float(np.ravel(t_res.pvalue)[0])
    transform = pct if log_outcome else (lambda v: v)
    return transform(eff), transform(lo), transform(hi), pval


def load_items() -> pd.DataFrame:
    """Return complete-day food items for the analytic sample S (n = 2,641) with mapped labels and 29-group rules."""
    items = con.sql(
        """
        SELECT m.USER_ID,
               f.CLIENT_TIME AS ct,
               lower(trim(coalesce(m.FOOD_ITEM_NAME, ''))) AS nm,
               m.CALORIES AS kcal
        FROM macro_nutrients m
        JOIN anc a
          ON m.USER_ID = a.USER_ID
         AND m.TIMESTAMP >= a.start
         AND m.TIMESTAMP < a.end
        LEFT JOIN food_logs f ON f.ID = m.LOG_ID
        WHERE m.CALORIES > 0 AND m.CALORIES < 3000
        """
    ).df()
    items["ct"] = pd.to_datetime(items.ct)
    items["ld"] = (items.ct - pd.Timedelta(hours=4)).dt.date
    day_kcal = items.groupby(["USER_ID", "ld"]).kcal.transform("sum")
    items = items[(day_kcal >= 800) & (day_kcal <= 6000)].copy()
    items = items.merge(un[["nm", "txt", "grp"]], on="nm")

    chk = items.groupby(["USER_ID", "grp"]).kcal.sum().unstack(fill_value=0)
    chk = chk.div(chk.sum(axis=1), axis=0) * 100.0
    ix = chk.index.intersection(pe.index)
    assert np.allclose(chk.loc[ix, "potatoes"], pe.loc[ix, "potatoes"])
    assert np.allclose(chk.loc[ix, "red meat"], pe.loc[ix, "red meat"])
    return items[items.USER_ID.isin(set(S.USER_ID))].copy()
