"""Equal-calorie food-share substitution models (OLS with HC3 SEs), 1-SD scaling, and variance partitioning.

In the primary food-share substitution model, total logged energy is partitioned across five
mutually exclusive shares summing to 100% (whole plant, refined/processed, animal, other, and
unclassified, each scaled per 5% of energy). Omitting whole plant foods holds total logged
energy fixed, so:
  - `rf5` estimates replacing 5% of energy from whole plant with refined/processed foods
    (negating `rf5` estimates whole plant in place of refined/processed foods).
  - `an5` estimates replacing 5% of energy from whole plant with animal foods.
  - `an5 - rf5` estimates replacing 5% of energy from refined/processed with animal foods.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests


def pct_from_log(beta: float | np.ndarray) -> float | np.ndarray:
    """Convert a natural-log regression coefficient to exact percentage difference: 100 * (exp(beta) - 1)."""
    return 100.0 * np.expm1(beta)


def benjamini_hochberg(pvalues: pd.Series | np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg FDR-adjusted q values."""
    return multipletests(np.asarray(pvalues, dtype=float), method="fdr_bh")[1]


def fit_substitution_model(
    df: pd.DataFrame,
    outcome: str,
    *,
    covariates: str = "steps2k + exd + age + C(sex) + ln_kcal",
    log_outcome: bool = True,
) -> pd.DataFrame:
    """Fit the 4-term equal-calorie food-share substitution model with HC3 robust standard errors.

    Parameters
    ----------
    df : DataFrame containing `outcome`, food shares (`rf5`, `an5`, `ot5`, `un5`, and optionally `wp5`),
         and covariate columns.
    outcome : Target column name (e.g., `ln_apob` or standardized axis `LIPO`).
    covariates : Patsy RHS string for activity and demographic adjustment terms.
    log_outcome : If True, convert estimates and 95% CIs to percentage differences via `100*(exp(b)-1)`.

    Returns
    -------
    DataFrame with one row per key equal-energy contrast (both per 5% of energy and per 1 SD).
    """
    formula = f"{outcome} ~ rf5 + an5 + ot5 + un5" + (f" + {covariates}" if covariates else "")
    data = df.dropna(subset=[outcome, "rf5", "an5", "ot5", "un5"]).copy()
    model = smf.ols(formula, data=data).fit(cov_type="HC3")
    ci = model.conf_int()

    tt_ar = model.t_test("an5 - rf5 = 0")
    ci_ar = np.ravel(tt_ar.conf_int())

    sd_wp = float(data["wp5"].std()) if "wp5" in data.columns else float((20.0 - data[["rf5", "an5", "ot5", "un5"]].sum(axis=1)).std())
    sd_an = float(data["an5"].std())
    sd_rf = float(data["rf5"].std())

    contrasts = [
        ("Whole plant in place of refined", -float(model.params["rf5"]), -float(ci.loc["rf5", 1]), -float(ci.loc["rf5", 0]), float(model.pvalues["rf5"]), sd_wp),
        ("Animal in place of refined", float(np.ravel(tt_ar.effect)[0]), float(ci_ar[0]), float(ci_ar[1]), float(np.ravel(tt_ar.pvalue)[0]), sd_an),
        ("Animal in place of whole plant", float(model.params["an5"]), float(ci.loc["an5", 0]), float(ci.loc["an5", 1]), float(model.pvalues["an5"]), sd_an),
        ("Refined in place of whole plant", float(model.params["rf5"]), float(ci.loc["rf5", 0]), float(ci.loc["rf5", 1]), float(model.pvalues["rf5"]), sd_rf),
    ]

    conv = pct_from_log if log_outcome else (lambda x: x)
    rows = []
    for label, b, lo, hi, pval, sd_scale in contrasts:
        rows.append(
            {
                "outcome": outcome,
                "contrast": label,
                "n": int(model.nobs),
                "unit": "%" if log_outcome else "SD",
                "est_per_5pctE": float(conv(b)),
                "lo_per_5pctE": float(conv(lo)),
                "hi_per_5pctE": float(conv(hi)),
                "est_per_SD": float(conv(b * sd_scale)),
                "lo_per_SD": float(conv(lo * sd_scale)),
                "hi_per_SD": float(conv(hi * sd_scale)),
                "p": pval,
            }
        )
    return pd.DataFrame(rows)


def partition_variance(
    df: pd.DataFrame,
    outcome: str,
    *,
    diet_terms: str = "rf5 + an5 + ot5 + un5",
    activity_terms: str = "steps2k + exd",
    covariates: str = "age + C(sex) + ln_kcal",
) -> dict[str, float]:
    """Partition incremental R^2 (percentage points over covariates) into unique diet, unique activity, and shared."""
    data = df.dropna(subset=[outcome]).copy()
    r2_base = smf.ols(f"{outcome} ~ {covariates}", data=data).fit().rsquared
    r2_diet = smf.ols(f"{outcome} ~ {diet_terms} + {covariates}", data=data).fit().rsquared
    r2_act = smf.ols(f"{outcome} ~ {activity_terms} + {covariates}", data=data).fit().rsquared
    r2_full = smf.ols(f"{outcome} ~ {diet_terms} + {activity_terms} + {covariates}", data=data).fit().rsquared

    diet_unique = 100.0 * (r2_full - r2_act)
    act_unique = 100.0 * (r2_full - r2_diet)
    total = 100.0 * (r2_full - r2_base)
    shared = total - diet_unique - act_unique
    return {
        "n": int(len(data)),
        "R2_diet_only": float(diet_unique),
        "R2_shared": float(shared),
        "R2_activity_only": float(act_unique),
        "R2_total": float(total),
    }
