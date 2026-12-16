"""Cohort frame and cardiometabolic domain composite builder for Paper 2.

Merges the eight person-level derived tables (cohort, outcomes, biomarker phenotypes,
logging quality, diet features, standard diet scores, lifestyle features, and AI logging share),
energy-residualizes all 19 dietary pattern indices, constructs the four primary cardiometabolic
axes (LIPO, IR, GLY, INFL; plus URATE), and attaches 90-day weight change from the v2 DuckDB.
"""
from __future__ import annotations

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import patsy
from scipy.stats import false_discovery_control
import statsmodels.api as sm
import statsmodels.formula.api as smf

SEED = 2026
NBOOT = 2000

BASE = "C(age_c)+C(sex)+C(year_c)+ln_kcal+C(logging_tier)"
BASE_NOYEAR = "C(age_c)+C(sex)+ln_kcal+C(logging_tier)"
DOMS = ["IR", "GLY", "LIPO", "INFL", "URATE"]

V1 = [
    "hpdi", "updi", "pdi", "med_score",
    "lcd_overall", "lcd_animal", "lcd_plant",
    "upf_energy_share", "upf_proxy",
    "fiber_g_per_1000kcal", "protein_supplement_share",
]
NEW = [
    "phdi_es", "dash7_partial_srv", "edip_srv",
    "edih_srv", "ahei2010_partial_srv", "hei2020_partial_srv",
]


def z(x: pd.Series) -> pd.Series:
    """Standardize a series to mean 0 and unit SD."""
    return (x - x.mean()) / x.std()


def build(inputs: dict[str, str | Path], duckdb_path: str | Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Build the full Paper 2 non-diabetic cohort frame D (n = 3,970) and AI-share tertile cutpoints."""
    coh = pd.read_parquet(inputs["cohort"])
    op = pd.read_parquet(inputs["outcomes"])
    bp = pd.read_parquet(inputs["phenotypes"], columns=["USER_ID", "cgm_mean_glucose"])
    lq = pd.read_parquet(inputs["logging"], columns=["USER_ID", "logging_tier", "kcal_complete_median"])
    feat = pd.read_parquet(inputs["diet_features"])
    sc = pd.read_parquet(inputs["std_scores"], columns=["USER_ID"] + NEW)
    life = pd.read_parquet(inputs["lifestyle"], columns=["USER_ID", "steps_mean", "ex_days_per_wk"])
    ai = pd.read_csv(inputs["ai_share"])[["USER_ID", "ai_share"]]

    fcols = (
        ["USER_ID", "profile_k4", "profile_name"]
        + V1
        + [
            "fg_refined_grains", "fg_sugary_drinks", "fg_fruit_juice", "fg_potatoes",
            "fg_sweets_desserts", "fg_whole_grains", "fg_fruit", "fg_vegetables", "fg_legumes",
            "animal_protein_pct", "plant_protein_pct", "animal_fat_pct", "plant_fat_pct",
        ]
    )

    d0 = (
        coh.merge(op, on="USER_ID")
        .merge(bp, on="USER_ID", how="left")
        .merge(lq, on="USER_ID")
        .merge(feat[fcols], on="USER_ID")
        .merge(sc, on="USER_ID")
        .merge(life, on="USER_ID", how="left")
        .merge(ai, on="USER_ID", how="left")
    )
    d0["ln_kcal"] = np.log(d0.kcal_complete_median)

    # Healthy and unhealthy low-carbohydrate diet scores (Shan et al. JAMA Intern Med 2020)
    def q11(series: pd.Series, rev: bool = False) -> pd.Series:
        ranks = series.rank(method="first")
        bins = pd.qcut(ranks, 11, labels=False).astype(float)
        return 10 - bins if rev else bins

    refined_carb_sum = d0[
        ["fg_refined_grains", "fg_sugary_drinks", "fg_fruit_juice", "fg_potatoes", "fg_sweets_desserts"]
    ].sum(axis=1)
    high_qual_carb_sum = d0[
        ["fg_whole_grains", "fg_fruit", "fg_vegetables", "fg_legumes"]
    ].sum(axis=1)

    d0["lcd_healthy"] = (
        q11(refined_carb_sum, rev=True)
        + q11(d0.plant_protein_pct)
        + q11(d0.plant_fat_pct)
    )
    d0["lcd_unhealthy"] = (
        q11(high_qual_carb_sum, rev=True)
        + q11(d0.animal_protein_pct)
        + q11(d0.animal_fat_pct)
    )

    # Energy-residualized standardized diet scores
    all_scores = V1 + NEW + ["lcd_healthy", "lcd_unhealthy"]
    for score_col in all_scores:
        resid = sm.OLS(d0[score_col], sm.add_constant(d0.ln_kcal), missing="drop").fit().resid
        d0["z_" + score_col] = (resid - resid.mean()) / resid.std()

    # Standardized cardiometabolic domain composites (higher = worse cardiometabolic risk)
    comp = pd.DataFrame({
        "ins": z(np.log(d0.fasting_insulin)),
        "tg": z(np.log(d0.triglycerides)),
        "hdl": z(-np.log(d0.hdl_cholesterol)),
        "a1c": z(d0.a1c),
        "cgm": z(np.log(d0.cgm_mean_glucose)),
        "fg": z(np.log(d0.fasting_glucose)),
        "apob": z(np.log(d0.apo_b)),
        "ldl": z(np.log(d0.ldl_cholesterol)),
    })

    def domain_composite(cols: list[str], min_nonmissing: int) -> pd.Series:
        mean_z = comp[cols].mean(axis=1).where(comp[cols].notna().sum(axis=1) >= min_nonmissing)
        return z(mean_z)

    d0["IR"] = domain_composite(["ins", "tg", "hdl"], 2)
    d0["GLY"] = domain_composite(["a1c", "cgm", "fg"], 2)
    d0["LIPO"] = domain_composite(["apob", "ldl"], 1)
    d0["INFL"] = z(np.log(d0.hscrp_le10))
    d0["URATE"] = z(np.log(d0.uric_acid))

    log_markers = [
        ("ln_apob", "apo_b"),
        ("ln_ldl", "ldl_cholesterol"),
        ("ln_nonhdl", "non_hdl_cholesterol"),
        ("ln_hdl", "hdl_cholesterol"),
        ("ln_tg", "triglycerides"),
    ]
    for log_col, raw_col in log_markers:
        d0[log_col] = np.log(d0[raw_col])

    d0["age_c"] = d0.age_bucket.replace({20: 30, 80: 70, 90: 70, 100: 70})
    d0["year_c"] = d0.anchor_year.replace({2023: 2024})
    df = d0[(d0.age_bucket > 0) & d0.sex.isin(["female", "male"])].copy()

    cuts = np.nanquantile(ai.ai_share, [1 / 3, 2 / 3])
    df["ai_tert"] = pd.cut(df.ai_share, [-np.inf, cuts[0], cuts[1], np.inf], labels=["low", "mid", "high"])

    # Weight change within +/- 90 days of the anchor lab draw (minimum 28-day span)
    with duckdb.connect(str(duckdb_path), read_only=True) as con:
        con.register("anc", df[["USER_ID", "anchor_date"]].assign(anchor_date=pd.to_datetime(df.anchor_date)))
        wt = con.sql(
            """
            SELECT w.USER_ID, w.DAY, w.WEIGHT
            FROM weight w
            JOIN anc a USING (USER_ID)
            WHERE w.DAY BETWEEN a.anchor_date - INTERVAL 90 DAY AND a.anchor_date + INTERVAL 90 DAY
              AND w.WEIGHT > 50
            """
        ).df()

    wt = wt.sort_values(["USER_ID", "DAY"])
    wt_span = wt.groupby("USER_ID").agg(
        d0=("DAY", "first"),
        d1=("DAY", "last"),
        w0=("WEIGHT", "first"),
        w1=("WEIGHT", "last"),
    )
    wt_span = wt_span[(pd.to_datetime(wt_span.d1) - pd.to_datetime(wt_span.d0)).dt.days >= 28]
    wt_span["wt_change_pct"] = 100.0 * (wt_span.w1 - wt_span.w0) / wt_span.w0
    df = df.merge(wt_span[["wt_change_pct"]], left_on="USER_ID", right_index=True, how="left")
    return df, cuts


def fit(df: pd.DataFrame, formula: str, term: str) -> dict:
    """Fit OLS with HC3 robust standard errors and return estimate, 95% CI, and P value for `term`."""
    res = smf.ols(formula, data=df).fit(cov_type="HC3")
    ci = res.conf_int().loc[term]
    return dict(n=int(res.nobs), beta=res.params[term], lo=ci[0], hi=ci[1], p=res.pvalues[term])


def interaction_wald(df: pd.DataFrame, formula: str) -> tuple[float, dict]:
    """Joint HC3 Wald test of all interaction (`:`) parameters in `formula`."""
    res = smf.ols(formula, data=df).fit(cov_type="HC3")
    names = [n for n in res.params.index if ":" in n]
    r_mat = np.zeros((len(names), len(res.params)))
    for i, name in enumerate(names):
        r_mat[i, list(res.params.index).index(name)] = 1.0
    w_test = res.wald_test(r_mat, scalar=True)
    coefs = {n: (res.params[n], res.conf_int().loc[n, 0], res.conf_int().loc[n, 1]) for n in names}
    return float(w_test.pvalue), coefs
