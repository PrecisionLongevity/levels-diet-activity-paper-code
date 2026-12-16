"""Direct cohort reproduction of seven tables previously packaged only as frozen session exports.

Recomputes from `G0`, `S`, `levels.duckdb`, `diet_features.parquet`, and `diet_scores_standard.parquet`:
  1. `food_group_associations.csv`     — 29 food groups x 7 outcomes in S (Figure 2, Tables S5-S7)
  2. `within_person_shares.csv`        — repeat-draw first-difference models in D (Figure 3C, Table S11)
  3. `calibration_summary_shares.csv`  — within- vs between-person calibration slope (Figure 3C)
  4. `shares_by_logging_quality.csv`   — median food shares across logging strata and thresholds in S (Table S16)
  5. `score_omega3_validation.csv`     — blood omega-3 index vs logged fish measures (Table S16 / log_credibility)
  6. `diet_score_sensitivity_S.csv`    — 17 dietary scores across 5 robustness specifications in S (Figure S8)
  7. `diet_score_ranking_rho_S.csv`    — Spearman rank correlation of each sensitivity variant vs primary (Figure S8)

All outputs are aggregate summary tables with n >= 10 and zero participant identifiers.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

from paths import input_path, table_path

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

# ---------------------------------------------------------------------------
# 1. food_group_associations.csv (29 food groups x 7 outcomes = 203 rows)
# ---------------------------------------------------------------------------
locked_fg = pd.read_csv(table_path("food_group_associations.csv"))
v9_meal = pd.read_csv(table_path("Figure5_source_data.csv"))
acute_map = v9_meal[v9_meal.panel == "d"].set_index("group").glucose_response_pct.round(1)
share_full_map = pe.mean().round(1)

pe_s = pe.loc[S["USER_ID"].values].reset_index(drop=True)
pe_s.index = S.index
D_fg = S.copy()
gkeys = {grp: f"g{idx:02d}" for idx, grp in enumerate(pe.columns)}
for grp, key in gkeys.items():
    D_fg[key] = pe_s[grp] / 5.0

FG_OUTCOMES = [
    ("ApoB", "ln_apob", True),
    ("Fasting insulin", "ln_ins", True),
    ("CGM mean glucose", "ln_cgm", True),
    ("Triglycerides", "ln_tg", True),
    ("Lipoprotein axis", "LIPO", False),
    ("Insulin-TG axis", "IR", False),
    ("Glycemic axis", "GLY", False),
]

fg_estimates = {}
for out_name, y_col, is_log in FG_OUTCOMES:
    sub = D_fg.dropna(subset=[y_col])
    scale_fn = P if is_log else (lambda v: v)
    for grp, key in gkeys.items():
        res = smf.ols(f"{y_col} ~ {key}+steps2k+exd+{ga.BASE}", data=sub).fit(cov_type="HC3")
        lo, hi = res.conf_int().loc[key]
        fg_estimates[(grp, out_name)] = (
            scale_fn(res.params[key]),
            scale_fn(lo),
            scale_fn(hi),
            float(res.pvalues[key]),
            int(res.nobs),
        )

fg_rows = []
for grp in locked_fg["group"].drop_duplicates():
    for out_name, _, _ in FG_OUTCOMES:
        est, lo, hi, pval, n_obs = fg_estimates[(grp, out_name)]
        fg_rows.append(dict(
            group=grp,
            category=CAT[grp],
            share=float(share_full_map[grp]),
            acute=float(acute_map[grp]),
            outcome=out_name,
            est=est,
            lo=lo,
            hi=hi,
            p=pval,
            n=n_obs,
        ))
pd.DataFrame(fg_rows).to_csv("food_group_associations.csv", index=False)

# ---------------------------------------------------------------------------
# 2 & 3. within_person_shares.csv & calibration_summary_shares.csv
# ---------------------------------------------------------------------------
# Between-person reference models in full cohort G0 (common core sample for CORE markers, marker-available for LDL/HDL/hsCRP)
cs_rows = {}
for nm, y_col in MK.items():
    need_cols = (CORE if y_col in CORE else [y_col]) + ["rf5", "an5", "steps2k", "exd"]
    sub = G0.dropna(subset=need_cols)
    res = hc3(f"{y_col} ~ {MAINF}", sub)
    ci = res.conf_int()
    tt = res.t_test("an5 - rf5 = 0")
    ci_ar = tt.conf_int()[0]
    cs_rows[(nm, "rf_wp")] = (P(res.params["rf5"]), P(ci.loc["rf5", 0]), P(ci.loc["rf5", 1]), float(res.pvalues["rf5"]), len(sub))
    cs_rows[(nm, "an_wp")] = (P(res.params["an5"]), P(ci.loc["an5", 0]), P(ci.loc["an5", 1]), float(res.pvalues["an5"]), len(sub))
    cs_rows[(nm, "an_rf")] = (P(float(tt.effect[0])), P(ci_ar[0]), P(ci_ar[1]), float(tt.pvalue), len(sub))
    for act_t in ("exd", "steps2k"):
        cs_rows[(nm, act_t)] = (P(res.params[act_t]), P(ci.loc[act_t, 0]), P(ci.loc[act_t, 1]), float(res.pvalues[act_t]), len(sub))

LAB_TYPES = {
    "apo_b": "ApoB",
    "ldl_cholesterol": "LDL-C",
    "hdl_cholesterol": "HDL-C",
    "triglycerides": "Triglycerides",
    "fasting_insulin": "Fasting insulin",
    "a1c": "HbA1c",
    "hscrp": "hsCRP",
}
con.register("coh2", D[["USER_ID"]])
lb = con.execute(
    f"SELECT l.USER_ID, l.TYPE, CAST(coalesce(l.DRAW_DATE, l.TIMESTAMP) AS DATE) AS dd, l.VALUE "
    f"FROM labs l JOIN coh2 c ON l.USER_ID = c.USER_ID "
    f"WHERE l.TYPE IN ({','.join(repr(k) for k in LAB_TYPES)}) AND l.VALUE > 0"
).df()
lb["dd"] = pd.to_datetime(lb.dd)
lb = lb.groupby(["USER_ID", "TYPE", "dd"], as_index=False).VALUE.mean()
lb = lb[~((lb.TYPE == "hscrp") & (lb.VALUE > 10))]

draws = lb[["USER_ID", "dd"]].drop_duplicates()
multi = draws.groupby("USER_ID").dd.nunique()
draws = draws[draws.USER_ID.isin(multi[multi >= 2].index)].reset_index(drop=True)
draws["did"] = np.arange(len(draws))
draws["start"] = draws.dd - pd.Timedelta(days=60)
draws["end"] = draws.dd + pd.Timedelta(days=1)
con.register("dw", draws[["USER_ID", "did", "start", "end"]])

w_food = con.sql(
    """
    SELECT w.did,
           m.USER_ID,
           CAST(f.CLIENT_TIME AS DATE) AS ld,
           lower(trim(coalesce(m.FOOD_ITEM_NAME, ''))) AS nm,
           sum(m.CALORIES) AS kcal
    FROM macro_nutrients m
    JOIN dw w ON m.USER_ID = w.USER_ID AND m.TIMESTAMP >= w.start AND m.TIMESTAMP < w.end
    LEFT JOIN food_logs f ON f.ID = m.LOG_ID
    WHERE m.CALORIES > 0 AND m.CALORIES < 3000
    GROUP BY ALL
    """
).df()
day_tot = w_food.groupby(["did", "ld"]).kcal.transform("sum")
w_food = w_food[(day_tot >= 800) & (day_tot <= 6000)]

u_names = pd.DataFrame({"nm": w_food.nm.unique()})
u_names["txt"] = u_names.nm.map(fm.merged_label).fillna(u_names.nm).astype(str).str.lower()
u_names["grp"] = [g(s) for s in u_names.txt]
w_food = w_food.merge(u_names[["nm", "grp"]], on="nm")

cat_short = lambda grp: (
    "wp" if grp in WP
    else "rf" if grp in RF
    else "an" if grp in AN
    else "un" if grp == "other / unclassified"
    else "ot"
)
w_food["cat"] = w_food.grp.map(cat_short)
dc = w_food.groupby(["did", "cat"]).kcal.sum().unstack(fill_value=0)
dc = dc.div(dc.sum(axis=1), axis=0) * 100.0 / 5.0
dc.columns = [c + "5" for c in dc.columns]
dc["ndays"] = w_food.groupby("did").ld.nunique()
dc["kcal_day"] = w_food.groupby("did").kcal.sum() / dc.ndays

act_steps = con.sql(
    "SELECT w.did, avg(s.TOTAL_STEPS) AS steps, count(s.TOTAL_STEPS) AS nstep "
    "FROM dw w JOIN steps s ON s.USER_ID = w.USER_ID AND s.DAY >= w.start AND s.DAY < w.end "
    "WHERE s.TOTAL_STEPS > 0 GROUP BY 1"
).df().set_index("did")
act_ex = con.sql(
    "SELECT w.did, 7.0 * avg(CASE WHEN d.EX_ANY THEN 1.0 ELSE 0.0 END) AS exd, count(*) AS nd "
    "FROM dw w JOIN daily_exposures d ON d.USER_ID = w.USER_ID AND d.DAY >= w.start AND d.DAY < w.end "
    "GROUP BY 1"
).df().set_index("did")
act_wt = con.sql(
    "SELECT w.did, avg(x.WEIGHT) AS wt "
    "FROM dw w JOIN weight x ON x.USER_ID = w.USER_ID AND x.DAY >= w.start AND x.DAY < w.end "
    "WHERE x.WEIGHT BETWEEN 35 AND 250 GROUP BY 1"
).df().set_index("did")

dw_full = draws.set_index("did").join(dc).join(act_steps).join(act_ex).join(act_wt)
dw_full["steps2k"] = np.where(dw_full.nstep >= 7, dw_full.steps / 2000.0, np.nan)
dw_valid = dw_full[dw_full.ndays >= 7].reset_index()

wp_rows = []
for db_type, marker_nm in LAB_TYPES.items():
    sub_lab = lb[lb.TYPE == db_type].merge(dw_valid, on=["USER_ID", "dd"]).sort_values(["USER_ID", "dd"])
    sub_lab["ly"] = np.log(sub_lab.VALUE)
    sub_lab["lk"] = np.log(sub_lab.kcal_day)
    pairs = sub_lab.copy()
    for col in ["ly", "wp5", "an5", "ot5", "un5", "rf5", "steps2k", "exd", "lk", "wt", "dd"]:
        pairs["d_" + col] = pairs.groupby("USER_ID")[col].diff()
    pairs["gap"] = pairs.d_dd.dt.days
    pairs = pairs[pairs.gap >= 60].copy()
    pairs["uid"] = pd.factorize(pairs.USER_ID)[0]

    def fit_within(formula: str, req: list[str], mod_label: str) -> None:
        dd = pairs.dropna(subset=req)
        if len(dd) < 60:
            return
        res = smf.ols(formula, data=dd).fit(cov_type="cluster", cov_kwds={"groups": dd.uid.values})
        ci = res.conf_int()

        def record(term_name: str, beta: float, lo_v: float, hi_v: float, p_v: float) -> None:
            cs_pct, cs_lo, cs_hi, cs_p, cs_n = cs_rows[(marker_nm, term_name)]
            wp_rows.append(dict(
                marker=marker_nm,
                model=mod_label,
                term=term_name,
                n_pairs=len(dd),
                n_people=dd.USER_ID.nunique(),
                b=beta,
                pct=P(beta),
                lo=P(lo_v),
                hi=P(hi_v),
                p=p_v,
                cs_pct=cs_pct,
                cs_lo=cs_lo,
                cs_hi=cs_hi,
                cs_p=cs_p,
                cs_n=cs_n,
            ))

        record("rf_wp", res.params["d_rf5"], ci.loc["d_rf5", 0], ci.loc["d_rf5", 1], float(res.pvalues["d_rf5"]))
        record("an_wp", res.params["d_an5"], ci.loc["d_an5", 0], ci.loc["d_an5", 1], float(res.pvalues["d_an5"]))
        tt = res.t_test("d_an5 - d_rf5 = 0")
        ci_ar = tt.conf_int()[0]
        record("an_rf", float(tt.effect[0]), ci_ar[0], ci_ar[1], float(tt.pvalue))
        for act_col in ("d_exd", "d_steps2k"):
            if act_col in res.params.index:
                record(act_col[2:], res.params[act_col], ci.loc[act_col, 0], ci.loc[act_col, 1], float(res.pvalues[act_col]))

    fit_within("d_ly ~ d_rf5+d_an5+d_ot5+d_un5+d_lk+gap", ["d_ly", "d_rf5", "d_an5", "d_lk"], "diet")
    fit_within("d_ly ~ d_rf5+d_an5+d_ot5+d_un5+d_lk+d_steps2k+d_exd+gap", ["d_ly", "d_rf5", "d_an5", "d_lk", "d_steps2k", "d_exd"], "diet+activity")
    fit_within("d_ly ~ d_rf5+d_an5+d_ot5+d_un5+d_lk+d_wt+gap", ["d_ly", "d_rf5", "d_an5", "d_lk", "d_wt"], "diet+weight change")

WPS = pd.DataFrame(wp_rows)
WPS.to_csv("within_person_shares.csv", index=False)

cal_pairs = pd.concat([
    WPS[(WPS.model == "diet") & WPS.term.isin(["rf_wp", "an_wp", "an_rf"])],
    WPS[(WPS.model == "diet+activity") & WPS.term.isin(["exd", "steps2k"])],
])
cal_pairs = cal_pairs[cal_pairs.marker != "hsCRP"].copy()
cal_pairs["b_c"] = np.log1p(cal_pairs.cs_pct / 100.0)
cal_pairs["se_w"] = (np.log1p(cal_pairs.hi / 100.0) - np.log1p(cal_pairs.lo / 100.0)) / 3.92
sig_pairs = cal_pairs[cal_pairs.cs_p < 0.05]
same_dir = np.sign(sig_pairs.b) == np.sign(sig_pairs.b_c)
inv_var = 1.0 / (sig_pairs.se_w ** 2)
cal_slope = float((inv_var * sig_pairs.b * sig_pairs.b_c).sum() / (inv_var * (sig_pairs.b_c ** 2)).sum())
cal_se = float(np.sqrt(1.0 / (inv_var * (sig_pairs.b_c ** 2)).sum()))

pd.DataFrame([dict(
    pairs=len(cal_pairs),
    cs_significant=len(sig_pairs),
    same_sign=int(same_dir.sum()),
    within_significant_same_sign=int((same_dir & (sig_pairs.p < 0.05)).sum()),
    calibration_slope=cal_slope,
    lo=cal_slope - 1.96 * cal_se,
    hi=cal_slope + 1.96 * cal_se,
)]).to_csv("calibration_summary_shares.csv", index=False)

# ---------------------------------------------------------------------------
# 4. shares_by_logging_quality.csv (15 rows in S)
# ---------------------------------------------------------------------------
S_sh = S.copy()
S_sh["ndays_S"] = nd_all.reindex(S_sh.USER_ID.values).values
S_sh["ai3"] = pd.qcut(S_sh.ai_share, 3, labels=["low AI", "mid AI", "high AI"])
S_sh["days3"] = pd.qcut(S_sh.ndays_S, 3, labels=["fewest days", "mid", "most days"])
S_sh["kcal3"] = pd.qcut(S_sh.kcal_complete_median, 3, labels=["lowest kcal", "mid", "highest kcal"])

sh_rows = []
for strat_label, col, levels in [
    ("logging tier", "logging_tier", ["high", "low", "medium"]),
    ("AI-assisted share third", "ai3", ["low AI", "mid AI", "high AI"]),
    ("logged days third", "days3", ["fewest days", "mid", "most days"]),
    ("logged energy third", "kcal3", ["lowest kcal", "mid", "highest kcal"]),
]:
    for lv in levels:
        sub = S_sh[S_sh[col] == lv]
        sh_rows.append(dict(
            stratifier=strat_label,
            level=lv,
            animal_pctE_median=round(float((sub.an5 * 5.0).median()), 1),
            whole_plant_pctE_median=round(float((sub.wp5 * 5.0).median()), 1),
            refined_pctE_median=round(float((sub.rf5 * 5.0).median()), 1),
            n=len(sub),
            pct_of_sample=np.nan,
        ))

an_3cat = S_sh.an5 / (S_sh.wp5 + S_sh.an5 + S_sh.rf5)
an_tot = S_sh.an5 * 5.0
for level_lbl, mask in [
    ("animal >=50% of three-category energy", an_3cat >= 0.50),
    ("animal >=50% of total logged energy", an_tot >= 50.0),
    ("animal >=40% of total logged energy", an_tot >= 40.0),
]:
    sh_rows.append(dict(
        stratifier="threshold",
        level=level_lbl,
        animal_pctE_median=np.nan,
        whole_plant_pctE_median=np.nan,
        refined_pctE_median=np.nan,
        n=int(mask.sum()),
        pct_of_sample=round(100.0 * float(mask.mean()), 1),
    ))
pd.DataFrame(sh_rows).to_csv("shares_by_logging_quality.csv", index=False)

# ---------------------------------------------------------------------------
# 5. score_omega3_validation.csv (7 rows, n = 103 with blood omega-3 index)
# ---------------------------------------------------------------------------
dfeat_full = pd.read_parquet(input_path("diet_features.parquet"))
sc_std_full = pd.read_parquet(input_path("diet_scores_standard.parquet"))
OM_EXPOSURES = [
    "fg_fish_seafood",
    "med_c_fish",
    "ahei_n3_fish_srv",
    "ahei_n3_fish_es",
    "ahei_n3_oilyfish_srv",
    "ahei_n3_oilyfish_es",
    "es_share_fish_oily",
]
om_df = (
    G0[["USER_ID", "omega3_index", "age_bucket", "sex"]]
    .merge(dfeat_full[["USER_ID", "fg_fish_seafood", "med_c_fish"]], on="USER_ID")
    .merge(sc_std_full[["USER_ID"] + OM_EXPOSURES[2:]], on="USER_ID")
    .dropna(subset=["omega3_index"])
    .copy()
)
n_om = len(om_df)
mde_r = float(np.tanh((stats.norm.ppf(0.975) + stats.norm.ppf(0.80)) / np.sqrt(n_om - 3)))
Z_cov = sm.add_constant(pd.DataFrame({
    "age": om_df.age_bucket.astype(float),
    "fem": (om_df.sex == "female").astype(float),
}))
ry_om = sm.OLS(om_df["omega3_index"].rank(), Z_cov).fit().resid

om_rows = []
for exp in OM_EXPOSURES:
    r_raw = stats.spearmanr(om_df[exp], om_df["omega3_index"])
    rx_om = sm.OLS(om_df[exp].rank(), Z_cov).fit().resid
    r_part_val = float(stats.pearsonr(rx_om, ry_om).statistic)
    df_part = n_om - 4  # n - 2 - k_covariates (age, sex)
    t_part = r_part_val * np.sqrt(df_part / (1.0 - r_part_val ** 2))
    p_part_val = float(2.0 * stats.t.sf(abs(t_part), df_part))
    om_rows.append(dict(
        exposure=exp,
        n=n_om,
        share_nonzero=float((om_df[exp] > 0).mean()),
        spearman=float(r_raw.statistic),
        p=float(r_raw.pvalue),
        partial_spearman_age_sex=r_part_val,
        p_partial=p_part_val,
        mde_r=mde_r,
    ))
pd.DataFrame(om_rows).to_csv("score_omega3_validation.csv", index=False)

# ---------------------------------------------------------------------------
# 6 & 7. diet_score_sensitivity_S.csv & diet_score_ranking_rho_S.csv
# ---------------------------------------------------------------------------
SCORE_DEFS = [
    ("Mediterranean", "med_score", None),
    ("AHEI-2010", "ahei2010_partial_srv", "ahei2010_partial_es"),
    ("HEI-2020", "hei2020_partial_srv", "hei2020_partial_es"),
    ("DASH", "dash7_partial_srv", "dash7_partial_es"),
    ("Planetary health (PHDI)", "phdi_es", None),
    ("Plant-based (PDI)", "pdi", None),
    ("Healthful plant-based (hPDI)", "hpdi", None),
    ("Unhealthful plant-based (uPDI)", "updi", None),
    ("Low-carb, overall", "lcd_overall", None),
    ("Low-carb, animal", "lcd_animal", None),
    ("Low-carb, plant", "lcd_plant", None),
    ("Low-carb, healthy", "lcd_healthy", None),
    ("Low-carb, unhealthy", "lcd_unhealthy", None),
    ("Ultra-processed share", "upf_energy_share", None),
    ("Inflammatory index (EDIP)", "edip_srv", "edip_es"),
    ("Hyperinsulinemia index (EDIH)", "edih_srv", "edih_es"),
    ("Fiber density", "fiber_g_per_1000kcal", None),
]
ALT_ES_COLS = [alt for _, _, alt in SCORE_DEFS if alt is not None]

# Standardize alternate energy-share scores on G0 (n = 3,970)
g0_alt = G0[["USER_ID", "ln_kcal"]].merge(sc_std_full[["USER_ID"] + ALT_ES_COLS], on="USER_ID")
for alt_c in ALT_ES_COLS:
    res_alt = sm.OLS(g0_alt[alt_c], sm.add_constant(g0_alt.ln_kcal), missing="drop").fit().resid
    g0_alt["z_" + alt_c] = (res_alt - res_alt.mean()) / res_alt.std()

S_sens = S.merge(g0_alt[["USER_ID"] + ["z_" + c for c in ALT_ES_COLS]], on="USER_ID", how="left")
for _, raw_col, _ in SCORE_DEFS:
    S_sens["zraw_" + raw_col] = (S_sens[raw_col] - G0[raw_col].mean()) / G0[raw_col].std()
S_sens["ndays_S"] = nd_all.reindex(S_sens.USER_ID.values).values

SENS_MARKERS = ["ApoB", "LDL-C", "Triglycerides", "Fasting insulin", "CGM mean glucose", "hsCRP"]
base_no_tier = ga.BASE.replace("+C(logging_tier)", "")

sens_rows = []


def run_score_variant(variant_name: str, sub_df: pd.DataFrame, covars: str, col_fn, score_subset=SCORE_DEFS) -> None:
    for sc_label, raw_c, alt_c in score_subset:
        x_col = col_fn(raw_c, alt_c)
        for mk_name in SENS_MARKERS:
            y_col = MK[mk_name]
            dd = sub_df.dropna(subset=[y_col, x_col])
            res = hc3(f"{y_col} ~ {x_col}+steps2k+exd+{covars}", dd)
            sens_rows.append(dict(
                variant=variant_name,
                score=sc_label,
                marker=mk_name,
                pct=P(res.params[x_col]),
                p=float(res.pvalues[x_col]),
                n=len(dd),
            ))


run_score_variant("primary", S_sens, ga.BASE, lambda raw_c, _alt: "z_" + raw_c)
run_score_variant("no energy residualisation", S_sens, ga.BASE, lambda raw_c, _alt: "zraw_" + raw_c)
run_score_variant(
    "servings <-> energy share",
    S_sens,
    ga.BASE,
    lambda _raw, alt_c: "z_" + alt_c,
    score_subset=[t for t in SCORE_DEFS if t[2] is not None],
)
run_score_variant("high logging tier", S_sens[S_sens.logging_tier == "high"], base_no_tier, lambda raw_c, _alt: "z_" + raw_c)
run_score_variant("low logging tier", S_sens[S_sens.logging_tier == "low"], base_no_tier, lambda raw_c, _alt: "z_" + raw_c)
run_score_variant(">=28 logged days", S_sens[S_sens.ndays_S >= 28], ga.BASE, lambda raw_c, _alt: "z_" + raw_c)

SV_DF = pd.DataFrame(sens_rows)
SV_DF.to_csv("diet_score_sensitivity_S.csv", index=False)

prim_df = SV_DF[SV_DF.variant == "primary"]
rho_rows = []
for var_name in [
    "no energy residualisation",
    "servings <-> energy share",
    "high logging tier",
    "low logging tier",
    ">=28 logged days",
]:
    for mk_name in SENS_MARKERS:
        a_ser = prim_df[prim_df.marker == mk_name].set_index("score").pct
        b_sub = SV_DF[(SV_DF.variant == var_name) & (SV_DF.marker == mk_name)]
        b_ser = b_sub.set_index("score").pct
        rho_val = float(stats.spearmanr(a_ser.reindex(b_ser.index), b_ser).statistic)
        rho_rows.append(dict(
            variant=var_name,
            marker=mk_name,
            rho=rho_val,
            n=int(b_sub.n.iloc[0]),
        ))
pd.DataFrame(rho_rows).to_csv("diet_score_ranking_rho_S.csv", index=False)
print("Saved 7 reproduced upstream tables.")
