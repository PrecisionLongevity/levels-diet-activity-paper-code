"""Cohort and food-group energy-share setup for Paper 2.

Constructs the full non-diabetic digital cohort frame `G0` (n = 3,970) and supporting food-logging
tables from the eight derived person-level inputs, the Paper 1 food identity map, the 38 ordered
food-group regex rules (`results/locked/food_group_rules.csv`), and read-only queries against the
Levels v2 DuckDB database (`macro_nutrients`, `food_logs`, `labs`, `daily_exposures`).

Key objects exposed in the module/exec namespace:
  D, G0, G       Person-level cohort frames (n = 3,970; G0 holds primary 3-category shares in 5%E units)
  pe, peA        Person x 29 food-group energy shares (% of total logged energy; peA includes unclassified)
  it, un, dfg    Complete-day item logs (800-6,000 kcal/day, 04:00 boundary), unique item map, person-day kcal
  nd_all         Complete logged days per participant
  WP, AN, RF, OT Lists of food groups in Whole plant, Animal, Refined/processed, and Other categories
  CAT, MK, CORE  Category lookup dict, marker -> log-column dict, and core laboratory completeness columns
  con, anc, ga   Read-only DuckDB connection, +/-90-day anchor windows, and `guarded_analysis` module
"""
from __future__ import annotations

import re
import warnings
import duckdb
import numpy as np
from numpy.linalg import svd
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests  # noqa: F401 (used by downstream scripts)

import guarded_analysis as ga
from paths import input_path, levels_db, table_path

warnings.simplefilter("ignore")

# ---------------------------------------------------------------------------
# 1. Load person-level derived inputs and build base cohort frame D (n = 3,970)
# ---------------------------------------------------------------------------
INPUTS = {
    "cohort": str(input_path("paper2_cohort.parquet")),
    "outcomes": str(input_path("outcome_panel.parquet")),
    "phenotypes": str(input_path("biomarker_phenotypes.parquet")),
    "logging": str(input_path("paper2_logging_quality.parquet")),
    "diet_features": str(input_path("diet_features.parquet")),
    "std_scores": str(input_path("diet_scores_standard.parquet")),
    "lifestyle": str(input_path("lifestyle_features.parquet")),
    "ai_share": str(input_path("ai_logging_share_by_person.csv")),
}
DB = str(levels_db())
D, _ = ga.build(INPUTS, DB)

Rr = pd.read_csv(table_path("food_group_rules.csv"))
fim = pd.read_parquet(input_path("food_identity_map.parquet"))

# ---------------------------------------------------------------------------
# 2. Query complete food-logging days (+/-90 days around anchor lab draw)
# ---------------------------------------------------------------------------
con = duckdb.connect(DB, read_only=True)
anc = D[["USER_ID", "anchor_date"]].copy()
anc["start"] = pd.to_datetime(anc.anchor_date) - pd.Timedelta(days=90)
anc["end"] = pd.to_datetime(anc.anchor_date) + pd.Timedelta(days=91)
con.register("anc", anc[["USER_ID", "start", "end"]])

it = con.sql(
    """
    SELECT m.USER_ID,
           f.CLIENT_TIME AS ct,
           lower(trim(coalesce(m.FOOD_ITEM_NAME, ''))) AS nm,
           m.CALORIES AS kcal,
           m.CARBS AS carb
    FROM macro_nutrients m
    JOIN anc a
      ON m.USER_ID = a.USER_ID
     AND m.TIMESTAMP >= a.start
     AND m.TIMESTAMP < a.end
    LEFT JOIN food_logs f ON f.ID = m.LOG_ID
    WHERE m.CALORIES > 0 AND m.CALORIES < 3000
    """
).df()
it["ct"] = pd.to_datetime(it.ct)
it["ld"] = (it.ct - pd.Timedelta(hours=4)).dt.date  # local food day begins at 04:00
dk = it.groupby(["USER_ID", "ld"]).kcal.transform("sum")
it = it[(dk >= 800) & (dk <= 6000)].copy()

# ---------------------------------------------------------------------------
# 3. Classify logged items into 29 food groups (+ unclassified) via 38 rules
# ---------------------------------------------------------------------------
fm = fim.assign(raw=fim.raw_name.str.lower().str.strip()).drop_duplicates("raw").set_index("raw")
un = pd.DataFrame({"nm": it.nm.unique()})
un["txt"] = un.nm.map(fm.merged_label).fillna(un.nm).astype(str).str.lower()

rules = [
    (
        r.food_group,
        re.compile(r.include_regex, re.I),
        re.compile(r.exclude_regex, re.I)
        if isinstance(r.exclude_regex, str) and r.exclude_regex.strip()
        else None,
    )
    for r in Rr.sort_values("order").itertuples()
]


def g(text: str) -> str:
    """Return the first matching food group among the 38 ordered regex rules."""
    for fg_name, inc_re, exc_re in rules:
        if inc_re.search(text) and not (exc_re and exc_re.search(text)):
            return fg_name
    return "other / unclassified"


un["grp"] = [g(s) for s in un.txt]
it = it.merge(un[["nm", "grp"]], on="nm")

peA = it.groupby(["USER_ID", "grp"]).kcal.sum().unstack(fill_value=0)
peA = peA.div(peA.sum(axis=1), axis=0) * 100.0
pe = peA.drop(columns=["other / unclassified"]).loc[lambda x: x.index.isin(D.USER_ID)]

dfg = it.groupby(["USER_ID", "ld", "grp"]).kcal.sum().unstack(fill_value=0)
dfg = dfg[dfg.index.get_level_values(0).isin(pe.index)]
dfr = dfg.reset_index()
grpcols = [c for c in dfr.columns if c not in ("USER_ID", "ld")]
nd_all = dfr.groupby("USER_ID").size()

# Principal components of the 29 food-group energy shares
mu, sd_ = pe.mean(), pe.std()
Z = (pe - mu) / sd_
U, s, Vt = svd(Z.values, full_matrices=False)
load = pd.DataFrame(Vt[:2].T, index=pe.columns, columns=["PC1", "PC2"])
if (Z @ load.PC1).corr(pe["refined grains"]) < 0:
    load["PC1"] *= -1
if (Z @ load.PC2).corr(pe["red meat"]) < 0:
    load["PC2"] *= -1
pcs = pd.DataFrame({"PC1": Z @ load.PC1, "PC2": Z @ load.PC2})

# ---------------------------------------------------------------------------
# 4. Attach hsCRP (nearest draw within +/-90 d, <= 10 mg/L) and exercise hours
# ---------------------------------------------------------------------------
fit = lambda formula, data: smf.ols(formula, data=data).fit(cov_type="HC3")
P = lambda b: 100.0 * np.exp(b) - 100.0  # log-scale coefficient -> % difference

lab = (
    con.execute(
        "SELECT USER_ID, CAST(coalesce(DRAW_DATE, TIMESTAMP) AS DATE) AS dd, VALUE "
        "FROM labs WHERE TYPE = 'hscrp'"
    )
    .df()
    .merge(D[["USER_ID", "anchor_date"]], on="USER_ID")
)
lab["off"] = (pd.to_datetime(lab.dd) - pd.to_datetime(lab.anchor_date)).dt.days
sc = (
    lab[(lab.off.abs() <= 90) & (lab.VALUE > 0)]
    .assign(a=lambda x: x.off.abs())
    .sort_values(["USER_ID", "a"])
    .drop_duplicates("USER_ID")
    .set_index("USER_ID")
    .VALUE
)

H = D.set_index("USER_ID").join(pcs).reset_index()
H["crp"] = H.USER_ID.map(sc)
H["ln_crp"] = np.where(H.crp <= 10, np.log(H.crp), np.nan)
H["ln_ins"] = np.log(H.fasting_insulin.where(H.fasting_insulin > 0))
H["ln_cgm"] = np.log(H.cgm_mean_glucose)
H["ln_a1c"] = np.log(H.a1c.where(H.a1c > 0))
H["steps2k"] = np.where(H.steps_ok.astype(bool), H.steps_mean / 2000.0, np.nan)
H["exd"] = H.ex_days_per_wk

cats = ["WALKING", "VIGOROUS_CARDIO", "STRENGTH"]
sel = ", ".join([f"sum(coalesce(d.EX_DURATION_MIN_{c}, 0)) AS min_{c.lower()}" for c in cats])
ex = (
    con.sql(
        f"""
        SELECT d.USER_ID, count(*) AS ndays, {sel}
        FROM daily_exposures d
        JOIN anc a ON d.USER_ID = a.USER_ID AND d.DAY >= a.start AND d.DAY < a.end
        GROUP BY 1
        """
    )
    .df()
    .set_index("USER_ID")
)
for c in cats:
    v = 7.0 * ex[f"min_{c.lower()}"] / ex.ndays / 60.0
    ex[c.lower()[:4] + "_h"] = v.clip(upper=v.quantile(0.99))

# ---------------------------------------------------------------------------
# 5. Aggregate 29 groups into the 3 broad food categories (units of 5% energy)
# ---------------------------------------------------------------------------
WP = [
    "vegetables", "fruit", "legumes", "nuts & seeds",
    "whole grains", "avocado & olives", "soy foods", "starchy vegetables",
]
RF = [
    "refined grains", "sweets & added sugars", "sugary drinks",
    "fruit juice", "savory snacks", "potatoes", "mixed dishes",
]
AN = [
    "red meat", "processed meat", "poultry", "eggs",
    "fish & seafood", "cheese", "cream & butter", "milk & yogurt",
]
OT = [c for c in pe.columns if c not in WP + RF + AN]
CAT = {
    **{grp: "Whole plant" for grp in WP},
    **{grp: "Animal" for grp in AN},
    **{grp: "Refined or processed" for grp in RF},
    **{grp: "Other" for grp in OT},
}

comp = pd.DataFrame({
    "wp5": pe[WP].sum(axis=1) / 5.0,
    "rf5": pe[RF].sum(axis=1) / 5.0,
    "an5": pe[AN].sum(axis=1) / 5.0,
    "ot5": pe[OT].sum(axis=1) / 5.0,
})
G = H.set_index("USER_ID").join(ex[["vigo_h", "stre_h", "walk_h"]]).join(comp).reset_index()
G["q"] = (G.PC1 - G.PC1.mean()) / G.PC1.std()
G["s"] = (G.PC2 - G.PC2.mean()) / G.PC2.std()
G["st"] = (G.steps2k - G.steps2k.mean()) / G.steps2k.std()
G["ed"] = (G.exd - G.exd.mean()) / G.exd.std()
G["act"] = (G.st + G.ed) / 2.0
G["act"] = (G.act - G.act.mean()) / G.act.std()
G["un5"] = (100.0 - 5.0 * (G.wp5 + G.rf5 + G.an5 + G.ot5)) / 5.0

MK = {
    "ApoB": "ln_apob",
    "LDL-C": "ln_ldl",
    "HDL-C": "ln_hdl",
    "Triglycerides": "ln_tg",
    "Fasting insulin": "ln_ins",
    "CGM mean glucose": "ln_cgm",
    "HbA1c": "ln_a1c",
    "hsCRP": "ln_crp",
}
MKS8 = dict(MK)
CORE = ["ln_apob", "ln_ins", "ln_cgm", "ln_tg", "ln_a1c"]
MAIN = ["ApoB", "Fasting insulin", "CGM mean glucose", "hsCRP"]
SECO = ["LDL-C", "HDL-C", "Triglycerides", "HbA1c"]


def shares(groups_wp=WP, groups_rf=RF, groups_an=AN, extra=None, src=pe) -> pd.DataFrame:
    """Compute per-person food-category shares in units of 5% of total logged energy."""
    used = set(groups_wp) | set(groups_rf) | set(groups_an)
    out_cols = {
        "wp5": src[groups_wp].sum(axis=1) / 5.0,
        "rf5": src[groups_rf].sum(axis=1) / 5.0,
        "an5": src[groups_an].sum(axis=1) / 5.0,
    }
    if extra:
        for k, v in extra.items():
            out_cols[k] = src[v].sum(axis=1) / 5.0
            used |= set(v)
    out_cols["ot5"] = src[[c for c in src.columns if c not in used]].sum(axis=1) / 5.0
    out_df = pd.DataFrame(out_cols)
    out_df["un5"] = (100.0 - 5.0 * out_df.sum(axis=1)) / 5.0
    return out_df


def frame(sh: pd.DataFrame) -> pd.DataFrame:
    """Join recomputed 5%-energy shares onto the person-level covariate/outcome frame."""
    keep_cols = [c for c in G.columns if c not in ("wp5", "rf5", "an5", "ot5", "un5")]
    return G[keep_cols].set_index("USER_ID").join(sh).reset_index()


def shares_from(day_subset: pd.DataFrame) -> pd.DataFrame:
    """Recompute 5%-energy category shares from a subset of complete person-days."""
    tot = day_subset.groupby("USER_ID")[grpcols].sum()
    pct_e = tot.div(tot.sum(axis=1), axis=0) * 100.0
    return shares(src=pct_e[pe.columns])


G0 = frame(shares())
G = G0.copy()
