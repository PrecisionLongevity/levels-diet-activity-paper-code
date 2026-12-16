"""Independent sensitivity checks for cohort eligibility thresholds and repeat-draw timing.
Run via lib/run_script.py. Only model-level summaries leave memory.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

# Reuse the study's read-only connection, food coding, complete-day frame and HC3 model.
_setup = Path(REPO_ROOT, "lib", "common.py")
exec(compile(_setup.read_text(), str(_setup), "exec"), globals())

targets = {"ApoB": ("ln_apob", "an5"), "Fasting insulin": ("ln_ins", "rf5")}
results = []


def record(window, marker, fit_result, term, people, paired=False):
    if people < 10:
        raise ValueError("Cannot report a small cell")
    estimate, lo, hi, pvalue = contrast(fit_result, f"{term} = 0", True)
    results.append(dict(
        window=window, marker=marker,
        replacement="animal" if term == "an5" else "refined or processed",
        reference="whole plant", n_people=people,
        n_pairs=int(fit_result.nobs) if paired else None,
        estimate_pct=estimate, ci95_low_pct=lo, ci95_high_pct=hi, p=pvalue,
    ))


def fit_anchor(window, cohort, markers):
    for marker in markers:
        outcome, term = targets[marker]
        fit_result = hc3(f"{outcome} ~ {MAINF}", cohort)
        if fit_result.nobs != cohort.USER_ID.nunique():
            raise ValueError("Unexpected row loss or duplicate participant in anchor model")
        record(window, marker, fit_result, term, len(cohort))


# Eligibility uses the actual exposure days, including the 04:00 food-day boundary
# and steps in [500, 50000], as derived in inputs_build/05_lifestyle_features.py.
step_days = pd.read_parquet(input_path("lifestyle_features.parquet"),
                            columns=["USER_ID", "step_days_valid"]).set_index("USER_ID").step_days_valid
strict = S.USER_ID.map(nd_all).ge(14) & S.USER_ID.map(step_days).ge(14)
fit_anchor("anchor_primary", S, ["ApoB"])
fit_anchor("anchor_strict_14_days", S.loc[strict], ["ApoB"])

# Figure S2C changes only food shares. Keep the primary model's full-window covariates.
days = dfr.merge(S[["USER_ID", "anchor_date"]], on="USER_ID", validate="many_to_one")
offset = (pd.to_datetime(days.ld) - pd.to_datetime(days.anchor_date)).dt.days
for window, select in [("before", offset < 0), ("on_or_after", offset >= 0), ("after", offset > 0)]:
    use = days.loc[select]
    use = use[use.groupby("USER_ID").ld.transform("size") >= 7]
    food = shares_from(use)
    subset = S.drop(columns=food.columns).merge(food, on="USER_ID", validate="one_to_one")
    fit_anchor(window, subset, targets)

# Rebuild the two diet-only repeat-draw examples from the full cohort (not just S).
# Retain all dates when determining which positive measurements are consecutive.
con.register("timing_people", D[["USER_ID"]])
labs = con.sql("""
    SELECT l.USER_ID, l.TYPE AS marker_type,
           CAST(coalesce(l.DRAW_DATE,l.TIMESTAMP) AS DATE) AS dd, avg(l.VALUE) AS val
    FROM labs l JOIN timing_people USING (USER_ID)
    WHERE l.TYPE IN ('apo_b','fasting_insulin') AND l.VALUE > 0
    GROUP BY ALL
""").df()
labs["dd"] = pd.to_datetime(labs.dd)
labs = labs[labs.groupby(["USER_ID", "marker_type"]).dd.transform("size") >= 2]
dates = labs[["USER_ID", "dd"]].drop_duplicates().reset_index(drop=True)
dates["draw_id"] = np.arange(len(dates))
con.register("timing_dates", dates)
# As in a15, the end boundary tests the macro timestamp. Day completeness uses
# food-log local midnight. Recheck it after dropping draw-date timestamps.
items = con.sql("""
    SELECT d.draw_id, CAST(f.CLIENT_TIME AS DATE) AS local_day,
           m.TIMESTAMP < d.dd AS pre_only,
           lower(trim(coalesce(m.FOOD_ITEM_NAME,''))) AS nm, sum(m.CALORIES) AS kcal
    FROM timing_dates d JOIN macro_nutrients m ON m.USER_ID=d.USER_ID
      AND m.TIMESTAMP >= d.dd - INTERVAL 60 DAY AND m.TIMESTAMP < d.dd + INTERVAL 1 DAY
    LEFT JOIN food_logs f ON f.ID=m.LOG_ID
    WHERE m.CALORIES > 0 AND m.CALORIES < 3000
    GROUP BY ALL
""").df()
names = pd.Series(items.nm.unique())
groups = names.map(fm.merged_label).fillna(names).astype(str).str.lower().map(g)
labels = {**dict.fromkeys(WP, "wp5"), **dict.fromkeys(AN, "an5"),
          **dict.fromkeys(RF, "rf5"), "other / unclassified": "un5"}
items["cat"] = items.nm.map(dict(zip(names, groups.map(labels).fillna("ot5"))))

for window, eligible in [("repeat_inclusive", items), ("repeat_exclusive", items[items.pre_only])]:
    total = eligible.groupby(["draw_id", "local_day"]).kcal.transform("sum")
    valid = eligible[total.between(800, 6000)]
    energy = valid.groupby(["draw_id", "cat"]).kcal.sum().unstack(fill_value=0)
    counts = valid.groupby("draw_id").local_day.nunique()
    shares5 = energy.div(energy.sum(axis=1), axis=0) * 20
    shares5["log_kcal"] = np.log(energy.sum(axis=1) / counts)
    draws = dates.merge(shares5.loc[counts >= 7], on="draw_id")
    obs = labs.merge(draws, on=["USER_ID", "dd"]).sort_values(["USER_ID", "dd"])
    obs["log_lab"] = np.log(obs.val)
    for code, marker in [("apo_b", "ApoB"), ("fasting_insulin", "Fasting insulin")]:
        frame_lab = obs.loc[obs.marker_type == code]
        changes = frame_lab.groupby("USER_ID")[["log_lab", "rf5", "an5", "ot5", "un5", "log_kcal", "dd"]].diff()
        changes["gap"] = changes.dd.dt.days
        pairs = changes.loc[changes.gap >= 60]
        clusters = frame_lab.loc[pairs.index, "USER_ID"]
        model = smf.ols("log_lab ~ rf5 + an5 + ot5 + un5 + log_kcal + gap", pairs,
                        missing="raise").fit(cov_type="cluster", cov_kwds={"groups": clusters})
        record(window, marker, model, targets[marker][1], clusters.nunique(), paired=True)

con.close()
output = pd.DataFrame(results)
output["n_pairs"] = output.n_pairs.astype("Int64")
output.to_csv("timing_sensitivity.csv", index=False, float_format="%.12g")
print(output.to_string(index=False))
