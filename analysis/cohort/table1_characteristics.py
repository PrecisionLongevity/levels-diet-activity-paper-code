"""Manuscript Table 1: Baseline characteristics of all participants (n = 3,970) and the analytic sample (n = 2,641).

Output:
  table1.md (verified against `results/locked/table1.md`)

Notes:
  Complete logged days (`nd_all` from `lib/cohort_setup.py`) count days with 800-6,000 kcal
  using a 04:00 local-day boundary within +/-90 days of the anchor laboratory draw.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())


def median_iqr(series: pd.Series, decimals: int = 0) -> tuple[str, int]:
    clean = series.dropna()
    fmt = "{:." + str(decimals) + "f}"
    summary = f"{fmt.format(clean.median())} ({fmt.format(clean.quantile(0.25))}–{fmt.format(clean.quantile(0.75))})"
    return summary, len(clean)


def format_cell(series: pd.Series, n_total: int, decimals: int = 0) -> str:
    summary, n_obs = median_iqr(series, decimals)
    return summary if n_obs == n_total else f"{summary} [n = {n_obs:,}]"


all_df, sample_df = G0, S
rows: list[tuple[str, str, str]] = [("n", f"{len(all_df):,}", f"{len(sample_df):,}")]

age_bands = [
    ("Age 20–39 y", [20, 30]),
    ("Age 40–49 y", [40]),
    ("Age 50–59 y", [50]),
    ("Age 60–69 y", [60]),
    ("Age ≥70 y", [70, 80, 100]),
]
fmt_n_pct = lambda mask: f"{int(mask.sum()):,} ({100.0 * mask.mean():.1f})"

for label, buckets in age_bands:
    rows.append((
        f"{label}, n (%)",
        fmt_n_pct(all_df.age_bucket.isin(buckets)),
        fmt_n_pct(sample_df.age_bucket.isin(buckets)),
    ))

rows.append((
    "Female, n (%)",
    fmt_n_pct(all_df.sex == "female"),
    fmt_n_pct(sample_df.sex == "female"),
))

logged_days = lambda df: nd_all.reindex(df.USER_ID.values)
whole_plant_pct = lambda df: 100.0 - 5.0 * (df.rf5 + df.an5 + df.ot5 + df.un5)

continuous_specs = [
    ("BMI, kg/m²", lambda d: d.bmi, 1),
    ("Complete logged days", logged_days, 0),
    ("AI-assisted share of logged energy, %", lambda d: d.ai_share * 100.0, 0),
    ("Energy intake, kcal/d", lambda d: d.kcal_complete_median, 0),
    ("Whole plant foods, % of energy", whole_plant_pct, 1),
    ("Animal foods, % of energy", lambda d: d.an5 * 5.0, 1),
    ("Refined or processed foods, % of energy", lambda d: d.rf5 * 5.0, 1),
    ("Other foods, % of energy", lambda d: d.ot5 * 5.0, 1),
    ("Animal protein, % of energy", lambda d: d.animal_protein_pct, 1),
    ("Fiber, g/1000 kcal", lambda d: d.fiber_g_per_1000kcal, 1),
    ("Daily steps", lambda d: d.steps_mean, 0),
    ("Exercise days, per wk", lambda d: d.ex_days_per_wk, 1),
    ("ApoB, mg/dL", lambda d: d.apo_b, 0),
    ("LDL-C, mg/dL", lambda d: d.ldl_cholesterol, 0),
    ("HDL-C, mg/dL", lambda d: d.hdl_cholesterol, 0),
    ("Triglycerides, mg/dL", lambda d: d.triglycerides, 0),
    ("Fasting insulin, µIU/mL", lambda d: d.fasting_insulin, 1),
    ("CGM mean glucose, mg/dL", lambda d: d.cgm_mean_glucose, 0),
    ("HbA1c, %", lambda d: d.a1c, 1),
    ("hsCRP, mg/L", lambda d: np.exp(d.ln_crp), 2),
]

for label, extractor, decimals in continuous_specs:
    col_all = pd.Series(np.asarray(extractor(all_df), dtype=float))
    col_sample = pd.Series(np.asarray(extractor(sample_df), dtype=float))
    rows.append((label, format_cell(col_all, len(all_df), decimals), format_cell(col_sample, len(sample_df), decimals)))

md_out = (
    "| Characteristic | All participants | Analytic sample |\n"
    "|---|---|---|\n"
    + "\n".join(f"| {char} | {c_all} | {c_samp} |" for char, c_all, c_samp in rows)
    + "\n"
)
with open("table1.md", "w") as fh:
    fh.write(md_out)
print(md_out)
