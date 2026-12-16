"""End-to-end synthetic demonstration of the Paper 2 analytical pipeline (zero real participant data).

Demonstrates every core methodological step on 300 simulated free-living adults so readers can
clone the repository, run this script immediately, and inspect or adapt the exact methods:
  1. Ordered 38-rule food-group classification of free-text meal logs (`dietpaper.food_classifier`)
  2. Multi-day reliability & Spearman-Brown logging-depth attenuation (`dietpaper.reliability`)
  3. Energy-residualized low-carbohydrate and Mediterranean diet scores (`dietpaper.diet_scores`)
  4. Equal-calorie food-share substitution OLS with HC3 SEs & diet/activity variance partitioning
     (`dietpaper.substitution`)

Run:
    python examples/demo_pipeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dietpaper.food_classifier import FoodClassifier
from dietpaper.reliability import variance_ratio
from dietpaper.diet_scores import compute_low_carb_scores, energy_residualize
from dietpaper.substitution import fit_substitution_model, partition_variance


def demo_food_classifier() -> None:
    print("=" * 78)
    print("1. ORDERED 38-RULE FOOD CLASSIFIER (source_data/food_group_rules.csv)")
    print("=" * 78)
    clf = FoodClassifier()
    sample_items = [
        "grilled wild salmon",
        "rolled oats with blueberries",
        "white toast with strawberry jam",
        "ribeye steak",
        "bacon and cheddar omelet",
        "roasted sweet potato",
        "french fries",
        "avocado toast",
        "chicken burrito bowl",
        "black coffee",
        "whey protein shake",
        "mixed nuts and chia seeds",
    ]
    rows = [{"food_item": item, "food_group": (g := clf.classify(item)), "category": clf.category(g)} for item in sample_items]
    print(pd.DataFrame(rows).to_string(index=False))
    print()


def simulate_synthetic_cohort(n_users: int = 300, n_days: int = 21, seed: int = 2026) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a purely synthetic multiweek diet, activity, and biomarker dataset for demonstration."""
    rng = np.random.default_rng(seed)

    # True habitual 3-category diet composition (Dirichlet draws; + small Other/Unclassified shares)
    raw_shares = rng.dirichlet([2.8, 3.6, 2.6], size=n_users)
    ot_pct = rng.uniform(5.0, 11.0, size=n_users)
    un_pct = rng.uniform(1.5, 4.5, size=n_users)
    scale = 100.0 - ot_pct - un_pct
    wp_true = raw_shares[:, 0] * scale
    an_true = raw_shares[:, 1] * scale
    rf_true = raw_shares[:, 2] * scale

    # Simulate 21 daily logs per person with realistic day-to-day noise (refined noisiest, whole plant steadiest)
    daily_records = []
    for uid in range(n_users):
        wp_d = np.clip(wp_true[uid] + rng.normal(0, 14.0, n_days), 0, 95)
        an_d = np.clip(an_true[uid] + rng.normal(0, 16.5, n_days), 0, 95)
        rf_d = np.clip(rf_true[uid] + rng.normal(0, 20.0, n_days), 0, 95)
        tot = wp_d + an_d + rf_d + ot_pct[uid] + un_pct[uid]
        for day in range(n_days):
            daily_records.append(
                {
                    "user_id": uid,
                    "day": day + 1,
                    "wp_pct": 100.0 * wp_d[day] / tot[day],
                    "an_pct": 100.0 * an_d[day] / tot[day],
                    "rf_pct": 100.0 * rf_d[day] / tot[day],
                    "ot_pct": 100.0 * ot_pct[uid] / tot[day],
                    "un_pct": 100.0 * un_pct[uid] / tot[day],
                }
            )
    daily_df = pd.DataFrame(daily_records)

    # Person-level observed 21-day means (scaled per 5% of energy)
    person = daily_df.groupby("user_id")[["wp_pct", "an_pct", "rf_pct", "ot_pct", "un_pct"]].mean().reset_index()
    for p in ("wp", "an", "rf", "ot", "un"):
        person[f"{p}5"] = person[f"{p}_pct"] / 5.0

    # Covariates, activity, and synthetic macro breakdown for diet scores
    person["age"] = rng.normal(45.0, 11.0, size=n_users).clip(22, 76)
    person["sex"] = rng.choice(["F", "M"], size=n_users)
    person["ln_kcal"] = np.log(rng.normal(2050.0, 380.0, size=n_users).clip(1100, 3400))
    person["steps2k"] = rng.normal(4.3, 1.5, size=n_users).clip(1.0, 10.0)
    person["exd"] = rng.normal(3.6, 1.9, size=n_users).clip(0.0, 7.0)

    # Synthetic macronutrient shares aligned with food categories for LCD scoring
    person["refined_carb_pct"] = (0.72 * person["rf_pct"] + rng.normal(0, 2.0, n_users)).clip(1, 70)
    person["whole_carb_pct"] = (0.55 * person["wp_pct"] + rng.normal(0, 2.0, n_users)).clip(1, 65)
    person["carb_pct"] = (person["refined_carb_pct"] + person["whole_carb_pct"]).clip(5, 75)
    person["plant_protein_pct"] = (0.18 * person["wp_pct"] + rng.normal(0, 1.0, n_users)).clip(1, 25)
    person["animal_protein_pct"] = (0.42 * person["an_pct"] + rng.normal(0, 1.5, n_users)).clip(1, 45)
    person["plant_fat_pct"] = (0.27 * person["wp_pct"] + rng.normal(0, 1.5, n_users)).clip(1, 40)
    person["animal_fat_pct"] = (0.55 * person["an_pct"] + rng.normal(0, 2.0, n_users)).clip(1, 50)

    # Synthetic biomarkers encoding distinct lipid vs insulin/glycemic pathways (purely illustrative!)
    wp5_t, an5_t, rf5_t = wp_true / 5.0, an_true / 5.0, rf_true / 5.0
    sex_m = (person["sex"] == "M").astype(float)
    person["ln_apob"] = (
        np.log(88.0)
        + 0.026 * an5_t
        + 0.006 * rf5_t
        - 0.002 * person["steps2k"]
        + 0.004 * (person["age"] - 45.0)
        + 0.06 * sex_m
        + rng.normal(0, 0.21, size=n_users)
    )
    person["ln_ins"] = (
        np.log(5.5)
        + 0.060 * rf5_t
        + 0.014 * an5_t
        - 0.060 * person["steps2k"]
        - 0.045 * person["exd"]
        + rng.normal(0, 0.45, size=n_users)
    )
    person["ln_cgm"] = (
        np.log(99.0)
        + 0.012 * rf5_t
        + 0.002 * an5_t
        - 0.006 * person["exd"]
        + 0.0015 * (person["age"] - 45.0)
        + rng.normal(0, 0.08, size=n_users)
    )
    return daily_df, person


def main() -> None:
    print("\n[SYNTHETIC DEMO] All numbers below come from simulated data, not study participants.\n")
    demo_food_classifier()

    daily_df, person = simulate_synthetic_cohort()

    print("=" * 78)
    print("2. MULTI-DAY LOGGING RELIABILITY & SPEARMAN-BROWN k80 (300 synthetic users x 21 days)")
    print("=" * 78)
    rel_rows = []
    for col, label in [("wp_pct", "Whole plant"), ("an_pct", "Animal"), ("rf_pct", "Refined or processed")]:
        stats = variance_ratio(daily_df, "user_id", col)
        rel_rows.append(
            {
                "category": label,
                "variance_ratio_r": round(stats["variance_ratio_r"], 2),
                "days_for_80pct_k80": round(stats["k80_days"], 1),
                "recovery_at_2d_%": round(stats["recovery_at_2d_pct"], 1),
                "recovery_at_14d_%": round(stats["recovery_at_14d_pct"], 1),
            }
        )
    print(pd.DataFrame(rel_rows).to_string(index=False))
    print()

    print("=" * 78)
    print("3. EQUAL-CALORIE SUBSTITUTION MODELS (OLS + HC3, per 5% energy and per 1 SD)")
    print("=" * 78)
    for col, label in [("ln_apob", "ApoB"), ("ln_ins", "Fasting insulin"), ("ln_cgm", "24-h CGM glucose")]:
        res = fit_substitution_model(person, col, log_outcome=True)
        res["outcome"] = label
        cols = ["outcome", "contrast", "est_per_5pctE", "est_per_SD", "p"]
        print(res[cols].round({"est_per_5pctE": 2, "est_per_SD": 2, "p": 4}).to_string(index=False))
        print()

    print("=" * 78)
    print("4. DIET vs ACTIVITY VARIANCE PARTITION (incremental R^2, percentage points)")
    print("=" * 78)
    vp_rows = []
    for col, label in [("ln_apob", "ApoB"), ("ln_ins", "Fasting insulin"), ("ln_cgm", "24-h CGM glucose")]:
        vp = partition_variance(person, col)
        vp["outcome"] = label
        vp_rows.append(vp)
    vp_df = pd.DataFrame(vp_rows)[["outcome", "R2_diet_only", "R2_shared", "R2_activity_only", "R2_total"]]
    print(vp_df.round(2).to_string(index=False))
    print()

    print("=" * 78)
    print("5. HEALTHY vs ANIMAL LOW-CARBOHYDRATE DIET SCORES (energy-residualized, per 1 SD)")
    print("=" * 78)
    lcd = compute_low_carb_scores(person)
    for sc in ("lcd_healthy", "lcd_animal"):
        person[f"z_{sc}"] = energy_residualize(lcd[sc], person["ln_kcal"])
    import statsmodels.formula.api as smf
    score_rows = []
    for sc, label in [("z_lcd_healthy", "Healthy low-carb"), ("z_lcd_animal", "Animal-based low-carb")]:
        for col, mlab in [("ln_apob", "ApoB"), ("ln_ins", "Fasting insulin")]:
            m = smf.ols(f"{col} ~ {sc} + steps2k + exd + age + C(sex) + ln_kcal", data=person).fit(cov_type="HC3")
            score_rows.append(
                {
                    "diet_score": label,
                    "biomarker": mlab,
                    "pct_diff_per_SD": round(100.0 * np.expm1(m.params[sc]), 2),
                    "p": round(float(m.pvalues[sc]), 4),
                }
            )
    print(pd.DataFrame(score_rows).to_string(index=False))
    print("\nSynthetic demo completed cleanly.")


if __name__ == "__main__":
    main()
