"""Audit the fixed-score comparison in Table S5B using training-only score selection.

Run with the paper's environment, restricted local inputs, and a path to its checkout.
Only aggregate, outcome-level results leave memory.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import runpy
import sys

import numpy as np
import patsy


HERE = Path.cwd()
SCORES = [
    ("Mediterranean", "z_med_score"),
    ("Plant-based (PDI)", "z_pdi"),
    ("Healthful plant-based (hPDI)", "z_hpdi"),
    ("Unhealthful plant-based (uPDI)", "z_updi"),
    ("Low-carb, overall", "z_lcd_overall"),
    ("Low-carb, animal", "z_lcd_animal"),
    ("Low-carb, plant", "z_lcd_plant"),
    ("Low-carb, healthy", "z_lcd_healthy"),
    ("Low-carb, unhealthy", "z_lcd_unhealthy"),
    ("Inflammatory index (EDIP)", "z_edip_srv"),
    ("Hyperinsulinemia index (EDIH)", "z_edih_srv"),
    ("Fiber density", "z_fiber_g_per_1000kcal"),
]
OUTCOMES = [
    ("ApoB", "ln_apob"),
    ("Fasting insulin", "ln_ins"),
    ("CGM mean glucose", "ln_cgm"),
    ("hsCRP", "ln_crp"),
    ("HDL-C", "ln_hdl"),
]
SHARES = ["rf5", "an5", "ot5", "un5"]


def fit_split(base, obs, train, test):
    """Fit OLS by partial regression. The base terms are common to all 13 candidates."""
    # Every coefficient below uses training rows only. Column zero is the log outcome.
    residual = obs - base @ np.linalg.lstsq(base[train], obs[train], rcond=None)[0]
    y, shares, scores = residual[:, 0], residual[:, 1:5], residual[:, 5:]
    b = np.linalg.lstsq(shares[train], y[train], rcond=None)[0]
    ss = (scores[train] ** 2).sum(axis=0)
    if np.any(ss <= 0):
        raise ValueError("Score lacks variation in this training split")
    slopes = (scores[train].T @ y[train]) / ss
    # For the same outcome and base terms, maximizing training incremental R²
    # equals maximizing the training residual sum of squares saved by that score.
    winner = int(np.argmax(ss * slopes**2))
    pred = np.column_stack([
        shares[test] @ b,
        scores[test, winner] * slopes[winner],
        scores[test] * slopes,
    ])
    improvement = (y[test, None]**2 - (y[test, None] - pred)**2).sum(axis=0)
    return winner, improvement


def benchmark(frame, base_formula, label, col, locked):
    sample = frame.dropna(subset=[col]).reset_index(drop=True)
    n = len(sample)
    if sample["USER_ID"].nunique() != n:
        raise ValueError("Expected one row per participant")
    base = np.asarray(patsy.dmatrix(base_formula, sample, NA_action="raise"))
    obs = sample[[col] + SHARES + [key for _, key in SCORES]].to_numpy(dtype=float)
    if not (np.isfinite(obs).all() and np.isfinite(base).all()):
        raise ValueError("All candidate models must use the same complete cases")
    ids = np.arange(n)
    fixed_index, _ = fit_split(base, obs, ids, ids)
    fixed_label = SCORES[fixed_index][0]
    tss = ((obs[:, 0] - obs[:, 0].mean())**2).sum()
    counts = np.zeros(len(SCORES), dtype=int)
    repeats = []
    for seed in range(42, 52):
        saved = np.zeros(2 + len(SCORES))
        folds = np.array_split(np.random.default_rng(seed).permutation(ids), 10)
        for test in folds:
            train = np.setdiff1d(ids, test)
            winner, improvement = fit_split(base, obs, train, test)
            counts[winner] += 1
            saved += improvement
        repeats.append(100 * saved / tss)

    means = np.mean(repeats, axis=0)
    fixed_value = means[fixed_index + 2]
    best_cv_index = int(np.argmax(means[2:]))
    # Verify both original benchmark values, sample size, and the selected label.
    for model, value in [
        ("Primary food-share substitution model (4 terms)", means[0]),
        ("Best single score: " + fixed_label, fixed_value),
    ]:
        ref = locked[(label, model)]
        if n != int(ref["n"]):
            raise ValueError("Sample size differs from Table S5B")
        np.testing.assert_allclose(value, float(ref["dR2_cv10x10"]), rtol=0, atol=1e-8)

    return dict(
        outcome=label, n=n, folds_total=int(counts.sum()),
        score_selected_full_sample=fixed_label,
        folds_selecting_same_score=int(counts[fixed_index]),
        food_share_cv_delta_r2_pp=means[0],
        full_sample_selected_score_cv_delta_r2_pp=fixed_value,
        training_selected_score_cv_delta_r2_pp=means[1],
        food_share_minus_training_selected_pp=means[0] - means[1],
        highest_observed_cv_score=SCORES[best_cv_index][0],
        highest_observed_cv_delta_r2_pp=means[best_cv_index + 2],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path, help="Path to levels-plc-paper2-diet-activity")
    root = parser.parse_args().repo.resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root / "lib"))
    context = runpy.run_path(str(root / "lib/common.py"), init_globals={"REPO_ROOT": str(root)})
    with (root / "results/locked/diet_score_r2_cv_S.csv").open(newline="") as f:
        locked = {(r["outcome"], r["model"]): r for r in csv.DictReader(f)}
    formula = "steps2k+exd+" + context["ga"].BASE
    results = [benchmark(context["S"], formula, label, col, locked) for label, col in OUTCOMES]
    with (HERE / "training_fold_selection.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print("Verified the ten locked R² values and wrote five aggregate rows.")


if __name__ == "__main__":
    main()
