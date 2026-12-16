"""Spearman-Brown multi-day dietary reliability and regression-dilution attenuation helpers.

Under classical day-to-day measurement error (Beaton et al., AJCN 1979; Rosner et al., Stat Med 1989),
if `r = sigma^2_within / sigma^2_between` is the ratio of within-person daily variance to
between-person habitual variance, averaging `k` complete logged days recovers a fraction

    lambda(k) = 1 / (1 + r / k)

of the true habitual diet-biomarker association. Reaching target recovery `p` (e.g. 0.80) requires

    k_p = r * p / (1 - p)   (so k_80 = 4 * r).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def variance_ratio(daily_df: pd.DataFrame, user_col: str, value_col: str) -> dict[str, float]:
    """Estimate one-way random-effects within-person and between-person variance components."""
    grouped = daily_df.groupby(user_col)[value_col]
    counts = grouped.size()
    means = grouped.mean()
    n_users = len(counts)
    n_total = int(counts.sum())
    grand_mean = float(daily_df[value_col].mean())

    ss_within = float(grouped.apply(lambda s: ((s - s.mean()) ** 2).sum()).sum())
    ss_between = float((counts * (means - grand_mean) ** 2).sum())

    ms_within = ss_within / (n_total - n_users)
    ms_between = ss_between / (n_users - 1)
    n0 = (n_total - float((counts ** 2).sum()) / n_total) / (n_users - 1)

    var_within = ms_within
    var_between = max((ms_between - ms_within) / n0, 1e-12)
    r = var_within / var_between
    return {
        "n_users": float(n_users),
        "n_person_days": float(n_total),
        "var_within": float(var_within),
        "var_between": float(var_between),
        "variance_ratio_r": float(r),
        "k80_days": float(4.0 * r),
        "recovery_at_2d_pct": float(100.0 * attenuation_factor(2.0, r)),
        "recovery_at_14d_pct": float(100.0 * attenuation_factor(14.0, r)),
    }


def attenuation_factor(k_days: float | np.ndarray, r: float) -> float | np.ndarray:
    """Return expected fraction lambda(k) of habitual association recovered from `k_days` logged days."""
    return 1.0 / (1.0 + r / np.asarray(k_days, dtype=float))


def days_for_target_signal(r: float, target_fraction: float = 0.80) -> float:
    """Return logged days required to recover `target_fraction` (default 0.80) of habitual association."""
    return float(r * target_fraction / (1.0 - target_fraction))
