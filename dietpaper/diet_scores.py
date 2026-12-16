"""Reusable dietary pattern score formulas and energy-residualization helpers.

Implements the cohort-quantile scoring logic used for the study's standardized diet scores:
  - Healthy vs Unhealthy Low-Carbohydrate Diet scores (Shan et al., JAMA Intern Med 2020)
  - Animal vs Plant vs Overall Low-Carbohydrate Diet scores (Halton et al., N Engl J Med 2006)
  - Plant-Based Diet Indices (PDI, hPDI, uPDI; Satija et al., PLoS Med 2016)
  - Alternate Mediterranean Diet score (aMED; Fung et al., Am J Clin Nutr 2005)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def quantile_score(series: pd.Series, bins: int, *, reverse: bool = False) -> pd.Series:
    """Assign equal-sized rank quantile scores 0..(bins-1), reversed when lower intake is scored higher."""
    ranks = series.rank(method="first")
    scored = pd.qcut(ranks, bins, labels=False).astype(float)
    return (bins - 1) - scored if reverse else scored


def energy_residualize(score: pd.Series, ln_kcal: pd.Series) -> pd.Series:
    """Regress a diet score on log median daily energy intake and standardize residuals to mean 0, SD 1."""
    valid = pd.concat([score.rename("y"), ln_kcal.rename("x")], axis=1).dropna()
    resid = sm.OLS(valid["y"], sm.add_constant(valid["x"])).fit().resid
    z_resid = (resid - resid.mean()) / resid.std()
    return z_resid.reindex(score.index)


def compute_low_carb_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Overall, Animal, Plant, Healthy, and Unhealthy low-carbohydrate diet scores (0-30 scale).

    Expected columns (% of daily energy):
      carb_pct, plant_protein_pct, animal_protein_pct, plant_fat_pct, animal_fat_pct,
      refined_carb_pct, whole_carb_pct
    """
    out = pd.DataFrame(index=df.index)
    protein_pct = df["plant_protein_pct"] + df["animal_protein_pct"]
    fat_pct = df["plant_fat_pct"] + df["animal_fat_pct"]

    out["lcd_overall"] = (
        quantile_score(df["carb_pct"], 11, reverse=True)
        + quantile_score(protein_pct, 11)
        + quantile_score(fat_pct, 11)
    )
    out["lcd_animal"] = (
        quantile_score(df["carb_pct"], 11, reverse=True)
        + quantile_score(df["animal_protein_pct"], 11)
        + quantile_score(df["animal_fat_pct"], 11)
    )
    out["lcd_plant"] = (
        quantile_score(df["carb_pct"], 11, reverse=True)
        + quantile_score(df["plant_protein_pct"], 11)
        + quantile_score(df["plant_fat_pct"], 11)
    )
    out["lcd_healthy"] = (
        quantile_score(df["refined_carb_pct"], 11, reverse=True)
        + quantile_score(df["plant_protein_pct"], 11)
        + quantile_score(df["plant_fat_pct"], 11)
    )
    out["lcd_unhealthy"] = (
        quantile_score(df["whole_carb_pct"], 11, reverse=True)
        + quantile_score(df["animal_protein_pct"], 11)
        + quantile_score(df["animal_fat_pct"], 11)
    )
    return out


def compute_mediterranean_score(df: pd.DataFrame) -> pd.Series:
    """Compute a 9-component cohort-median alternate Mediterranean (aMED) score.

    Scores +1 for above-median intake of vegetables, fruit, legumes, nuts/seeds, whole grains,
    fish/seafood, and plant-to-animal fat ratio; +1 for below-median red & processed meat;
    and +1 for moderate alcohol intake (or 0 if absent).
    """
    positive = ["vegetables", "fruit", "legumes", "nuts_seeds", "whole_grains", "fish_seafood", "plant_fat_ratio"]
    score = pd.Series(0.0, index=df.index)
    for col in positive:
        if col in df.columns:
            score += (df[col] >= df[col].median()).astype(float)
    if "red_processed_meat" in df.columns:
        score += (df["red_processed_meat"] <= df["red_processed_meat"].median()).astype(float)
    if "alcohol_moderate" in df.columns:
        score += df["alcohol_moderate"].astype(float)
    return score
