"""dietpaper: Shared scientific methods and figure helpers for Paper 2.

Multiweek digital food logging and wearable activity resolve diet and exercise
trade-offs across glucose, insulin, inflammation, and apolipoprotein B
(Ginart & Loesche, 2026).

Public modules (runnable with zero restricted data):
  - dietpaper.paths           Repository, source_data, and output directory resolution
  - dietpaper.style           Shared publication color palette and Matplotlib helpers
  - dietpaper.food_classifier Ordered 38-rule food-group classifier (Table S1)
  - dietpaper.diet_scores     Energy-residualized dietary pattern scoring helpers
  - dietpaper.substitution    Equal-calorie substitution OLS (HC3) & variance partitioning
  - dietpaper.reliability     Spearman-Brown multi-day logging-depth attenuation math
"""
from .paths import REPO_ROOT, SOURCE_DATA_DIR, DEFAULT_FIGURES_DIR, source_data_path
from .food_classifier import FoodClassifier, WHOLE_PLANT, ANIMAL, REFINED, OTHER, CATEGORY_MAP
from .reliability import variance_ratio, attenuation_factor, days_for_target_signal
from .substitution import fit_substitution_model, partition_variance, pct_from_log

__all__ = [
    "REPO_ROOT",
    "SOURCE_DATA_DIR",
    "DEFAULT_FIGURES_DIR",
    "source_data_path",
    "FoodClassifier",
    "WHOLE_PLANT",
    "ANIMAL",
    "REFINED",
    "OTHER",
    "CATEGORY_MAP",
    "variance_ratio",
    "attenuation_factor",
    "days_for_target_signal",
    "fit_substitution_model",
    "partition_variance",
    "pct_from_log",
]
