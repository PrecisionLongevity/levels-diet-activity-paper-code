"""Agreement between the 29-group ordered regex rules and the diet-score keyword dictionary (Table S19).

Compares per-person energy shares from `pe` (38 ordered rules in `lib/cohort_setup.py`) with `fg_*`
columns in `diet_features.parquet` across the analytic sample S (n = 2,641).

Output:
  dictionary_agreement.csv (aggregates only; zero participant rows)
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

dfeat = pd.read_parquet(INPUTS["diet_features"]).set_index("USER_ID")
ids = S.USER_ID.values
fg_cols = [c for c in dfeat.columns if c.startswith("fg_") and c != "fg_meat_total"]

assert set(ids) <= set(dfeat.index) and set(ids) <= set(pe.index)
assert np.allclose(dfeat.loc[ids, fg_cols].sum(axis=1), 1.0)

shares_29 = pe.loc[ids]
unclassified_29 = 100.0 - shares_29.sum(axis=1)
shares_dict = dfeat.loc[ids, fg_cols].mul(100.0)

GROUP_MAP = [
    ("whole grains", ["whole grains"], ["fg_whole_grains"]),
    ("refined grains", ["refined grains"], ["fg_refined_grains"]),
    ("potatoes", ["potatoes"], ["fg_potatoes"]),
    ("fruit", ["fruit"], ["fg_fruit"]),
    ("fruit juice", ["fruit juice"], ["fg_fruit_juice"]),
    ("vegetables + starchy vegetables", ["vegetables", "starchy vegetables"], ["fg_vegetables"]),
    ("legumes + soy foods", ["legumes", "soy foods"], ["fg_legumes"]),
    ("nuts & seeds", ["nuts & seeds"], ["fg_nuts_seeds"]),
    ("avocado & olives + added fats & oils", ["avocado & olives", "added fats & oils"], ["fg_plant_oils_avocado"]),
    ("red meat", ["red meat"], ["fg_red_meat"]),
    ("processed meat", ["processed meat"], ["fg_processed_meat"]),
    ("poultry", ["poultry"], ["fg_poultry"]),
    ("fish & seafood", ["fish & seafood"], ["fg_fish_seafood"]),
    ("eggs", ["eggs"], ["fg_eggs"]),
    ("cheese + milk & yogurt", ["cheese", "milk & yogurt"], ["fg_dairy"]),
    ("cream & butter", ["cream & butter"], ["fg_butter_animal_fat"]),
    ("sweets & added sugars", ["sweets & added sugars"], ["fg_sweets_desserts"]),
    ("sugary drinks", ["sugary drinks"], ["fg_sugary_drinks"]),
    ("savory snacks", ["savory snacks"], ["fg_salty_snacks"]),
    ("mixed dishes (dictionary: pizza + fast food only)", ["mixed dishes"], ["fg_pizza", "fg_fast_food"]),
    ("alcohol", ["alcohol"], ["fg_alcohol"]),
    ("coffee, tea & unsweetened drinks", ["coffee, tea & unsweetened drinks"], ["fg_coffee_tea", "fg_diet_drinks"]),
    ("condiments, sauces & seasonings", ["condiments, sauces & seasonings"], ["fg_condiments_sauces"]),
    ("plant milks", ["plant milks"], ["fg_plant_milk"]),
    ("protein supplements", ["protein supplements"], ["fg_protein_supplements"]),
    ("unclassified / unmapped", None, ["fg_unmapped"]),
]

CATEGORY_MAP = [
    ("Whole plant (category, approximate)", WP, ["fg_whole_grains", "fg_fruit", "fg_vegetables", "fg_legumes", "fg_nuts_seeds"]),
    ("Animal (category, approximate)", AN, ["fg_red_meat", "fg_processed_meat", "fg_poultry", "fg_fish_seafood", "fg_eggs", "fg_dairy", "fg_butter_animal_fat"]),
    ("Refined or processed (category, approximate)", RF, ["fg_refined_grains", "fg_potatoes", "fg_sweets_desserts", "fg_sugary_drinks", "fg_fruit_juice", "fg_salty_snacks", "fg_pizza", "fg_fast_food"]),
]

rows = []
for label, g29, gfg in GROUP_MAP + CATEGORY_MAP:
    s_rule = unclassified_29 if g29 is None else shares_29[g29].sum(axis=1)
    s_dict = shares_dict[gfg].sum(axis=1)
    is_one_to_one = g29 is not None and len(g29) == 1 and len(gfg) == 1
    rows.append(dict(
        row=label,
        level="category" if "category" in label else "group",
        rule_groups="; ".join(g29) if g29 else "(unclassified energy)",
        dictionary_groups="; ".join(gfg),
        n=len(ids),
        mean_pctE_rules=s_rule.mean(),
        mean_pctE_dictionary=s_dict.mean(),
        median_pctE_rules=s_rule.median(),
        median_pctE_dictionary=s_dict.median(),
        spearman_rho=s_rule.corr(s_dict, method="spearman"),
        pearson_r=s_rule.corr(s_dict),
        mapping="one to one" if is_one_to_one else "combined or partial",
    ))

DA = pd.DataFrame(rows)
DA.round(4).to_csv("dictionary_agreement.csv", index=False)
