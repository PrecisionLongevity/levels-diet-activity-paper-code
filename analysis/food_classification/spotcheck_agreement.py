"""Agreement summary for the 300-item food classification audit (Supplementary Table S13).

Computes raw and energy-weighted percentage agreement, Cohen's kappa (with 2,000-resample bootstrap
95% CIs, seed = 7), one-vs-rest kappas, per-group positive agreement, and the 5x5 category confusion
matrix comparing the 38 regex rules against independent item-name coding.

Note:
  Because `classification_check_300_items_agent_coded.csv` contains free-text item strings, it is
  excluded from git. If absent in a fresh checkout, this script logs a clean skip notice.

Output:
  classification_check_agreement_summary.csv (aggregates only; zero item names or user IDs)
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

from paths import input_path

sheet_path = globals().get("SHEET") or input_path("classification_check_300_items_agent_coded.csv", required=False)
if sheet_path is None or not os.path.exists(sheet_path):
    print(
        "[a11_classification_agreement] SKIPPED: optional restricted item sheet "
        "(classification_check_300_items_agent_coded.csv) not present in data/inputs/. "
        "Locked aggregate output is available in results/locked/classification_check_agreement_summary.csv."
    )
    sys.exit(0)

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

items_s = it[it.USER_ID.isin(set(S.USER_ID))]
item_kcal_map = items_s.groupby("nm").kcal.sum()

sheet = pd.read_csv(sheet_path, dtype={"item_name": str}, keep_default_na=False, na_values={"item_id": [""]})
samp = sheet[["item_id", "item_name", "agent_group", "rule_group"]].copy().sort_values("item_id").reset_index(drop=True)
assert len(samp) == 300 and samp.item_id.tolist() == list(range(1, 301))
assert (samp.item_name.map(un.set_index("nm").grp) == samp.rule_group).all()

samp["item_kcal"] = samp.item_name.map(item_kcal_map)
CAT_EXT = {**CAT, "other / unclassified": "Unclassified"}
samp["agent_category"] = samp.agent_group.map(CAT_EXT)
samp["rule_category"] = samp.rule_group.map(CAT_EXT)
assert samp.agent_category.notna().all() and samp.rule_category.notna().all() and samp.item_kcal.notna().all()


def cohen_kappa(a, b) -> float:
    arr_a, arr_b = np.asarray(a), np.asarray(b)
    labels = np.union1d(arr_a, arr_b)
    po = (arr_a == arr_b).mean()
    pe_chance = sum((arr_a == lv).mean() * (arr_b == lv).mean() for lv in labels)
    return (po - pe_chance) / (1.0 - pe_chance) if pe_chance < 1.0 else np.nan


def bootstrap_ci(stat_fn, n_boot: int = 2000, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_obs = len(samp)
    draws = [stat_fn(samp.iloc[rng.integers(0, n_obs, n_obs)]) for _ in range(n_boot)]
    return np.nanpercentile(draws, [2.5, 97.5])


overall_rows = []


def add_agreement_row(level: str, label: str, agree_fn, kappa_fn, n_items: int) -> None:
    lo, hi = bootstrap_ci(kappa_fn)
    overall_rows.append(dict(
        level=level,
        label=label,
        n_items=n_items,
        pct_agreement=100.0 * agree_fn(samp),
        kappa=kappa_fn(samp),
        kappa_lo=lo,
        kappa_hi=hi,
    ))


add_agreement_row(
    "29 groups (+ unclassified)",
    "all items",
    lambda d: (d.agent_group == d.rule_group).mean(),
    lambda d: cohen_kappa(d.agent_group, d.rule_group),
    300,
)
add_agreement_row(
    "Category (whole plant, animal, refined or processed, other, unclassified)",
    "all items",
    lambda d: (d.agent_category == d.rule_category).mean(),
    lambda d: cohen_kappa(d.agent_category, d.rule_category),
    300,
)
for cat_name in ["Whole plant", "Animal", "Refined or processed", "Other", "Unclassified"]:
    add_agreement_row(
        "Category, one vs rest",
        cat_name,
        lambda d, c=cat_name: ((d.agent_category == c) == (d.rule_category == c)).mean(),
        lambda d, c=cat_name: cohen_kappa(d.agent_category == c, d.rule_category == c),
        300,
    )

ew_grp = (samp.item_kcal * (samp.agent_group == samp.rule_group)).sum() / samp.item_kcal.sum()
ew_cat = (samp.item_kcal * (samp.agent_category == samp.rule_category)).sum() / samp.item_kcal.sum()

group_rows = []
for grp in sorted(set(samp.agent_group) | set(samp.rule_group)):
    n_ag = (samp.agent_group == grp).sum()
    n_ru = (samp.rule_group == grp).sum()
    n_both = ((samp.agent_group == grp) & (samp.rule_group == grp)).sum()
    group_rows.append(dict(
        group=grp,
        category=CAT_EXT[grp],
        n_agent=n_ag,
        n_rule=n_ru,
        n_both=n_both,
        positive_agreement_pct=100.0 * 2.0 * n_both / (n_ag + n_ru) if (n_ag + n_ru) else np.nan,
        kappa_one_vs_rest=cohen_kappa(samp.agent_group == grp, samp.rule_group == grp),
    ))

conf_mat = pd.crosstab(samp.agent_category, samp.rule_category).stack().reset_index()
conf_mat.columns = ["agent_category", "rule_category", "n_items"]

summ = pd.concat(
    [
        pd.DataFrame(overall_rows).assign(table="overall"),
        pd.DataFrame([
            dict(table="overall", level="29 groups (+ unclassified), weighted by item energy", label="all items", n_items=300, pct_agreement=100.0 * ew_grp),
            dict(table="overall", level="Category, weighted by item energy", label="all items", n_items=300, pct_agreement=100.0 * ew_cat),
        ]),
        pd.DataFrame(group_rows).rename(columns={"group": "label"}).assign(table="by group", level="group, one vs rest"),
        conf_mat.assign(table="category confusion (rows agent, columns rule)"),
    ],
    ignore_index=True,
)
summ.insert(0, "status", "Coded by a large language model (consistency check; not human dietitian validation)")
summ.round(4).to_csv("classification_check_agreement_summary.csv", index=False)
