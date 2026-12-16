"""Dual-LLM relabeling audit of logged food items (Supplementary Methods 15, Table S23).

Reads the saved two-stage language-model relabeling outputs (`llm_labels_top90.parquet`,
`disagreements_adjudicated.parquet`, `consensus_labels_top90.parquet` covering 30,413 item names
and 90% of logged energy), recomputes rule-vs-LLM agreement and Cohen's kappa, and refits the
primary food-exchange models under rule-based, consensus, and mixed-dish-split labelings.

Note:
  Because those three parquet files contain free-text item strings, they are excluded from git.
  If absent in a fresh checkout, this script logs a clean skip notice and the full comparison reports incomplete coverage.

Outputs:
  exchange_estimates_by_labeling.csv
  relabel_agreement_summary.csv
"""
from __future__ import annotations

import os
import sys
import numpy as np
import pandas as pd

from paths import input_path

cl_path = input_path("consensus_labels_top90.parquet", required=False)
adj_path = input_path("disagreements_adjudicated.parquet", required=False)
if cl_path is None or adj_path is None:
    print(
        "[a09_relabel_audit] SKIPPED: optional restricted LLM relabeling files "
        "(consensus_labels_top90.parquet, disagreements_adjudicated.parquet) not present in data/inputs/. "
        "Locked aggregate output is available in results/locked/exchange_estimates_by_labeling.csv."
    )
    sys.exit(0)

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

cl = pd.read_parquet(cl_path)
adj = pd.read_parquet(adj_path)
its = load_items()
Sx = S.set_index("USER_ID", drop=False)
tot_kcal = its.kcal.sum()

broad_category = lambda grp: (
    "whole plant" if grp in WP
    else "animal" if grp in AN
    else "refined or processed" if grp in RF
    else "unclassified" if grp.startswith("other /")
    else "other"
)


def weighted_kappa(a, b, weights=None) -> float:
    w = np.ones(len(a)) / len(a) if weights is None else np.asarray(weights) / np.sum(weights)
    po = float(np.sum(w * (np.asarray(a) == np.asarray(b))))
    pa = pd.Series(w).groupby(np.asarray(a)).sum()
    pb = pd.Series(w).groupby(np.asarray(b)).sum()
    pe_chance = float((pa * pb.reindex(pa.index).fillna(0)).sum())
    return (po - pe_chance) / (1.0 - pe_chance)


w_item = cl.kcal / cl.kcal.sum()
agree_mask = cl.grp == cl.llm_grp
changed_mask = cl.final_grp != cl.grp
adj_valid = adj[adj.adj_grp.notna()]
w_adj = adj_valid.kcal / adj_valid.kcal.sum()
verdict = np.where(
    adj_valid.adj_grp == adj_valid.grp,
    "rules",
    np.where(adj_valid.adj_grp == adj_valid.llm_grp, "first model", "neither"),
)

summ = {
    "names relabeled": len(cl),
    "energy covered, % of all": cl.kcal.sum() / tot_kcal * 100.0,
    "rules vs first model: agreement, % of names": agree_mask.mean() * 100.0,
    "rules vs first model: agreement, % of energy": float((agree_mask * w_item).sum() * 100.0),
    "rules vs first model: kappa (names)": weighted_kappa(cl.grp, cl.llm_grp),
    "rules vs first model: kappa (energy-weighted)": weighted_kappa(cl.grp, cl.llm_grp, w_item),
    "names adjudicated by second model": len(adj_valid),
    "adjudicated energy, % of all": adj_valid.kcal.sum() / tot_kcal * 100.0,
}
for side in ["first model", "rules", "neither"]:
    summ[f"second model sided with {side}, % of adjudicated energy"] = float(w_adj[verdict == side].sum() * 100.0)

summ["group changed by consensus labels, % of all energy"] = cl[changed_mask].kcal.sum() / tot_kcal * 100.0
summ["category changed by consensus labels, % of all energy"] = (
    cl[cl.final_grp.map(broad_category) != cl.grp.map(broad_category)].kcal.sum() / tot_kcal * 100.0
)

its["g_new"] = its.txt.map(dict(zip(cl.txt, cl.final_grp))).fillna(its.grp)
its["cat_rule"] = its.grp.map(broad_category)
its["cat_new"] = its.g_new.map(broad_category)

LETTER_MAP = {"W": "whole plant", "A": "animal", "R": "refined or processed"}
its["cat_smart"] = np.where(
    its.g_new == "mixed dishes",
    its.txt.map(dict(zip(cl.txt, cl.final_letter))).map(LETTER_MAP).fillna("refined or processed"),
    its.cat_new,
)


def category_shares(col: str) -> pd.DataFrame:
    mat = its.groupby(["USER_ID", col]).kcal.sum().unstack(fill_value=0)
    return (mat.div(mat.sum(axis=1), axis=0) * 100.0).reindex(Sx.index)


sh = {
    "rules": category_shares("cat_rule"),
    "consensus": category_shares("cat_new"),
    "smart": category_shares("cat_smart"),
}
assert float(np.abs(sh["rules"]["refined or processed"] / 5.0 - Sx.rf5).max()) < 1e-9

for scheme in ["consensus", "smart"]:
    for cat_name in ["whole plant", "animal", "refined or processed"]:
        summ[f"person-level Spearman vs rules, {scheme}, {cat_name}"] = sh["rules"][cat_name].corr(
            sh[scheme][cat_name], method="spearman"
        )
for scheme, mat in sh.items():
    for cat_name in ["whole plant", "animal", "refined or processed", "other", "unclassified"]:
        summ[f"mean share of energy, {scheme}, {cat_name}, %"] = mat[cat_name].mean() if cat_name in mat else 0.0

pd.Series(summ, name="value").rename_axis("statistic").reset_index().to_csv("relabel_agreement_summary.csv", index=False)

build_labeled_frame = lambda mat: Sx.assign(
    rf5=mat["refined or processed"] / 5.0,
    an5=mat["animal"] / 5.0,
    ot5=mat["other"] / 5.0,
    un5=mat.get("unclassified", 0.0) / 5.0,
)


def fit_exchanges(df_labeled: pd.DataFrame) -> pd.Series:
    out = {}
    for y_col in ["LIPO", "IR", "GLY", "INFL", "ln_apob", "ln_ins", "ln_cgm"]:
        res = hc3(f"{y_col} ~ {MAINF}", df_labeled.dropna(subset=[y_col]))
        for ex_key, hyp in [("wp_rf", "-rf5 = 0"), ("an_rf", "an5 - rf5 = 0"), ("an_wp", "an5 = 0")]:
            est, lo, hi, _ = contrast(res, hyp, y_col.startswith("ln_"))
            out[(ex_key, y_col)] = f"{est:+.3f} ({lo:+.3f}, {hi:+.3f})"
    return pd.Series(out)


pd.DataFrame({scheme: fit_exchanges(build_labeled_frame(mat)) for scheme, mat in sh.items()}).to_csv(
    "exchange_estimates_by_labeling.csv"
)
