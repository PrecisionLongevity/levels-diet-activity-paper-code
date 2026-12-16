"""Potatoes and starchy vegetables: preparation split and category reclassification sensitivity (Table S22).

Splits `potatoes` into fried vs non-fried forms and `starchy vegetables` into sweet potato/yam, corn, and other
subgroups, estimates each subgroup against the rest of the diet, and refits the primary food-exchange model
moving non-fried potatoes, all potatoes, or starchy vegetables across broad categories.

Outputs:
  potato_starchy_split.csv
  potato_reclassification_sensitivity.csv
"""
from __future__ import annotations

import os
import re
import numpy as np
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

items = load_items()
Sx = S.set_index("USER_ID", drop=False)
pe_s = pe.loc[Sx.index]
total_kcal = items.groupby("USER_ID").kcal.sum()


def subgroup_shares(df_sub: pd.DataFrame, col: str) -> pd.DataFrame:
    kcal_mat = df_sub.groupby(["USER_ID", col]).kcal.sum().unstack(fill_value=0).reindex(Sx.index, fill_value=0)
    return kcal_mat.div(total_kcal.reindex(Sx.index), axis=0) * 100.0


pot = items[items.grp == "potatoes"].copy()
is_fried = pot.txt.str.contains(
    r"fries|french fry|hash ?brown|tater tot|home fries|wedges|fried|chips?\b|crisp|latke|rosti|croquette",
    regex=True,
)
is_mashed = pot.txt.str.contains(r"mash|gratin|scallop|loaded|skins?\b|casserole|gnocchi", regex=True) & ~is_fried
pot["sub"] = np.where(is_fried, "fried", np.where(is_mashed, "mashed/gratin/loaded", "baked/boiled/roasted/unspecified"))

sv = items[items.grp == "starchy vegetables"].copy()


def classify_starchy_veg(text: str) -> str:
    patterns = [
        ("sweet potato/yam", r"sweet potato|yam"),
        ("corn", r"\bcorn\b"),
        ("winter squash/pumpkin", r"butternut|acorn|kabocha|delicata|pumpkin"),
        ("peas", r"\bpeas\b"),
        ("other", r"."),
    ]
    for name, pat in patterns:
        if re.search(pat, text):
            return name
    return "other"


sv["sub"] = sv.txt.map(classify_starchy_veg)

pot_sh = subgroup_shares(pot, "sub")
sv_sh = subgroup_shares(sv, "sub")
assert np.allclose(pot_sh.sum(axis=1), pe_s["potatoes"])
assert np.allclose(sv_sh.sum(axis=1), pe_s["starchy vegetables"])
pot_sh["not fried"] = pot_sh["baked/boiled/roasted/unspecified"] + pot_sh["mashed/gratin/loaded"]

split_rows = []


def add_subgroup_models(label: str, series_pct: pd.Series, outcomes=("IR", "LIPO", "GLY", "ln_ins", "ln_tg", "ln_cgm", "ln_apob")) -> None:
    sd_val = series_pct.std()
    for y_col in outcomes:
        sub = Sx.assign(g5=series_pct / 5.0).dropna(subset=[y_col])
        res = hc3(f"{y_col} ~ g5+steps2k+exd+{ga.BASE}", sub)
        beta = res.params.g5
        lo, hi = res.conf_int().loc["g5"]
        sd_mult = sd_val / 5.0
        tr = pct if y_col.startswith("ln_") else (lambda v: v)
        split_rows.append(dict(
            exposure=label,
            mean_pctE=round(series_pct.mean(), 2),
            sd_pctE=round(sd_val, 2),
            outcome=y_col,
            unit="%" if y_col.startswith("ln_") else "SD",
            per5=round(tr(beta), 3),
            per5_lo=round(tr(lo), 3),
            per5_hi=round(tr(hi), 3),
            perSD=round(tr(beta * sd_mult), 3),
            perSD_lo=round(tr(lo * sd_mult), 3),
            perSD_hi=round(tr(hi * sd_mult), 3),
            p=res.pvalues.g5,
            n=len(sub),
        ))


add_subgroup_models("potatoes (all)", pe_s["potatoes"])
add_subgroup_models("potatoes: fried", pot_sh["fried"])
add_subgroup_models("potatoes: not fried", pot_sh["not fried"])
add_subgroup_models("starchy vegetables (all)", pe_s["starchy vegetables"])
add_subgroup_models("starchy: sweet potato/yam", sv_sh["sweet potato/yam"])
add_subgroup_models("starchy: corn", sv_sh["corn"])
add_subgroup_models("starchy: other", sv_sh[["peas", "winter squash/pumpkin", "other"]].sum(axis=1))
add_subgroup_models("refined grains", pe_s["refined grains"])
add_subgroup_models("vegetables", pe_s["vegetables"])
pd.DataFrame(split_rows).to_csv("potato_starchy_split.csv", index=False)


def exchange_summary(df_mod: pd.DataFrame, axes=("LIPO", "IR", "GLY", "INFL")) -> pd.Series:
    out = {}
    for y_col in axes:
        res = hc3(f"{y_col} ~ {MAINF}", df_mod.dropna(subset=[y_col]))
        for ex_key, hyp in [("wp_rf", "-rf5 = 0"), ("an_rf", "an5 - rf5 = 0"), ("an_wp", "an5 = 0")]:
            est, lo, hi, _ = contrast(res, hyp, False)
            out[(ex_key, y_col)] = f"{est:+.3f} ({lo:+.3f}, {hi:+.3f})"
    return pd.Series(out)


pd.DataFrame({
    "main": exchange_summary(Sx),
    "non-fried potatoes -> whole plant": exchange_summary(Sx.assign(rf5=Sx.rf5 - pot_sh["not fried"] / 5.0)),
    "all potatoes -> whole plant": exchange_summary(Sx.assign(rf5=Sx.rf5 - pe_s["potatoes"] / 5.0)),
    "starchy veg -> refined/processed": exchange_summary(Sx.assign(rf5=Sx.rf5 + pe_s["starchy vegetables"] / 5.0)),
}).to_csv("potato_reclassification_sensitivity.csv")
