"""Supplementary Figure S7: Rank-order stability of all 17 diet scores across specifications.

Draws the Spearman rank-correlation heatmap directly from `source_data/diet_score_ranking_rho.csv`
and `source_data/diet_score_sensitivity.csv` with zero participant data.

Usage:
    python figures/sfig7_ranking_robustness.py [--out-dir outputs/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import AX_COL, apply_figure_style, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    rg = pd.read_csv(source_data_path("diet_score_ranking_rho.csv"))

    d_mark = ["ApoB", "LDL-C", "Triglycerides", "Fasting insulin", "CGM mean glucose", "hsCRP"]
    d_var = [
        ("no energy residualisation", "No energy residualization"),
        ("servings <-> energy share", "Servings \u2194 energy share (5 scores)"),
        (">=28 logged days", "\u226528 logged days"),
        ("high logging tier", "High logging tier"),
        ("low logging tier", "Low logging tier"),
    ]
    rg = rg.assign(variant=rg.variant.map(dict(d_var)))
    rho = rg.pivot(index="variant", columns="marker", values="rho").loc[[x[1] for x in d_var], d_mark]
    nn = rg.pivot(index="variant", columns="marker", values="n").loc[[x[1] for x in d_var], d_mark]

    apply_figure_style(sizes=(8, 7, 7))
    base, tick = 8, 7
    w_in, h_in = 6.85, 2.45
    fig = plt.figure(figsize=(w_in, h_in))
    add = lambda x0, y0, w, h: fig.add_axes([x0 / w_in, y0 / h_in, w / w_in, h / h_in])

    fig.text(
        0.05 / w_in, (h_in - 0.05) / h_in,
        "Score ranking agrees with the primary analysis (Spearman \u03c1 0.87 to 1.00) except LDL-C\nin the low logging tier (\u03c1 = 0.38)",
        fontsize=base, ha="left", va="top", linespacing=1.15,
    )
    tcol = lambda fc: "white" if np.dot(mpl.colors.to_rgb(fc), [0.299, 0.587, 0.114]) < 0.5 else "black"
    dcm = mpl.colors.LinearSegmentedColormap.from_list("rob", ["white", "#4D4D4D"])
    dnorm = mpl.colors.Normalize(0, 0.65)
    cwd, rd, xa = 0.70, 0.33, 2.35
    ax_d = add(xa, 0.08, len(d_mark) * cwd, len(d_var) * rd)
    ax_d.set_xlim(-0.5, len(d_mark) - 0.5)
    ax_d.set_ylim(len(d_var) - 0.5, -0.5)

    for i, v in enumerate(rho.index):
        for j, m_ in enumerate(d_mark):
            r_ = rho.loc[v, m_]
            fc = dcm(dnorm(1.0 - r_))
            ax_d.add_patch(Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, facecolor=fc, edgecolor="#BDBDBD", lw=0.3))
            ax_d.text(j, i - 0.17, f"{r_:.2f}", ha="center", va="center", fontsize=tick, color=tcol(fc))
            ax_d.text(j, i + 0.21, f"n = {int(nn.loc[v, m_]):,}", ha="center", va="center", fontsize=tick, color=tcol(fc))

    ax_d.set_yticks(range(len(d_var)))
    ax_d.set_yticklabels(rho.index, fontsize=tick)
    ax_d.set_xticks([])
    dax = {"ApoB": "Lipoprotein", "LDL-C": "Lipoprotein", "Triglycerides": "Insulin-triglyceride",
           "Fasting insulin": "Insulin-triglyceride", "CGM mean glucose": "Glycemic", "hsCRP": "Inflammatory"}
    dtick = {"ApoB": "ApoB", "LDL-C": "LDL-C", "Triglycerides": "Triglycerides",
             "Fasting insulin": "Fasting\ninsulin", "CGM mean glucose": "CGM mean\nglucose", "hsCRP": "hsCRP"}
    for j, m_ in enumerate(d_mark):
        ax_d.text(j, -0.6, dtick[m_], ha="center", va="bottom", fontsize=tick, color=AX_COL[dax[m_]], fontweight="bold", clip_on=False, linespacing=1.0)
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    ax_d.tick_params(axis="y", length=0, pad=3)
    fig.text(
        0.05 / w_in, 0.10 / h_in,
        "Cell: \u03c1 of the 17-score\nranking (% per SD) vs\nprimary; n of the variant.\nDarker = lower \u03c1.",
        fontsize=tick, ha="left", va="bottom", color="#4D4D4D", linespacing=1.15,
    )

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "sfig7_ranking_robustness")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S7 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
