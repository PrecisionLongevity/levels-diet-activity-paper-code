"""Supplementary Figure S6: Mutual adjustment of diet and physical activity terms.

Draws both panels directly from `source_data/mutual_adjustment.csv` with zero participant data.

Usage:
    python figures/sfig6_mutual_adjustment.py [--out-dir outputs/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import COL, apply_figure_style, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    mut = pd.read_csv(source_data_path("mutual_adjustment.csv"))

    markers = ["ApoB", "LDL-C", "HDL-C", "Triglycerides", "Fasting insulin", "CGM mean glucose", "HbA1c", "hsCRP"]
    term_map = {
        "rf5": ("Whole plant in place of refined or processed (per 5% of energy)", COL["wp"]),
        "an5": ("Animal in place of whole plant (per 5% of energy)", COL["an"]),
        "steps2k": ("Daily steps (per 2,000)", COL["steps"]),
        "exd": ("Exercise days (per 1/wk)", COL["exd"]),
    }

    mc = mut[mut.outcome.isin(markers) & (mut.p_alone < 0.05)].copy()
    sgn = np.where(mc.term == "rf5", -1.0, 1.0)
    mc["pct_alone"] = 100.0 * np.expm1(sgn * mc.b_alone)
    mc["pct_mutual"] = 100.0 * np.expm1(sgn * mc.b_mutual)
    mc["term"] = pd.Categorical(mc.term, list(term_map))
    mc["outcome"] = pd.Categorical(mc.outcome, markers)
    mc = mc.sort_values(["term", "outcome"]).reset_index(drop=True)

    apply_figure_style(sizes=(8, 7, 7))
    ft, fa = 8, 7
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(6.85, 3.9), gridspec_kw=dict(wspace=0.42, left=0.16, right=0.985, top=0.90, bottom=0.12))

    def draw_panel(ax, terms, xlim):
        y = 0.0
        yt, yl, hdr = [], [], {}
        for t in terms[::-1]:
            sub = mc[mc.term == t].iloc[::-1]
            for _, r in sub.iterrows():
                clr = term_map[t][1]
                ax.plot([r.pct_alone, r.pct_mutual], [y, y], color=clr, lw=1.2, alpha=0.7, zorder=1)
                ax.plot(r.pct_alone, y, "o", mfc="white", mec=clr, mew=1.0, ms=4.0, zorder=2)
                ax.plot(r.pct_mutual, y, "o", color=clr, ms=4.0, zorder=3)
                yt.append(y)
                yl.append(r.outcome)
                y += 1
            hdr[t] = y - 1
            y += 1.9
        ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        ax.set_yticks(yt)
        ax.set_yticklabels(yl)
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.7, y - 1.9 + 1.7)
        ax.set_xlabel("Difference in marker (%)")
        for t, top in hdr.items():
            lab = term_map[t][0].replace(" (per 5% of energy)", "\n(per 5% of energy)")
            ax.text(xlim[0] + 0.02 * (xlim[1] - xlim[0]), top + 0.75, lab, ha="left", va="bottom", fontsize=fa, color=term_map[t][1], fontweight="bold")

    draw_panel(ax_l, ["rf5", "an5"], (-16, 16))
    draw_panel(ax_r, ["steps2k", "exd"], (-11, 11))

    fig.legend(
        handles=[
            Line2D([], [], marker="o", ls="", mfc="white", mec=COL["neutral"], mew=1.0, ms=4.0, label="Alone (diet or activity only)"),
            Line2D([], [], marker="o", ls="", mfc=COL["neutral"], mec=COL["neutral"], ms=4.0, label="Mutually adjusted (primary model)"),
        ],
        loc="upper center", bbox_to_anchor=(0.55, 0.995), ncol=2, frameon=False, fontsize=fa, handletextpad=0.3, columnspacing=1.2,
    )
    fig.text(0.015, 0.935, "A", fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.text(0.045, 0.935, "Food exchanges", fontsize=ft, ha="left", va="bottom")
    fig.text(0.515, 0.935, "B", fontsize=10, fontweight="bold", ha="left", va="bottom")
    fig.text(0.545, 0.935, "Physical activity", fontsize=ft, ha="left", va="bottom")

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "sfig6_mutual_adjustment")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S6 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
