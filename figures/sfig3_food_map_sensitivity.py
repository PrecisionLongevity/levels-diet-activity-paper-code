"""Supplementary Figure S3: Food-map sensitivity to simultaneous 29-group adjustment and highest logging tier.

Draws all six scatter panels directly from `source_data/fig2_food_group_map.csv`,
`source_data/sfig3_food_map_sensitivity.csv`, and `source_data/sfig3_food_map_agreement.csv`
with zero participant-level data.

Usage:
    python figures/sfig3_food_map_sensitivity.py [--out-dir outputs/figures]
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
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import CAT_COL, COL, MM, apply_figure_style, save_figure
from figures.fig2_food_group_map import msize, scatter_groups, zero_lines


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    r_main = pd.read_csv(source_data_path("fig2_food_group_map.csv"))
    sens = pd.read_csv(source_data_path("sfig3_food_map_sensitivity.csv"))
    agr = pd.read_csv(source_data_path("sfig3_food_map_agreement.csv"))

    meta = r_main.drop_duplicates("group").set_index("group")
    share = meta["share_S_mean_pct"]
    cats = meta["category"]

    apply_figure_style(sizes=(8, 7, 7))
    fig, axs = plt.subplots(2, 3, figsize=(174 * MM, 118 * MM))
    fig.subplots_adjust(left=0.125, right=0.985, bottom=0.11, top=0.83, wspace=0.34, hspace=0.56)

    cols_ = [
        ("Lipoprotein axis", "Lipoprotein axis (SD)", COL["LIPO"]),
        ("Insulin-TG axis", "Insulin-triglyceride axis (SD)", COL["IR"]),
        ("Fasting insulin", "Fasting insulin (%)", COL["IR"]),
    ]
    rows_ = [
        ("All 29 groups in one model (each vs cohort-average food mix)",
         "Simultaneous 29-group\nestimate (per 5% kcal)",
         "All 29 food groups adjusted simultaneously in one model (n = 2,641) vs one-at-a-time model"),
        ("Highest logging tier only (one group at a time)",
         "High-tier estimate\n(per 5% kcal; n = 632)",
         "Highest logging-plausibility tier only (n = 632) vs full analytic sample (n = 2,641)"),
    ]

    for i, (an_, rlab, row_banner) in enumerate(rows_):
        for j, (o, col_hdr, oc) in enumerate(cols_):
            ax = axs[i, j]
            sub = sens[(sens.analysis == an_) & (sens.outcome == o)].set_index("group")
            lim = [min(sub.main_est.min(), sub.est.min()), max(sub.main_est.max(), sub.est.max())]
            pad = 0.08 * (lim[1] - lim[0])
            lim = [lim[0] - pad, lim[1] + pad]
            ax.plot(lim, lim, color="#BDBDBD", lw=0.7, ls="--", zorder=0)
            zero_lines(ax)
            scatter_groups(ax, sub.main_est, sub.est, None, None, sub.lo, sub.hi, share, cats, ci_alpha=0.45, ci_lw=0.5)
            ax.set_xlim(lim)
            ax.set_ylim(min(lim[0], sub.lo.min()) - pad * 0.3, max(lim[1], sub.hi.max()) + pad * 0.3)
            a_ = agr[(agr.analysis == an_) & (agr.outcome == o)].iloc[0]
            ax.text(0.03, 0.97, f"\u03c1 = {a_.spearman_rho:.2f}\nsame sign {int(a_.same_sign_groups)}/29",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7, color=COL["neutral"])
            if i == 0 and j == 0:
                ax.text(0.96, 0.84, "1:1", transform=ax.transAxes, ha="right", va="top", fontsize=6.8, color="#888888")
            if i == 1:
                ax.set_xlabel("Primary estimate (Figure 2, n = 2,641)", color="#333333", fontsize=7)
            if j == 0:
                ax.set_ylabel(rlab, fontsize=7)
            if i == 0:
                ax.set_title(col_hdr, loc="center", color=oc, fontweight="bold", fontsize=7.3, pad=4)
        y_ban = axs[i, 0].get_position().y1 + (0.068 if i == 0 else 0.025)
        fig.text(0.015, y_ban, "AB"[i], fontsize=10, fontweight="bold", ha="left", va="bottom")
        fig.text(0.052, y_ban, row_banner, fontsize=8, ha="left", va="bottom")

    hc = [Line2D([], [], marker="o", ls="", ms=4.5, mfc=CAT_COL[c], mec=CAT_COL[c], label=c)
          for c in ("Whole plant", "Animal", "Refined or processed", "Other")]
    hollow_key = axs[0, 0].scatter([], [], s=msize(1), facecolor="white", edgecolor=COL["neutral"], linewidth=0.9, label="<2% (hollow)")
    fig.legend(handles=hc + [hollow_key], loc="upper center", ncol=5, fontsize=7, frameon=False,
               bbox_to_anchor=(0.54, 0.995), handletextpad=0.2, columnspacing=1.0)

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "sfig3_food_map_sensitivity")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S3 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
