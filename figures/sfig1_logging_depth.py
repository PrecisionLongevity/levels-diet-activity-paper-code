"""Supplementary Figure S1: Full logging-depth attenuation curves across dietary categories and markers.

Draws all three panels directly from `source_data/sfig1_logging_depth.csv` with zero participant data.

Usage:
    python figures/sfig1_logging_depth.py [--out-dir outputs/figures]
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
from dietpaper.style import COL, DOUBLE_COL_W, MM, apply_figure_style, panel_letter, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    D = pd.read_csv(source_data_path("sfig1_logging_depth.csv"))
    xall = np.log(56.0)
    xpos = lambda k: xall if str(k) == "all" else np.log(float(k))
    ticks = [1, 2, 3, 7, 14, 28]

    def xaxis(ax, label: bool = True) -> None:
        ax.set_xticks([np.log(t) for t in ticks] + [xall])
        ax.set_xticklabels([str(t) for t in ticks] + ["All"])
        ax.set_xlim(np.log(0.85), np.log(68.0))
        for xx in (np.log(36.0), np.log(39.0)):
            ax.plot([xx - 0.03, xx + 0.03], [-0.025, 0.025],
                    transform=mpl.transforms.blended_transform_factory(ax.transData, ax.transAxes),
                    color="black", lw=0.6, clip_on=False)
        if label:
            ax.set_xlabel("Logged days used per participant")

    apply_figure_style(sizes=(8, 7, 7))
    fig = plt.figure(figsize=(DOUBLE_COL_W, 125 * MM))
    ax_a = fig.add_axes([0.105, 0.60, 0.51, 0.30])
    ax_c = fig.add_axes([0.76, 0.60, 0.20, 0.27])
    ax_b1 = fig.add_axes([0.105, 0.10, 0.265, 0.34])
    ax_b2 = fig.add_axes([0.385, 0.10, 0.265, 0.34], sharey=ax_b1)

    # Panel A
    ob = D[(D.panel == "a") & (D.series == "observed")].copy()
    ob["x"] = ob.days.map(xpos)
    fin = ob[ob.days != "all"]
    al = ob[ob.days == "all"].iloc[0]
    pc = D[(D.series == "predicted_curve") & (D.marker == "ApoB") & (D.contrast == "Animal in place of whole plant")].copy()
    pc["x"] = np.log(pc.days.astype(float))
    hb = D[D.series == "habitual_model_based"].iloc[0]
    nh = D[D.series == "NHANES_2day"].iloc[0]

    ax_a.fill_between(fin.x, fin.pct_p5, fin.pct_p95, color=COL["an"], alpha=0.22, lw=0)
    ax_a.plot(fin.x, fin.pct_mean, "-o", color=COL["an"], ms=3.2, lw=1.1, label="Cohort, k random days (mean of 10 draws)")
    ax_a.plot(pc.x, pc.pct_pred, "--", color=COL["an"], lw=0.9, label="Predicted from day-to-day variation")
    ax_a.plot(al.x, al.pct_mean, "s", color=COL["an"], ms=4.2, label="Cohort, all logged days")
    ax_a.axhline(hb.pct_mean, color="#4D4D4D", ls=":", lw=0.8)
    ax_a.text(np.log(1.0), hb.pct_mean + 0.06, f"Habitual, model-based ({hb.pct_mean:.2f}%)", fontsize=7, color="#4D4D4D", va="bottom")
    ax_a.errorbar(np.log(2.0), nh.pct_mean, yerr=[[nh.pct_mean - nh.pct_p5], [nh.pct_p95 - nh.pct_mean]],
                  fmt="D", ms=4, mfc="white", mec="black", ecolor="black", elinewidth=0.8, capsize=0,
                  label=f"NHANES, 2 recall days (95% CI; n = {int(nh.n):,})")
    ax_a.set_ylim(0, 3.7)
    xaxis(ax_a)
    ax_a.set_ylabel("ApoB, % per 5% of energy\n(animal in place of whole plant)")
    ax_a.legend(loc="lower right", bbox_to_anchor=(1.0, 0.05), frameon=False, fontsize=7, handlelength=1.6, borderaxespad=0.1)
    ax_a.set_title(f"The ApoB estimate for animal foods nears its habitual value\nas more logged days are used (n = {int(al.n):,})", loc="left", fontsize=8)
    panel_letter(ax_a, "A", dx=-0.17, dy=1.14, case="upper", fontsize=10)

    # Panel B
    ob = D[(D.panel.isin(["a", "b"])) & (D.series == "observed")].copy()
    ob["x"] = ob.days.map(xpos)
    add_map = {"Animal in place of whole plant": "an", "Animal in place of refined or processed": "an", "Refined or processed in place of whole plant": "rf"}
    mkr_map = {"ApoB": "o", "LDL-C": "s", "CGM mean glucose": "v", "Fasting insulin": "^", "Triglycerides": "D"}
    for ax, grp, ttl in [(ax_b1, "an", "Animal-food substitutions"), (ax_b2, "rf", "Refined-food substitutions")]:
        ax.axhline(100, color="#BBBBBB", lw=0.5, zorder=0)
        ax.axhline(80, color="#999999", lw=0.5, ls=":", zorder=0)
        sub = ob[ob.contrast.map(add_map) == grp]
        for (mk, ct), d_sub in sub.groupby(["marker", "contrast"]):
            d_sub = d_sub.sort_values("x")
            hollow = ct == "Animal in place of refined or processed"
            short_mk = mk.replace("CGM mean glucose", "24-h CGM glucose")
            lbl = f"{short_mk} ({'animal for whole plant' if ct == 'Animal in place of whole plant' else 'animal for refined*' if hollow else 'refined for whole plant'})"
            ax.plot(d_sub.x, 100.0 * d_sub.ratio_obs, "-" if not hollow else ":", marker=mkr_map[mk], ms=3.2, lw=0.95,
                    color=COL[grp], mfc="white" if hollow else COL[grp], mew=0.85, label=lbl)
        cat = "Animal" if grp == "an" else "Refined or processed"
        pcs_df = D[(D.series == "predicted_curve") & (D.r_category == cat)].copy()
        pcs_df["x"] = np.log(pcs_df.days.astype(float))
        pcs_df = pcs_df[(pcs_df.marker == pcs_df.marker.iloc[0]) & (pcs_df.contrast == pcs_df.contrast.iloc[0])]
        ax.plot(pcs_df.x, 100.0 * pcs_df.ratio_pred, "--", color="#333333" if grp == "an" else "#555555", lw=0.9, alpha=0.85,
                label=f"Predicted ({cat.lower()} variance ratio)")
        ax.set_ylim(0, 112)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        xaxis(ax, label=False)
        ax.set_title(ttl, loc="center", fontsize=7.5, color=COL[grp], fontweight="bold", pad=3)
    ax_b1.text(np.log(0.92), 81.5, "80%", fontsize=6.8, color="#666666", va="bottom")
    plt.setp(ax_b2.get_yticklabels(), visible=False)
    h_b, l_b = [], []
    for ax in (ax_b1, ax_b2):
        h_, l_ = ax.get_legend_handles_labels()
        h_b += h_
        l_b += l_
    fig.legend(h_b, l_b, loc="lower left", bbox_to_anchor=(0.660, 0.11), frameon=False, fontsize=6.9, handlelength=1.8, labelspacing=0.42, borderaxespad=0)
    fig.text(0.660, 0.055, "*Two-share contrast (animal vs refined)", fontsize=6.6, color="#666666")
    ax_b1.set_ylabel("Full-window estimate recovered (%)")
    fig.text(0.378, 0.025, "Logged days used per participant", ha="center", fontsize=8)
    fig.text(0.105, 0.485, f"Individual biomarkers recover at similar rates within each food category (n = {int(ob.n.min()):,} to {int(ob.n.max()):,})", ha="left", va="bottom", fontsize=8)
    panel_letter(ax_b1, "B", dx=-0.21, dy=1.16, case="upper", fontsize=10)

    # Panel C
    kc = D[D.panel == "c"]
    cats_c = ["Whole plant", "Animal", "Refined or processed"]
    cc = {"Whole plant": COL["wp"], "Animal": COL["an"], "Refined or processed": COL["rf"]}
    for i, ct in enumerate(cats_c):
        r8 = kc[(kc.series == "k80") & (kc.r_category == ct)].iloc[0]
        r9 = kc[(kc.series == "k90") & (kc.r_category == ct)].iloc[0]
        ax_c.plot([r8.k_value, r9.k_value], [i, i], color=cc[ct], lw=0.9)
        for r, fc in [(r8, "white"), (r9, cc[ct])]:
            ax_c.plot([r.k_lo, r.k_hi], [i, i], color=cc[ct], lw=2.2, alpha=0.35, solid_capstyle="butt")
            ax_c.plot(r.k_value, i, "o", ms=4, mfc=fc, mec=cc[ct], mew=1)
        ax_c.text(r9.k_hi + 1.0, i, f"{r8.k_value:.1f} / {r9.k_value:.1f} d", va="center", fontsize=7, color=cc[ct])
    ax_c.set_yticks(range(3))
    ax_c.set_yticklabels(["Whole\nplant", "Animal", "Refined or\nprocessed"])
    ax_c.set_ylim(2.5, -1.3)
    for tl, ct in zip(ax_c.get_yticklabels(), cats_c):
        tl.set_color(cc[ct])
    ax_c.set_xlim(0, 44)
    ax_c.set_xticks([0, 7, 14, 21, 28])
    ax_c.set_xlabel("Logged days needed")
    ax_c.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec="#4D4D4D", ms=4, label="80% of habitual"),
                         Line2D([], [], marker="o", ls="", color="#4D4D4D", ms=4, label="90% of habitual")],
                loc="upper right", frameon=False, fontsize=7, handletextpad=0.2, borderaxespad=0.0)
    ax_c.set_title(f"Refined or processed shares\nneed the most days\n(n = {int(kc.n.iloc[0]):,})", loc="left", fontsize=8)
    panel_letter(ax_c, "C", dx=-0.46, dy=1.33, case="upper", fontsize=10)

    written = save_figure(fig, out, "sfig1_logging_depth")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S1 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
