"""Supplementary Figure S2: NHANES 2005-2016 benchmark comparison and logging-window/quality robustness.

Draws all three panels directly from `source_data/sfig2_nhanes_and_timing.csv` with zero participant data.

Usage:
    python figures/sfig2_nhanes_and_timing.py [--out-dir outputs/figures]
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
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import COL, DOUBLE_COL_W, MM, apply_figure_style, panel_letter, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    df = pd.read_csv(source_data_path("sfig2_nhanes_and_timing.csv"))

    pa = df[df.panel == "A"].set_index("category")
    coh = pa["cohort_S_mean_pctE"].to_dict()
    nh = pa["nhanes_weighted_mean_pctE"].to_dict()
    pb = df[df.panel == "B"].copy()
    cb = df[df.panel == "C"].copy()

    cat_col = {
        "Whole plant": COL["wp"],
        "Refined or processed": COL["rf"],
        "Animal": COL["an"],
        "Other": COL["ot"],
        "Unclassified": "#DDDDDD",
    }
    exc = {
        "Refined or processed in place of whole plant": (COL["rf"], "o", COL["rf"]),
        "Animal in place of whole plant": (COL["an"], "o", COL["an"]),
        "Animal in place of refined or processed": (COL["an"], "s", "white"),
    }
    n_same = int(pb.same_direction_2day.astype(str).eq("True").sum())

    apply_figure_style(sizes=(8, 7, 7))
    fig = plt.figure(figsize=(DOUBLE_COL_W, 138 * MM))
    ax_a = fig.add_axes([0.17, 0.770, 0.335, 0.080])
    ax_b = fig.add_axes([0.10, 0.085, 0.40, 0.525])
    ax_c1 = fig.add_axes([0.735, 0.095, 0.115, 0.71])
    ax_c2 = fig.add_axes([0.87, 0.095, 0.115, 0.71], sharey=ax_c1)

    # Panel A
    cats_a = ["Whole plant", "Refined or processed", "Animal", "Other", "Unclassified"]
    for j, (_, src) in enumerate([("Cohort", coh), ("NHANES", nh)]):
        left = 0.0
        for c in cats_a:
            ax_a.barh(j, src[c], left=left, color=cat_col[c], edgecolor="white", lw=0.5, height=0.7)
            if src[c] >= 8:
                ax_a.text(left + src[c] / 2.0, j, f"{src[c]:.0f}", ha="center", va="center", fontsize=7, color="white" if c != "Other" else "#222222")
            left += src[c]
    ax_a.set_yticks([0, 1])
    ax_a.set_yticklabels(["Cohort (n = 2,641)", "NHANES 2005-2016\n(survey-weighted)"])
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 100)
    ax_a.set_xlabel("Mean share of energy (%)", labelpad=1)
    ax_a.tick_params(axis="y", length=0)
    ax_a.spines["left"].set_visible(False)
    ax_a.legend(handles=[Patch(color=cat_col[c], label=c) for c in cats_a], loc="lower left", bbox_to_anchor=(-0.02, 1.0),
                ncol=3, frameon=False, fontsize=7, handlelength=0.9, handletextpad=0.3, columnspacing=0.7, borderaxespad=0.1)
    ax_a.set_title("NHANES diets have more refined or\nprocessed and less whole plant\nenergy than the cohort", loc="left", fontsize=8, pad=27)
    panel_letter(ax_a, "A", dx=-0.40, dy=2.25, case="upper", fontsize=10)

    # Panel B
    ax_b.axhline(0, color="#CCCCCC", lw=0.5, zorder=0)
    ax_b.axvline(0, color="#CCCCCC", lw=0.5, zorder=0)
    lim = (-2.2, 9.2)
    ax_b.plot(lim, lim, ls="--", color="#999999", lw=0.6, zorder=0)
    for r in pb.itertuples():
        clr, mk, fc = exc[r.exposure]
        ax_b.plot([r.cohort_2day_p2_5, r.cohort_2day_p97_5], [r.nhanes_pct] * 2, color=clr, lw=0.7, alpha=0.7)
        ax_b.plot([r.cohort_2day_pct_mean] * 2, [r.nhanes_lo, r.nhanes_hi], color=clr, lw=0.7, alpha=0.7)
        ax_b.plot(r.cohort_2day_pct_mean, r.nhanes_pct, mk, ms=3.8, mfc=fc, mec=clr, mew=0.9, zorder=3)

    def annotate_b(mkr: str, exp: str, txt: str, dx: float, dy: float, ha: str = "left") -> None:
        r = pb[(pb.marker == mkr) & (pb.exposure == exp)].iloc[0]
        ax_b.annotate(txt, (r.cohort_2day_pct_mean, r.nhanes_pct), xytext=(r.cohort_2day_pct_mean + dx, r.nhanes_pct + dy),
                      fontsize=7, ha=ha, va="center", color="#4D4D4D", arrowprops=dict(arrowstyle="-", color="#999999", lw=0.4, shrinkA=0, shrinkB=2))

    annotate_b("hsCRP", "Refined or processed in place of whole plant", "hsCRP", 0.7, 2.0, "center")
    annotate_b("hsCRP", "Animal in place of whole plant", " ", 1.2, 0.9, "center")
    annotate_b("Fasting insulin", "Refined or processed in place of whole plant", "Fasting insulin", 1.0, 0.0)
    annotate_b("ApoB", "Animal in place of whole plant", "ApoB and LDL-C", 1.0, -1.2)
    annotate_b("HDL-C", "Refined or processed in place of whole plant", "HDL-C", 0.8, -0.6)
    ax_b.set_xlim(*lim)
    ax_b.set_ylim(lim[0], 12.5)
    ax_b.set_xlabel("Cohort, 2 random logged days (% per 5% of energy)")
    ax_b.set_ylabel("NHANES, 1-2 recall days (% per 5% of energy)")
    ax_b.text(0.02, 0.985, f"{n_same} of {len(pb)} same direction", fontsize=7, va="top", transform=ax_b.transAxes)
    hh = [
        Line2D([], [], marker="o", ls="", mfc=COL["rf"], mec=COL["rf"], ms=3.8, label="Refined or processed in place of whole plant"),
        Line2D([], [], marker="o", ls="", mfc=COL["an"], mec=COL["an"], ms=3.8, label="Animal in place of whole plant"),
        Line2D([], [], marker="s", ls="", mfc="white", mec=COL["an"], ms=3.8, mew=0.9, label="Animal in place of refined or processed"),
        Line2D([], [], ls="--", color="#999999", lw=0.6, label="Equal estimates"),
    ]
    ax_b.legend(handles=hh, loc="upper left", bbox_to_anchor=(0.0, 0.94), frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2)
    ax_b.set_title("NHANES estimates resemble cohort\nestimates from 2 logged days", loc="left", fontsize=8, pad=4)
    panel_letter(ax_b, "B", dx=-0.17, dy=1.06, case="upper", fontsize=10)

    # Panel C
    order = [
        ("Main model (\u00b190 d)", "Main model (\u00b190 d)"),
        (None, "Logging window"),
        ("Before the draw only", "Before the draw only"),
        ("After the draw only", "On or after draw"),
        (None, "Logging tier"),
        ("High", "High"),
        ("Medium", "Medium"),
        ("Low", "Low"),
        (None, "AI-assisted share"),
        ("Lowest third", "Lowest third"),
        ("Middle third", "Middle third"),
        ("Highest third", "Highest third"),
    ]
    for ax, mkr, clr, xl, xticks in [(ax_c1, "ApoB", COL["an"], (-0.9, 5.5), [0, 2, 4]), (ax_c2, "Fasting insulin", COL["rf"], (-1.8, 12.0), [0, 5, 10])]:
        main = cb[(cb.marker == mkr) & (cb.analysis == "Main model (\u00b190 d)")].iloc[0]
        ax.axvline(0, color="#333333", lw=0.85, zorder=1)
        ax.axvspan(main.lo, main.hi, color=clr, alpha=0.14, lw=0, zorder=0)
        for k, (an, _) in enumerate(order):
            if an is None:
                continue
            r = cb[(cb.marker == mkr) & (cb.analysis == an)].iloc[0]
            ax.plot([r.lo, r.hi], [k, k], color=clr, lw=0.9, zorder=2)
            ax.plot(r.estimate, k, "D" if k == 0 else "o", ms=3.6 if k == 0 else 3.2, color=clr, zorder=3)
        ax.set_xlim(*xl)
        ax.set_xticks(xticks)
        ax.set_ylim(len(order) - 0.35, -0.95)
        ttl = {"ApoB": "ApoB\nanimal in\nplace of\nwhole plant", "Fasting insulin": "Fasting insulin\nrefined or\nprocessed in place\nof whole plant"}[mkr]
        ax.set_title(loc="center", label=ttl, fontsize=7, color=clr, pad=3)
    ax_c1.spines["left"].set_visible(False)
    ax_c1.tick_params(axis="y", length=2)
    ax_c1.set_yticks([k for k, (an, _) in enumerate(order) if an is not None])
    nmap = cb[cb.marker == "ApoB"].set_index("analysis").n
    ax_c1.set_yticklabels([f"{lab}  ({int(nmap[an]):,})" for an, lab in order if an is not None])
    for k, (an, lab) in enumerate(order):
        if an is None:
            ax_c1.text(-1.75, k - (0.12 if lab == "AI-assisted share" else 0), lab,
                       transform=mpl.transforms.blended_transform_factory(ax_c1.transAxes, ax_c1.transData),
                       ha="left", va="center", fontsize=7, fontweight="bold")
    k_ai = [k for k, (_, lab) in enumerate(order) if lab == "AI-assisted share"][0]
    ax_c1.text(-1.75, k_ai + 0.42, "(thirds cut in analytic sample)",
               transform=mpl.transforms.blended_transform_factory(ax_c1.transAxes, ax_c1.transData),
               ha="left", va="center", fontsize=7)
    plt.setp(ax_c2.get_yticklabels(), visible=False)
    ax_c2.tick_params(axis="y", length=0)
    ax_c2.spines["left"].set_visible(False)
    fig.text(0.535, 0.955, "All estimates remain positive across logging windows,\nplausibility tiers and AI-logging shares (shaded = main 95% CI)", fontsize=8, ha="left", va="top")
    fig.text(0.86, 0.035, "% difference per 5% of energy", ha="center", fontsize=8)
    fig.text(0.515, 0.955, "C", fontsize=10, fontweight="bold", ha="right", va="top")

    written = save_figure(fig, out, "sfig2_nhanes_and_timing")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S2 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
