"""Figure 5: Complementary cardiometabolic profiles of diet, daily walking, and structured exercise modalities.

Draws all three panels directly from `source_data/fig5_diet_and_activity.csv`,
`source_data/variance_partition.csv`, `source_data/activity_share_correlation.csv`,
`source_data/exercise_modalities.csv`, `source_data/common_scale_estimates.csv`,
and `source_data/substitution_markers_axes.csv` with zero participant-level data:
  A. Mean food-category energy shares across deciles of daily steps and exercise days/week.
  B. Stacked incremental R^2 over covariates partitioned into unique diet, shared, and unique activity.
  C. Biomarker percentage differences per SD of all exercise days and jointly modeled movement modalities.

Usage:
    python figures/fig5_diet_and_activity.py [--out-dir outputs/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import COL, apply_figure_style, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    f5 = pd.read_csv(source_data_path("fig5_diet_and_activity.csv"))
    vp = pd.read_csv(source_data_path("variance_partition.csv")).set_index("outcome")
    corr = pd.read_csv(source_data_path("activity_share_correlation.csv")).set_index("Unnamed: 0")
    cs = pd.read_csv(source_data_path("common_scale_estimates.csv"))
    tm = pd.read_csv(source_data_path("substitution_markers_axes.csv"))
    em = pd.read_csv(source_data_path("exercise_modalities.csv"))

    # Panel A deciles parsed cleanly from fig5_diet_and_activity.csv
    sh_specs = [("wp5", "Whole plant", COL["wp"]), ("an5", "Animal", COL["an"]), ("rf5", "Refined or processed", COL["rf"])]
    pa_df = f5[(f5.panel == "A") & (f5.label.str.startswith("tenth "))].copy()
    pa_df["bin"] = pa_df.label.str.extract(r"tenth (\d+)").astype(int)
    pa_df["x"] = pa_df.label.str.extract(r"= ([0-9.]+)").astype(float)

    pc = {}
    for act, grp_name in [("steps2k", "Daily steps tenth"), ("exd", "Exercise days tenth")]:
        sub = pa_df[pa_df.group == grp_name]
        rows = []
        for b, g in sub.groupby("bin"):
            rec = {"bin": int(b), "x": float(g.x.iloc[0])}
            for s, lab, _ in sh_specs:
                row = g[g.series == f"{lab} (% of energy)"].iloc[0]
                rec[s], rec[s + "_lo"], rec[s + "_hi"] = float(row.value), float(row.lo), float(row.hi)
            rows.append(rec)
        pc[act] = pd.DataFrame(rows).sort_values("bin")

    # Panel B variance partition
    b_items = [
        ("Axis: Lipoprotein (ApoB, LDL-C)", "Lipoprotein", COL["LIPO"]),
        ("Axis: Insulin-TG (insulin, TG, low HDL)", "Insulin-triglyceride", COL["IR"]),
        ("Axis: Glycaemic (CGM, HbA1c, FPG)", "Glycemic", COL["GLY"]),
        ("Axis: Inflammatory (hsCRP)", "Inflammatory (n = 393)", COL["INFL"]),
        ("HDL-C", "HDL-C (n = 584)", COL["IR"]),
    ]
    pb = pd.DataFrame(
        [
            dict(
                lab=lab, col=clr, n=int(vp.loc[key, "n"]),
                diet=float(vp.loc[key, "R2_diet_only"]),
                act=float(vp.loc[key, "R2_activity_only"]),
                sh=float(vp.loc[key, "R2_shared"]),
                tot=float(vp.loc[key, "R2_total"]),
            )
            for key, lab, clr in b_items
        ]
    )

    # Panel C movement modalities
    mods = [
        ("Daily steps", "Daily steps", "SD 3,155 steps/d", COL["steps"], "o"),
        ("Vigorous cardio", "Vigorous cardio", "SD 2.4 h/wk", COL["exd"], "s"),
        ("Strength training", "Strength training", "SD 1.8 h/wk", COL["stre"], "D"),
        ("Logged walking", "Logged walking", "SD 3.8 h/wk", COL["walk"], "o"),
    ]
    d_mk = [
        ("ApoB", "ApoB", COL["LIPO"], (-3.6, 2.1), [-3, 0, 2]),
        ("Fasting insulin", "Fasting insulin", COL["IR"], (-14.8, 5.2), [-12, -6, 0]),
        ("CGM mean glucose", "24-h CGM glucose", COL["GLY"], (-1.55, 0.38), [-1.2, -0.6, 0]),
        ("hsCRP", "hsCRP (n = 426)", COL["INFL"], (-27.0, 17.0), [-20, 0, 15]),
    ]
    em4 = em[em.outcome.isin([m[0] for m in d_mk])].copy()
    em4["q"] = multipletests(em4.p.values, method="fdr_bh")[1]

    exd_rows = []
    for mkey, mlab, _, _, _ in d_mk:
        r_cs = cs[(cs.exposure == "Exercise days") & (cs.outcome == mkey)].iloc[0]
        r_q = tm[(tm.outcome == mkey) & (tm.contrast == "+1 exercise day/wk")].iloc[0]
        exd_rows.append(dict(mkey=mkey, est=float(r_cs.est_per_SD), lo=float(r_cs.lo_per_SD), hi=float(r_cs.hi_per_SD), q=float(r_q.q)))
    p_exd = pd.DataFrame(exd_rows).set_index("mkey")

    apply_figure_style(sizes=(8, 7, 7))
    ft, fa = 8, 7
    fig = plt.figure(figsize=(6.85, 7.15))
    gs = fig.add_gridspec(3, 1, height_ratios=[0.95, 1.00, 1.18], hspace=0.62, left=0.02, right=0.985, top=0.945, bottom=0.068)

    # Panel A
    g_a = gs[0].subgridspec(1, 4, width_ratios=[0.11, 0.41, 0.06, 0.41], wspace=0.0)
    ax_a1 = fig.add_subplot(g_a[0, 1])
    ax_a2 = fig.add_subplot(g_a[0, 3], sharey=ax_a1)
    for ax, act, xl in [(ax_a1, "steps2k", "Daily steps (thousands)"), (ax_a2, "exd", "Exercise days per week")]:
        a = pc[act]
        for s, _, clr in sh_specs:
            ax.fill_between(a.x, a[s + "_lo"], a[s + "_hi"], color=clr, alpha=0.22, lw=0)
            ax.plot(a.x, a[s], "-o", color=clr, ms=2.6, lw=1.1, mec="white", mew=0.4)
            rho = float(corr.loc[act, s])
            ax.annotate(f"\u03c1 = {rho:+.2f}".replace("-", "\u2212"), xy=(a.x.iloc[-1], a[s].iloc[-1]),
                        xytext=(4, 0), textcoords="offset points", va="center", ha="left", fontsize=fa, color=clr)
        ax.set_xlabel(xl)
        xmax, xmin = a.x.max(), a.x.min()
        ax.set_xlim(xmin - 0.05 * (xmax - xmin), xmax + 0.36 * (xmax - xmin))
    ax_a1.set_ylabel("Share of energy (%)")
    ax_a1.set_ylim(15, 45)
    plt.setp(ax_a2.get_yticklabels(), visible=False)
    ax_a1.set_xticks([4, 6, 8, 10, 12])
    ax_a2.set_xticks([0, 2, 4, 6])
    ax_a1.annotate("Animal", xy=(pc["steps2k"].x.iloc[0], pc["steps2k"].an5.iloc[0]), xytext=(2, 7), textcoords="offset points", fontsize=fa, color=COL["an"], ha="left", va="center")
    ax_a1.annotate("Whole plant", xy=(pc["steps2k"].x.iloc[0], pc["steps2k"].wp5.iloc[0]), xytext=(2, -8), textcoords="offset points", fontsize=fa, color=COL["wp"], ha="left", va="center")
    ax_a2.text(pc["exd"].x.iloc[0] + 0.1, 30.8, "Refined or processed", fontsize=fa, color=COL["rf"], ha="left", va="center")

    # Panel B
    g_b = gs[1].subgridspec(1, 2, width_ratios=[0.245, 0.755], wspace=0.02)
    ax_b = fig.add_subplot(g_b[0, 1])
    y_b = np.arange(len(pb))[::-1].astype(float)
    y_b[-1] -= 0.30
    for y, r in zip(y_b, pb.itertuples()):
        ax_b.barh(y, r.diet, left=0, height=0.58, color=COL["neutral"], edgecolor="white", lw=0.5)
        ax_b.barh(y, max(r.sh, 0), left=r.diet, height=0.58, color=COL["shared"], edgecolor="white", lw=0.5)
        ax_b.barh(y, r.act, left=r.diet + max(r.sh, 0), height=0.58, color=COL["exd"], edgecolor="white", lw=0.5)
        if r.diet >= 0.9:
            ax_b.text(r.diet / 2.0, y, f"{r.diet:.1f}", ha="center", va="center", fontsize=fa, color="white", fontweight="bold")
        if r.sh >= 0.9:
            ax_b.text(r.diet + r.sh / 2.0, y, f"{r.sh:.1f}", ha="center", va="center", fontsize=fa, color="#333333")
        if r.act >= 0.65:
            ax_b.text(r.diet + max(r.sh, 0) + r.act / 2.0, y, f"{r.act:.1f}", ha="center", va="center", fontsize=fa, color="white", fontweight="bold")
        extra_note = f"  (diet {r.diet:.1f})" if r.diet < 0.9 else ""
        ax_b.text(r.tot + 0.16, y, f"{r.tot:.1f}% total{extra_note}", ha="left", va="center", fontsize=fa, color="#444444")
    ax_b.axvline(0, color="#888888", lw=0.7, zorder=3)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(pb.lab)
    for tl, clr in zip(ax_b.get_yticklabels(), pb.col):
        tl.set_color(clr)
        tl.set_fontweight("bold")
    ax_b.set_xlim(0, 13.0)
    ax_b.set_ylim(y_b.min() - 0.52, y_b.max() + 0.85)
    ax_b.set_xticks([0, 2, 4, 6, 8, 10, 12])
    ax_b.set_xlabel("Incremental R\u00b2 over covariates (percentage points)")
    ax_b.spines["left"].set_visible(False)
    ax_b.tick_params(axis="y", length=0)
    ax_b.legend(
        handles=[Patch(facecolor=COL["neutral"], label="Diet unique"), Patch(facecolor=COL["shared"], label="Shared"), Patch(facecolor=COL["exd"], label="Activity unique")],
        loc="upper right", ncol=3, frameon=False, fontsize=fa, handlelength=1.0, handletextpad=0.35, columnspacing=0.9, bbox_to_anchor=(1.0, 1.06),
    )

    # Panel C
    g_c = gs[2].subgridspec(1, 5, width_ratios=[0.245, 0.188, 0.188, 0.188, 0.188], wspace=0.10)
    ax_c = [fig.add_subplot(g_c[0, i + 1]) for i in range(4)]
    y_exd = 4.45
    y_mods = np.array([3.20, 2.15, 1.10, 0.05])
    all_yticks = [y_exd] + list(y_mods)
    all_ylabs = ["All exercise days\n(SD 2.0 d/wk; 2-term)"] + [f"{m[1]}\n({m[2]})" for m in mods]
    all_ycols = ["#2B5B84"] + [m[3] for m in mods]

    for i, (ax, (mkey, mlab, mcol, xlims, xticks)) in enumerate(zip(ax_c, d_mk)):
        ax.axvline(0, color="#999999", lw=0.6, zorder=0)
        ax.axhline(3.82, color="#CCCCCC", lw=0.7, ls="--", zorder=0)
        rx = p_exd.loc[mkey]
        sig_x = rx.q < 0.05
        ax.plot([rx.lo, rx.hi], [y_exd, y_exd], color="#2B5B84", lw=1.0, ls="-" if sig_x else (0, (2, 1)), zorder=1)
        ax.plot(rx.est, y_exd, "s", ms=3.8, mfc=("#2B5B84" if sig_x else "white"), mec="#2B5B84", mew=1.0, zorder=2)
        for y, (mname, _, _, clr, mk) in zip(y_mods, mods):
            r = em4[(em4.outcome == mkey) & (em4.modality == mname)].iloc[0]
            sig = float(r.q) < 0.05
            ax.plot([r.lo_per_SD, r.hi_per_SD], [y, y], color=clr, lw=1.0, ls="-" if sig else (0, (2, 1)), zorder=1)
            ax.plot(r.est_per_SD, y, mk, ms=3.8 if mk == "D" else 4.0, mfc=(clr if sig else "white"), mec=clr, mew=1.0, zorder=2)
        ax.set_xlim(*xlims)
        ax.set_xticks(xticks)
        ax.set_xticklabels([f"{t:g}".replace("-", "\u2212") for t in xticks])
        ax.set_ylim(-0.55, 5.05)
        ax.set_yticks(all_yticks)
        ax.set_yticklabels(all_ylabs if i == 0 else [])
        if i > 0:
            ax.tick_params(axis="y", length=0)
        ax.set_title(mlab, fontsize=fa, color=mcol, fontweight="bold", loc="center")

    for tl, clr in zip(ax_c[0].get_yticklabels(), all_ycols):
        tl.set_color(clr)
    ax_c[0].set_xlabel("Difference in marker per SD of movement exposure (%; open symbols q \u2265 0.05)", ha="left", x=0.0)

    def _row_title(ax_ref, letter_ch, title, pad=0.012, extra=0.0):
        y = ax_ref.get_position().y1 + pad + extra
        fig.text(0.008, y, letter_ch, ha="left", va="bottom", fontsize=10, fontweight="bold")
        fig.text(0.045, y, title, ha="left", va="bottom", fontsize=ft)

    _row_title(ax_a1, "A", "More active participants eat slightly more whole plant and less refined or animal food", extra=0.004)
    _row_title(ax_b, "B", "Adjusted for one another, diet and physical activity explain largely separate variance", extra=0.008)
    _row_title(ax_c[0], "C", "Daily steps track lower insulin and hsCRP, whereas cardio and strength track lower glucose", extra=0.022)

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "fig5_diet_and_activity")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 5 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
