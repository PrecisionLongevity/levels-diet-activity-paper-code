"""Graphical Abstract: Multiweek Digital Phenotyping Separates Diet and Movement Across Four Biomarker Axes.

Reads aggregate source tables from `source_data/` (zero participant-level data required)
and renders `graphical_abstract.{pdf,png}` in the output directory.

Usage:
    python figures/graphical_abstract.py [--out-dir outputs/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)

    ld = pd.read_csv(source_data_path("sfig1_logging_depth.csv"))
    fg = pd.read_csv(source_data_path("food_group_associations.csv"))
    cs = pd.read_csv(source_data_path("common_scale_estimates.csv"))
    sub = pd.read_csv(source_data_path("substitution_markers_axes.csv"))
    ds = pd.read_csv(source_data_path("diet_scores_markers_axes.csv"))
    vp = pd.read_csv(source_data_path("variance_partition.csv")).set_index("outcome")
    em = pd.read_csv(source_data_path("exercise_modalities.csv"))

    # 1. Regression-dilution parameters (matching Figure 1D)
    k80_df = ld[ld.series == "k80"].set_index("r_category")
    rv = {c: float(k80_df.loc[c, "r_value"]) for c in ("Whole plant", "Animal", "Refined or processed")}
    k80 = {c: float(k80_df.loc[c, "k_value"]) for c in ("Whole plant", "Animal", "Refined or processed")}

    # 2. Grain contrast: acute 2-h post-meal rise vs habitual fasting insulin
    rg_ins = fg[(fg.group == "refined grains") & (fg.outcome == "Fasting insulin")].iloc[0]
    wg_ins = fg[(fg.group == "whole grains") & (fg.outcome == "Fasting insulin")].iloc[0]

    # 3. Equal-energy swaps per SD + BH-FDR q values (40 primary marker tests)
    out4 = ["CGM mean glucose", "Fasting insulin", "hsCRP", "ApoB"]
    wp_vals = [float(cs[(cs.exposure == "whole plant in place of refined at equal energy") & (cs.outcome == m)].iloc[0].est_per_SD) for m in out4]
    an_vals = [float(cs[(cs.exposure == "animal in place of refined at equal energy") & (cs.outcome == m)].iloc[0].est_per_SD) for m in out4]
    wp_qs = [float(sub[(sub.contrast == "refined in place of whole plant") & (sub.outcome == m)].iloc[0].q) for m in out4]
    an_qs = [float(sub[(sub.contrast == "animal in place of refined") & (sub.outcome == m)].iloc[0].q) for m in out4]

    # 4. Low-carb vs Mediterranean diet scores (% per SD) + FDR q
    sc3 = ["Low-carb, healthy", "Mediterranean", "Low-carb, animal"]
    out3 = ["CGM mean glucose", "Fasting insulin", "ApoB"]
    ds_est = {sc: [float(ds[(ds.score == sc) & (ds.outcome == m)].iloc[0].est) for m in out3] for sc in sc3}
    ds_q = {sc: [float(ds[(ds.score == sc) & (ds.outcome == m)].iloc[0].q) for m in out3] for sc in sc3}

    # 5. Unique in-sample incremental R^2 (% pts)
    vp_rows = [
        ("Lipoprotein axis", float(vp.loc["Axis: Lipoprotein (ApoB, LDL-C)", "R2_diet_only"]),
         float(vp.loc["Axis: Lipoprotein (ApoB, LDL-C)", "R2_activity_only"]), "#7F3C8D"),
        ("Insulin-TG axis", float(vp.loc["Axis: Insulin-TG (insulin, TG, low HDL)", "R2_diet_only"]),
         float(vp.loc["Axis: Insulin-TG (insulin, TG, low HDL)", "R2_activity_only"]), "#E68310"),
        ("Glycemic axis", float(vp.loc["Axis: Glycaemic (CGM, HbA1c, FPG)", "R2_diet_only"]),
         float(vp.loc["Axis: Glycaemic (CGM, HbA1c, FPG)", "R2_activity_only"]), "#3969AC"),
        ("hsCRP (n = 393)", float(vp.loc["Axis: Inflammatory (hsCRP)", "R2_diet_only"]),
         float(vp.loc["Axis: Inflammatory (hsCRP)", "R2_activity_only"]), "#66A61E"),
    ]

    # 6. Joint 4-modality movement model (BH-FDR across 16 modality tests)
    em4 = em[em.outcome.isin(["ApoB", "Fasting insulin", "CGM mean glucose", "hsCRP"])].copy()
    em4["q_bh16"] = multipletests(em4["p"].values, method="fdr_bh")[1]
    em_idx = em4.set_index(["modality", "outcome"])

    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    col = dict(
        navy="#162436", slate="#334155", muted="#64748B", border="#CBD5E1", bg="#F8FAFC",
        wp="#009E73", an="#D55E00", anrf="#C88200", rf="#CC79A7",
        steps="#56B4E9", vigo="#0072B2", stre="#1F4E78", diet="#475569",
        LIPO="#7F3C8D", IR="#E68310", GLY="#3969AC", INFL="#66A61E",
    )

    fig = plt.figure(figsize=(12.0, 6.85), facecolor="white")
    bg_ax = fig.add_axes([0, 0, 1, 1], frameon=False)
    bg_ax.set_xlim(0, 100)
    bg_ax.set_ylim(0, 100)
    bg_ax.set_xticks([])
    bg_ax.set_yticks([])

    # Top banner
    bg_ax.add_patch(FancyBboxPatch((1.2, 89.4), 97.6, 9.4, boxstyle="round,pad=0.3,rounding_size=1.2", fc=col["navy"], ec="none"))
    bg_ax.text(2.6, 95.5, "Multiweek Digital Phenotyping Separates Diet and Movement Across Four Biomarker Axes",
               color="white", fontsize=12.1, fontweight="bold", va="center", ha="left")
    bg_ax.text(2.6, 91.6, "2,641 US adults without diabetes   |   125,700 logged days   |   Median 71% AI-assisted calories   |   Wearable steps & exercise   |   24-h CGM + blood panels",
               color="#CBD5E1", fontsize=8.1, va="center", ha="left")

    # Three cards
    cards = [
        (1.2, 30.2, "1. 1 to 2 Weeks of AI Logging Captures Diet", "#E2E8F0"),
        (32.3, 35.8, '2. Food Swaps & Why "Low-Carb" Splits Two Ways', "#CBD5E1"),
        (69.0, 29.8, "3. Diet & Movement: Distinct Biomarker Axes", "#E2E8F0"),
    ]
    for x0, w, title, ec in cards:
        bg_ax.add_patch(FancyBboxPatch((x0, 8.6), w, 79.2, boxstyle="round,pad=0.2,rounding_size=1.2", fc=col["bg"], ec=ec, lw=1.1))
        bg_ax.add_patch(FancyBboxPatch((x0, 83.0), w, 4.8, boxstyle="round,pad=0.2,rounding_size=1.0", fc="#E2E8F0" if x0 != 32.3 else "#DBEAFE", ec="none"))
        bg_ax.text(x0 + 1.1, 85.4, title, color=col["navy"], fontsize=9.0, fontweight="bold", va="center", ha="left")

    # Card 1 top: Logging-depth curves
    bg_ax.text(2.4, 80.3, "ApoB slope consistent across AI-share thirds (P = 0.69)", fontsize=7.3, fontweight="bold", color=col["navy"])
    ax1a = fig.add_axes([0.056, 0.530, 0.239, 0.235], facecolor="white")
    k_grid = np.linspace(1.0, 28.0, 120)
    k_pts = np.array([1, 2, 4, 7, 14, 21, 28], dtype=float)
    cat_specs = [
        ("Whole plant", col["wp"], "o", f"Whole plant ({k80['Whole plant']:.1f} d)"),
        ("Animal", col["an"], "s", f"Animal ({k80['Animal']:.1f} d)"),
        ("Refined or processed", col["rf"], "^", f"Refined/proc. ({k80['Refined or processed']:.1f} d)"),
    ]
    for cname, ccol, cmk, clab in cat_specs:
        r_val = rv[cname]
        ax1a.plot(k_grid, 100.0 / (1.0 + r_val / k_grid), "-", color=ccol, lw=1.45, label=clab)
        ax1a.plot(k_pts, 100.0 / (1.0 + r_val / k_pts), cmk, color=ccol, ms=2.8, mec="white", mew=0.35)
    ax1a.axvspan(k80["Whole plant"], k80["Refined or processed"], color=col["wp"], alpha=0.12, lw=0)
    ax1a.axhline(80, color=col["wp"], ls="--", lw=0.85)
    ax1a.axvline(2, color="#94A3B8", ls=":", lw=0.9)
    two_day = [100.0 / (1.0 + r_v / 2.0) for r_v in rv.values()]
    ax1a.text(2.4, 24, f"2 days (modeled):\n{min(two_day):.0f}% to {max(two_day):.0f}%", fontsize=6.4, color=col["slate"], va="bottom")
    ax1a.text(12.0, 73.5, "6 to 11 d: 80% signal", fontsize=6.9, color=col["wp"], fontweight="bold", ha="left", va="center")
    ax1a.set_xlim(0.5, 28.8)
    ax1a.set_ylim(20, 104)
    ax1a.set_xticks([2, 6, 11, 14, 28])
    ax1a.set_yticks([20, 40, 60, 80, 100])
    ax1a.tick_params(labelsize=6.9)
    ax1a.set_xlabel("Logged complete days", fontsize=7.3, color=col["slate"])
    ax1a.set_ylabel("Modeled % of habitual signal", fontsize=7.1, color=col["slate"])
    ax1a.legend(loc="lower right", frameon=False, fontsize=6.3, handlelength=1.2, labelspacing=0.25)

    # Card 1 bottom: Acute glucose rise vs habitual fasting insulin
    bg_ax.add_patch(FancyBboxPatch((2.3, 10.2), 28.0, 34.0, boxstyle="round,pad=0.2,rounding_size=0.9", fc="white", ec="#E2E8F0", lw=0.9))
    bg_ax.text(3.3, 41.5, "Acute Post-Meal CGM Rise \u2260 Fasting Insulin Risk", fontsize=8.0, fontweight="bold", color=col["navy"])
    bg_ax.text(3.3, 38.5, "Both raise 2-h meal glucose; fasting insulin (per 5% kcal) diverges:", fontsize=6.6, color=col["muted"])
    ax1b = fig.add_axes([0.088, 0.148, 0.200, 0.192], facecolor="white")
    y_g = np.array([1.0, 0.0])
    ax1b.axvline(0, color="#64748B", lw=0.8)
    ax1b.barh(y_g + 0.17, [float(rg_ins.acute), float(wg_ins.acute)], height=0.28, color=["#94A3B8", "#94A3B8"], alpha=0.65)
    ax1b.barh(y_g - 0.17, [float(rg_ins.est), float(wg_ins.est)], height=0.28, color=[col["rf"], col["wp"]])
    ax1b.text(float(rg_ins.acute) + 1.2, 1.17, f"+{float(rg_ins.acute):.1f}% meal rise", va="center", fontsize=6.7, color=col["slate"])
    ax1b.text(float(rg_ins.est) + 1.2, 0.83, f"+{float(rg_ins.est):.1f}% fasting insulin", va="center", fontsize=6.8, fontweight="bold", color=col["rf"])
    ax1b.text(float(wg_ins.acute) + 1.2, 0.17, f"+{float(wg_ins.acute):.1f}% meal rise", va="center", fontsize=6.7, color=col["slate"])
    ax1b.text(1.5, -0.17, f"\u2212{abs(float(wg_ins.est)):.1f}% fasting insulin", va="center", ha="left", fontsize=6.8, fontweight="bold", color=col["wp"])
    ax1b.set_yticks(y_g)
    ax1b.set_yticklabels(["Refined\ngrains", "Whole\ngrains"], fontsize=7.3, fontweight="bold")
    ax1b.set_xlim(-14, 78)
    ax1b.set_xticks([-10, 0, 20, 40])
    ax1b.set_xticklabels(["\u221210", "0", "20", "40"], fontsize=6.8)
    ax1b.tick_params(labelsize=6.8)
    ax1b.set_xlabel("Percent difference (%)", fontsize=7.1, color=col["slate"])

    # Card 2 top: Equal-energy swaps in place of refined foods
    bg_ax.text(33.5, 80.3, "Equal-Energy Swaps in Place of Refined Foods (% per SD)", fontsize=8.0, fontweight="bold", color=col["navy"])
    ax2a = fig.add_axes([0.418, 0.548, 0.244, 0.222], facecolor="white")
    y2 = np.arange(4)[::-1].astype(float)
    labs2 = ["24-h CGM glucose", "Fasting insulin", "hsCRP (n = 426)", "ApoB"]
    ax2a.axvline(0, color="#64748B", lw=0.8)
    ax2a.barh(y2 + 0.17, wp_vals, height=0.30, color=col["wp"], label="Whole plant in place of refined")
    ax2a.barh(y2 - 0.17, an_vals, height=0.30, color=col["anrf"], label="Animal in place of refined")
    for yi, wv, wq, av, aq in zip(y2, wp_vals, wp_qs, an_vals, an_qs):
        w_ns = " (NS)" if wq >= 0.05 else ""
        ax2a.text(wv - 0.6 if wv < 0 else wv + 0.6, yi + 0.17, f"{wv:+.1f}%{w_ns}".replace("-", "\u2212"),
                  va="center", ha="right" if wv < 0 else "left", fontsize=6.9, fontweight="bold", color=col["wp"])
        a_ns = " (NS)" if aq >= 0.05 else ""
        ax2a.text(av - 0.6 if av < 0 else av + 0.6, yi - 0.17, f"{av:+.1f}%{a_ns}".replace("-", "\u2212"),
                  va="center", ha="right" if av < 0 else "left", fontsize=6.9, fontweight="bold", color=col["anrf"])
    ax2a.set_yticks(y2)
    ax2a.set_yticklabels(labs2, fontsize=7.3, fontweight="bold", color=col["slate"])
    ax2a.set_xlim(-32, 16)
    ax2a.set_xticks([-20, -10, 0, 10])
    ax2a.set_xticklabels(["\u221220%", "\u221210%", "0%", "+10%"], fontsize=6.9)
    ax2a.legend(loc="lower left", bbox_to_anchor=(-0.34, -0.34), ncol=2, frameon=False, fontsize=6.9, handlelength=1.2)

    # Card 2 bottom: Low-carb split
    bg_ax.add_patch(FancyBboxPatch((33.4, 10.2), 33.6, 36.2, boxstyle="round,pad=0.2,rounding_size=0.9", fc="#FFFBEB", ec="#F59E0B", lw=1.0))
    bg_ax.text(34.4, 43.8, '"Low-Carb" Splits by Source: Healthy vs. Animal (% per SD)', fontsize=7.8, fontweight="bold", color=col["navy"])
    bg_ax.text(34.4, 41.0, "Healthy low-carb mirrors Mediterranean; animal low-carb tracks +4.9% ApoB:", fontsize=6.8, color=col["slate"])
    ax2b = fig.add_axes([0.432, 0.195, 0.228, 0.176], facecolor="#FFFBEB")
    y_lc = np.array([2.0, 1.0, 0.0])
    ax2b.axvline(0, color="#64748B", lw=0.8)
    apob_lc = [ds_est[s][2] for s in sc3]; apob_q = [ds_q[s][2] for s in sc3]
    ins_lc = [ds_est[s][1] for s in sc3]; ins_q = [ds_q[s][1] for s in sc3]
    cgm_lc = [ds_est[s][0] for s in sc3]; cgm_q = [ds_q[s][0] for s in sc3]
    ax2b.barh(y_lc + 0.23, apob_lc, height=0.21, color=col["LIPO"])
    ax2b.barh(y_lc, ins_lc, height=0.21, color=col["IR"])
    ax2b.barh(y_lc - 0.23, cgm_lc, height=0.21, color=col["GLY"])
    for yi, a_v, a_q, i_v, i_q, c_v, c_q in zip(y_lc, apob_lc, apob_q, ins_lc, ins_q, cgm_lc, cgm_q):
        for offset, val, qv, prefix, clr in [
            (0.23, a_v, a_q, "ApoB", col["LIPO"]),
            (0.0, i_v, i_q, "Ins", col["IR"]),
            (-0.23, c_v, c_q, "CGM", col["GLY"]),
        ]:
            tag = f"{prefix} {val:+.1f}%".replace("-", "\u2212") + (" (NS)" if qv >= 0.05 else "")
            ax2b.text(val - 0.5 if val < 0 else val + 0.5, yi + offset, tag,
                      va="center", ha="right" if val < 0 else "left", fontsize=6.6, fontweight="bold", color=clr)
    ax2b.set_yticks(y_lc)
    ax2b.set_yticklabels(["Healthy low-carb\nscore", "Mediterranean\ndiet score", "Animal-based\nlow-carb"],
                         fontsize=7.1, fontweight="bold", color=col["navy"])
    ax2b.set_xlim(-22.0, 15.5)
    ax2b.set_xticks([-12, -6, 0, 6])
    ax2b.set_xticklabels(["\u221212%", "\u22126%", "0%", "+6%"], fontsize=6.8)
    bg_ax.text(34.4, 12.6,
               "Linear across intake deciles (P \u2265 0.09); animal vs whole plant ApoB (per 5% kcal):\n+2.7% primary (+2.5% BMI-, +2.1% TG-adj.) & +3.4% within person (repeat draws).",
               fontsize=5.75, fontweight="bold", color=col["slate"], va="center")

    # Card 3 top: Unique R^2
    bg_ax.text(70.2, 80.3, "Unique In-Sample R\u00b2 (% pts)", fontsize=8.0, fontweight="bold", color=col["navy"])
    ax3a = fig.add_axes([0.800, 0.550, 0.173, 0.212], facecolor="white")
    y3 = np.arange(4)[::-1].astype(float)
    d_r2 = [r[1] for r in vp_rows]
    a_r2 = [r[2] for r in vp_rows]
    ax3a.barh(y3 + 0.17, d_r2, height=0.30, color=col["diet"], label="Diet only")
    ax3a.barh(y3 - 0.17, a_r2, height=0.30, color=col["vigo"], label="Activity only")
    for yi, dv, av in zip(y3, d_r2, a_r2):
        ax3a.text(dv + 0.18, yi + 0.17, f"{dv:.1f}", va="center", fontsize=6.9, fontweight="bold", color=col["diet"])
        ax3a.text(av + 0.18, yi - 0.17, f"{av:.1f}", va="center", fontsize=6.9, fontweight="bold", color=col["vigo"])
    ax3a.set_yticks(y3)
    ax3a.set_yticklabels([r[0] for r in vp_rows], fontsize=7.1, fontweight="bold")
    for tl, r in zip(ax3a.get_yticklabels(), vp_rows):
        tl.set_color(r[3])
    ax3a.set_xlim(0, 7.6)
    ax3a.set_xticks([0, 2, 4, 6])
    ax3a.tick_params(labelsize=6.8)
    ax3a.legend(loc="upper right", bbox_to_anchor=(1.02, 1.13), ncol=2, frameon=False, fontsize=6.8, handlelength=1.1, columnspacing=0.8)

    # Card 3 bottom: Movement modalities
    bg_ax.add_patch(FancyBboxPatch((70.1, 10.2), 27.6, 37.6, boxstyle="round,pad=0.2,rounding_size=0.9", fc="white", ec="#E2E8F0", lw=0.9))
    bg_ax.text(71.1, 45.1, "Distinct Movement Signatures (% per SD)", fontsize=8.0, fontweight="bold", color=col["navy"])
    bg_ax.text(71.1, 42.3, "4-modality model adj. for diet (n = 2,641; hsCRP n = 426):", fontsize=6.55, color=col["muted"])

    xs_col = [80.8, 85.3, 90.2, 94.8]
    headers = [
        ("ApoB", "ApoB", xs_col[0], col["LIPO"], 1),
        ("Insulin", "Fasting insulin", xs_col[1], col["IR"], 1),
        ("24-h CGM", "CGM mean glucose", xs_col[2], col["GLY"], 2),
        ("hsCRP", "hsCRP", xs_col[3], col["INFL"], 1),
    ]
    for htxt, _, hx, hcol, _ in headers:
        bg_ax.text(hx, 38.8, htxt, fontsize=7.0, fontweight="bold", color=hcol, ha="center", va="center")
    bg_ax.plot([71.1, 96.8], [37.2, 37.2], color="#CBD5E1", lw=0.8)

    mod_specs = [
        ("Daily steps", "Daily steps", col["steps"], 33.3, lambda sd: f"+{sd:,.0f}/d"),
        ("Strength", "Strength training", col["stre"], 26.5, lambda sd: f"+{sd:.1f} h/wk"),
        ("Vigorous cardio", "Vigorous cardio", col["vigo"], 19.7, lambda sd: f"+{sd:.1f} h/wk"),
    ]
    for disp_name, mod_key, mcol, my, fmt_sd in mod_specs:
        sd_val = float(em_idx.loc[(mod_key, "ApoB"), "sd_native"])
        bg_ax.text(71.1, my + 1.0, disp_name, fontsize=7.1, fontweight="bold", color=mcol, va="center")
        bg_ax.text(71.1, my - 1.3, fmt_sd(sd_val), fontsize=6.5, color=col["muted"], va="center")
        for _, out_key, cx, ccol, dec in headers:
            row = em_idx.loc[(mod_key, out_key)]
            est_v = float(row["est_per_SD"])
            if float(row["q_bh16"]) < 0.05:
                ctxt = f"{est_v:+.{dec}f}%".replace("-", "\u2212")
                bg_ax.add_patch(FancyBboxPatch((cx - 1.95, my - 1.6), 3.9, 3.2, boxstyle="round,pad=0.08,rounding_size=0.5", fc=ccol, alpha=0.13, ec=ccol, lw=0.7))
                bg_ax.text(cx, my, ctxt, fontsize=6.7, fontweight="bold", color=ccol, ha="center", va="center")
            else:
                bg_ax.text(cx, my, "NS", fontsize=6.6, color="#94A3B8", ha="center", va="center")

    bg_ax.text(71.1, 13.0, "Steps align with lower insulin & hsCRP despite flat CGM;\nstrength & vigorous cardio align with lower 24-h CGM.",
               fontsize=6.6, color=col["slate"], va="center")

    # Bottom takeaway strip
    bg_ax.add_patch(FancyBboxPatch((1.2, 1.2), 97.6, 5.9, boxstyle="round,pad=0.2,rounding_size=0.9", fc="#F1F5F9", ec="#CBD5E1", lw=0.9))
    bg_ax.text(50.0, 4.15,
               "Takeaway: Both whole plant and animal foods in place of refined foods tracked lower 24-h CGM glucose, yet diverged on ApoB.\n"
               "Repeat draws (\u226560 d): 26/30 pairs agreed in direction, including all 19 with cross-sectional P < 0.05 (6 within-person P < 0.05; descriptive slope 0.71).",
               fontsize=7.15, fontweight="bold", color=col["navy"], ha="center", va="center", linespacing=1.35)

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "graphical_abstract", formats=("pdf", "png"), png_dpi=300)
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the Graphical Abstract from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
