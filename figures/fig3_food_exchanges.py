"""Figure 3: Equal-energy food exchanges across clinical biomarkers and within-person repeat blood draws.

Draws both panels directly from `source_data/fig3_food_exchanges.csv`,
`source_data/within_person_shares.csv`, and `source_data/calibration_summary_shares.csv`
with zero participant-level data:
  A. Six clinical biomarkers across 3 equal-energy food exchanges on standardized biomarker SD units.
  B. Within-person longitudinal change across consecutive blood draws (>=60 days apart) vs cross-sectional estimates.

Usage:
    python figures/fig3_food_exchanges.py [--out-dir outputs/figures]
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
import numpy as np
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import AX_COL, COL, apply_figure_style, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    f3 = pd.read_csv(source_data_path("fig3_food_exchanges.csv"))
    wps = pd.read_csv(source_data_path("within_person_shares.csv"))
    cal = pd.read_csv(source_data_path("calibration_summary_shares.csv")).iloc[0]

    pa = f3[f3.panel == "A"].copy()
    ex_specs = [
        ("Whole plant in place of refined or processed", "Whole plant in place of\nrefined or processed", COL["wp"], "o"),
        ("Animal in place of refined or processed", "Animal in place of\nrefined or processed", COL["anrf"], "D"),
        ("Animal in place of whole plant", "Animal in place of\nwhole plant", COL["an"], "o"),
    ]

    K = pd.concat(
        [
            wps[(wps.model == "diet") & wps.term.isin(["rf_wp", "an_wp", "an_rf"])],
            wps[(wps.model == "diet+activity") & wps.term.isin(["exd", "steps2k"])],
        ]
    )
    K = K[K.marker != "hsCRP"].copy()
    K["b_c"] = np.log1p(K.cs_pct / 100.0)
    K["in_slope"] = K.cs_p < 0.05
    sig = K[K.in_slope]
    slope = float(cal.calibration_slope)
    same = int((np.sign(sig.b) == np.sign(sig.b_c)).sum())
    apw = K[(K.marker == "ApoB") & (K.term == "an_wp")].iloc[0]
    term_map = {
        "rf_wp": ("Refined or processed in place of whole plant", COL["rf"], "o"),
        "an_wp": ("Animal in place of whole plant", COL["an"], "o"),
        "an_rf": ("Animal in place of refined or processed", COL["anrf"], "D"),
        "exd": ("Exercise days (per 1/wk)", COL["exd"], "s"),
        "steps2k": ("Daily steps (per 2,000)", COL["steps"], "s"),
    }

    apply_figure_style(sizes=(8, 7, 7))
    fs_b, fs_s, fs_t = 8, 7, 7
    w_in, h_in = 6.85, 5.80
    fig = plt.figure(figsize=(w_in, h_in))
    inch = lambda x0, y0, w, h: [x0 / w_in, y0 / h_in, w / w_in, h / h_in]
    x0, x1 = 1.92, 6.72
    mn = lambda s: s.replace("-", "\u2212")

    mk_rows = [
        ("ApoB", "ApoB", "Lipoprotein", 0.0),
        ("LDL-C", "LDL-C (n = 586)", "Lipoprotein", 0.85),
        ("Fasting insulin", "Fasting insulin", "Insulin-triglyceride", 2.05),
        ("Triglycerides", "Triglycerides", "Insulin-triglyceride", 2.90),
        ("CGM mean glucose", "24-h CGM glucose", "Glycemic", 4.10),
        ("hsCRP", "hsCRP (n = 426)", "Inflammatory", 5.25),
    ]

    y_a, h_a = 3.28, 1.88
    gap_a = 0.16
    cw_a = (x1 - x0 - 2 * gap_a) / 3.0

    ax_lab = fig.add_axes(inch(0.02, y_a, x0 - 0.06, h_a))
    ax_lab.set_xlim(0, 1)
    ax_lab.set_ylim(5.85, -0.55)
    ax_lab.axis("off")
    for _, mk_disp, _, yv in mk_rows:
        ax_lab.text(0.98, yv, mk_disp, ha="right", va="center", fontsize=fs_s, color="#111111")

    for p_lbl, y0_p, y1_p in [("Lipoprotein", 0.0, 0.85), ("Insulin-\ntriglyceride", 2.05, 2.90), ("Glycemic", 4.10, 4.10), ("Inflammatory", 5.25, 5.25)]:
        ym = 0.5 * (y0_p + y1_p)
        col_p = AX_COL[p_lbl.replace("\n", "")]
        pad = 0.22 if y1_p > y0_p else 0.20
        ax_lab.plot([0.45, 0.45], [y0_p - pad, y1_p + pad], color=col_p, lw=1.4, solid_capstyle="butt")
        ax_lab.text(0.42, ym, p_lbl, ha="right", va="center", fontsize=fs_t, color=col_p, fontweight="bold", linespacing=0.95)

    for j, (ex_name, ex_title, clr, mkr) in enumerate(ex_specs):
        xa = x0 + j * (cw_a + gap_a)
        a = fig.add_axes(inch(xa, y_a, cw_a, h_a))
        a.set_xlim(-0.32, 0.32)
        a.set_ylim(5.85, -0.55)
        a.axvline(0, color="#888888", lw=0.7, zorder=1)
        for ydiv in (1.45, 3.50, 4.68):
            a.axhline(ydiv, color="#EEEEEE", lw=0.6, zorder=0)
        for mk_key, _, _, yv in mk_rows:
            r = pa[(pa.outcome == mk_key) & (pa.exchange == ex_name)].iloc[0]
            filled = float(r.q) < 0.05
            a.plot([r.lo_sd, r.hi_sd], [yv, yv], color=clr, lw=1.0, ls="-" if filled else (0, (2, 1)), solid_capstyle="butt", zorder=2)
            a.plot(r.est_sd, yv, marker=mkr, ms=3.8 if mkr == "D" else 4.2, mfc=clr if filled else "white", mec=clr, mew=0.95, zorder=3)
            fmt_p = f"{r.est:+.1f}%" if abs(r.est) >= 0.5 else f"{r.est:+.2f}%"
            lbl_p = mn(fmt_p)
            txt_col = clr if filled else "#777777"
            if not filled:
                if r.est_sd >= 0:
                    a.text(max(r.hi_sd, 0.0) + 0.012, yv, lbl_p, ha="left", va="center", fontsize=fs_t, color=txt_col)
                else:
                    a.text(min(r.lo_sd, 0.0) - 0.012, yv, lbl_p, ha="right", va="center", fontsize=fs_t, color=txt_col)
            elif r.est_sd >= 0:
                a.text(r.hi_sd + 0.012, yv, lbl_p, ha="left", va="center", fontsize=fs_t, color=txt_col)
            else:
                a.text(r.lo_sd - 0.012, yv, lbl_p, ha="right", va="center", fontsize=fs_t, color=txt_col)
        a.set_yticks([])
        a.spines["left"].set_visible(False)
        a.set_xticks([-0.2, -0.1, 0, 0.1, 0.2])
        a.set_xticklabels(["\u22120.2", "\u22120.1", "0", "0.1", "0.2"], fontsize=fs_t)
        a.tick_params(axis="x", length=2.2, pad=1.8)
        a.text(0.5, 1.04, ex_title, transform=a.transAxes, ha="center", va="bottom", fontsize=fs_s, color=clr, fontweight="bold", linespacing=1.05)

    fig.text((x0 + x1) / 2 / w_in, (y_a - 0.27) / h_in,
             "Standardized difference per 5% of energy, SD (labels give % difference; open symbols q \u2265 0.05)",
             ha="center", va="top", fontsize=fs_s)
    fig.text(x0 / w_in, (y_a - 0.44) / h_in, "\u2190 lower (favorable)", ha="left", va="top", fontsize=fs_t, color=COL["neutral"])
    fig.text(x1 / w_in, (y_a - 0.44) / h_in, "higher (unfavorable) \u2192", ha="right", va="top", fontsize=fs_t, color=COL["neutral"])
    y_ta = y_a + h_a + 0.36
    fig.text(0.05 / w_in, y_ta / h_in, "A", fontsize=10, fontweight="bold", va="baseline")
    fig.text(0.24 / w_in, y_ta / h_in, "Whole plant swaps align with lower estimates across all 4 axes, whereas animal for refined splits lipids and glucose",
             fontsize=fs_b, va="baseline")

    # Panel B
    x_c, y_c, w_c, h_c = 0.62, 0.42, 3.05, 2.02
    a = fig.add_axes(inch(x_c, y_c, w_c, h_c))
    lim, lo_y = 10.5, -11.0
    a.set_xlim(-8.5, lim)
    a.set_ylim(lo_y, lim)
    a.axhline(0, color="#BBBBBB", lw=0.5, zorder=0)
    a.axvline(0, color="#BBBBBB", lw=0.5, zorder=0)
    gx = np.linspace(-8.5, lim, 200)
    a.plot(gx, gx, color=COL["neutral"], lw=0.7, ls=(0, (1.5, 1.5)), zorder=1)
    a.plot(gx, 100 * np.expm1(slope * np.log1p(gx / 100.0)), color="black", lw=1.0, zorder=2)
    for _, r in K.sort_values("in_slope").iterrows():
        _, clr, mk_ = term_map[r.term]
        a.plot([r.cs_pct, r.cs_pct], [r.lo, r.hi], color=clr, lw=0.5, alpha=0.55, zorder=2, solid_capstyle="butt")
        a.plot(r.cs_pct, r.pct, marker=mk_, ms=3.6 if mk_ == "D" else 4.0, mfc=clr if r.in_slope else "white", mec=clr, mew=0.9, zorder=4)
    a.annotate("ApoB, animal in place of\nwhole plant: " + mn(f"{apw.pct:.1f}% ({apw.lo:.1f} to {apw.hi:.1f})"),
               xy=(apw.cs_pct, apw.pct), xytext=(-7.9, 7.6), fontsize=fs_t, color=COL["an"], ha="left", va="center", linespacing=1.05,
               arrowprops=dict(arrowstyle="-", color=COL["an"], lw=0.5, shrinkA=0, shrinkB=0), zorder=3)
    a.text(0.97, 0.05, mn(f"Descriptive slope {slope:.2f}\n{same} of {len(sig)} in the same direction"),
           transform=a.transAxes, ha="right", va="bottom", fontsize=fs_t, color="black", linespacing=1.15)
    a.set_xlabel("Cross-sectional estimate, % difference per unit", fontsize=fs_s)
    a.set_ylabel("Within-person estimate,\n% change per unit change", fontsize=fs_s)
    a.set_xticks([-5, 0, 5, 10])
    a.set_yticks([-10, -5, 0, 5, 10])
    a.set_xticklabels([mn(str(v)) for v in (-5, 0, 5, 10)], fontsize=fs_t)
    a.set_yticklabels([mn(str(v)) for v in (-10, -5, 0, 5, 10)], fontsize=fs_t)

    y_tc = y_c + h_c + 0.14
    fig.text(0.05 / w_in, y_tc / h_in, "B", fontsize=10, fontweight="bold", va="baseline")
    fig.text(0.24 / w_in, y_tc / h_in, "Within-person diet changes across repeat blood draws match cross-sectional directions", fontsize=fs_b, va="baseline")

    kx = 3.84
    k = fig.add_axes(inch(kx, y_c + 0.01, x1 - kx, h_c + 0.01))
    k.axis("off")
    k.set_xlim(0, 1)
    k.set_ylim(0, 1)
    ys = np.linspace(0.90, 0.58, 5)
    k.text(0.0, 0.995, "Food exchanges per 5% of energy; activity as labeled", va="top", fontsize=fs_t, color=COL["neutral"])
    for yy, tk in zip(ys, ["rf_wp", "an_wp", "an_rf", "steps2k", "exd"]):
        lab, clr, mk_ = term_map[tk]
        k.plot(0.04, yy, marker=mk_, ms=3.6 if mk_ == "D" else 4.0, mfc=clr, mec=clr, mew=0.9)
        k.text(0.09, yy, lab, va="center", fontsize=fs_t, color=clr)
    n_within_sig = int(((np.sign(sig.b) == np.sign(sig.b_c)) & (sig.p < 0.05)).sum())
    k.plot(0.04, 0.45, marker="o", ms=4.0, mfc="white", mec=COL["neutral"], mew=0.9)
    k.text(0.09, 0.45, "Open: cross-sectional P \u2265 0.05 (not in slope)", va="center", fontsize=fs_t, color=COL["neutral"])
    k.plot([0.0, 0.08], [0.35, 0.35], color="black", lw=1.0)
    k.text(0.09, 0.35, "Descriptive weighted slope (within on cross-sectional)", va="center", fontsize=fs_t)
    k.plot([0.0, 0.08], [0.25, 0.25], color=COL["neutral"], lw=0.7, ls=(0, (1.5, 1.5)))
    k.text(0.09, 0.25, "Line of equality (1:1)", va="center", fontsize=fs_t)
    k.text(0.0, 0.01, mn(f"6 markers (hsCRP excluded), 30 marker\u2013exposure pairs\n({n_within_sig} of {len(sig)} also P < 0.05 within person);\nApoB: {int(apw.n_pairs)} draw pairs in {int(apw.n_people)} people"),
           va="bottom", fontsize=fs_t, color=COL["neutral"], linespacing=1.15)

    written = save_figure(fig, out, "fig3_food_exchanges", bbox_inches=mpl.transforms.Bbox([[0, 0], [w_in, h_in]]))
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 3 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
