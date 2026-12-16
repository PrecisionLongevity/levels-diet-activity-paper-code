"""Supplementary Figure S5: Dose-response shape and 4-knot restricted cubic splines across intake tenths.

Draws all four panels directly from `source_data/sfig5_dose_response.csv` with zero participant data.

Usage:
    python figures/sfig5_dose_response.py [--out-dir outputs/figures]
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
from dietpaper.style import COL, apply_figure_style, panel_letter, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    dr = pd.read_csv(source_data_path("sfig5_dose_response.csv"))
    ts = dr[dr.row_type == "test summary"].set_index(["sample", "outcome"])

    apply_figure_style(sizes=(8, 7, 7))
    fs_b, fs_s, fs_t = 8, 7, 7
    w_in, h_in = 6.85, 5.0
    fig, axs = plt.subplots(2, 2, figsize=(w_in, h_in))
    fig.subplots_adjust(left=0.10, right=0.98, top=0.84, bottom=0.09, wspace=0.30, hspace=0.50)

    samples = ["All participants", "Highest logging tier"]
    specs = [
        ("LIPO", "Lipoprotein", "Animal foods", COL["an"], COL["LIPO"]),
        ("IR", "Insulin-triglyceride", "Refined or processed foods", COL["rf"], COL["IR"]),
    ]
    letters = iter("ABCD")

    for i, samp_lab in enumerate(samples):
        for j, (y_col, ylab, xlab, clr, hdr_col) in enumerate(specs):
            a = axs[i, j]
            c_lin = dr[(dr["sample"] == samp_lab) & (dr.outcome == ylab) & (dr.row_type == "linear model curve")].sort_values("share_pct")
            c_spl = dr[(dr["sample"] == samp_lab) & (dr.outcome == ylab) & (dr.row_type == "spline model curve")].sort_values("share_pct")
            dd = dr[(dr["sample"] == samp_lab) & (dr.outcome == ylab) & (dr.row_type == "adjusted mean by tenth")].sort_values("tenth")
            t = ts.loc[(samp_lab, ylab)]
            knots = [float(v) for v in str(t.knots_pct).split(";")]

            a.fill_between(c_spl.share_pct, c_spl.lo, c_spl.hi, color=clr, alpha=0.18, lw=0, zorder=1)
            a.plot(c_spl.share_pct, c_spl.est, color=clr, lw=1.3, zorder=3)
            a.plot(c_lin.share_pct, c_lin.est, color=COL["neutral"], lw=0.9, ls=(0, (3, 2)), zorder=2)
            a.errorbar(dd.share_median_pct, dd.est, yerr=[dd.est - dd.lo, dd.hi - dd.est], fmt="o", ms=3.4,
                       mfc="white", mec="black", mew=0.8, ecolor="black", elinewidth=0.6, capsize=0, zorder=4)
            for kx in knots:
                a.plot(kx, 0.03, transform=a.get_xaxis_transform(), marker="^", ms=3.2, mfc=COL["neutral"], mec="none", zorder=5)
            a.axhline(0, color="#BBBBBB", lw=0.4, zorder=0)
            p_str = "P < 0.001" if t.p_nonlinear_wald_hc3 < 0.001 else f"P = {t.p_nonlinear_wald_hc3:.2f}"
            a.text(0.03, 0.96, f"Departure from linearity: {p_str}\nLinear: {t.linear_slope_per5:+.3f} SD per 5% of energy".replace("-", "\u2212"),
                   transform=a.transAxes, ha="left", va="top", fontsize=fs_t, color=COL["neutral"], linespacing=1.15)
            a.set_xlabel(f"{xlab}, % of energy", fontsize=fs_s)
            a.set_ylabel(f"{ylab} axis,\nadjusted mean (SD)", fontsize=fs_s)
            a.tick_params(labelsize=fs_t)
            a.margins(x=0.04)
            a.set_title(f"{samp_lab} (n = {int(t.n_model):,})", fontsize=fs_b, loc="left", pad=4)
            if i == 0:
                a.text(0.5 if j == 0 else 1.0, 1.22, f"{ylab} axis vs {xlab.lower()}", transform=a.transAxes,
                       ha="center" if j == 0 else "right", va="bottom", fontsize=fs_b, fontweight="bold", color=hdr_col)
            panel_letter(a, next(letters), case="upper", fontsize=10)

    hd = [
        Line2D([], [], marker="o", ls="", mfc="white", mec="black", mew=0.8, ms=3.4, label="Adjusted mean by tenth (95% CI)"),
        Line2D([], [], color="#777777", lw=1.3, label="Spline, 4 knots (95% band; triangles = knots)"),
        Line2D([], [], color=COL["neutral"], lw=0.9, ls=(0, (3, 2)), label="Linear model"),
    ]
    fig.legend(handles=hd, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3, frameon=False, fontsize=fs_t, handlelength=2.2, columnspacing=1.4)

    written = save_figure(fig, out, "sfig5_dose_response", bbox_inches=mpl.transforms.Bbox([[0, 0], [w_in, h_in]]))
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S5 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
