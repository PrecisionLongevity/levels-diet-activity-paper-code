"""Supplementary Figure S8: All 17 named dietary patterns on the Glycemic and Inflammatory vs Lipoprotein axes.

Cleanly imports `load_diet_map_data` and `draw_diet_map` from `figures/fig4_named_diets.py`
and draws both panels directly from `source_data/` with zero participant data.

Usage:
    python figures/sfig8_diet_maps_axes.py [--out-dir outputs/figures]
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

from dietpaper.paths import figure_output_dir
from dietpaper.style import COL, apply_figure_style, save_figure
from figures.fig4_named_diets import YLIM, draw_diet_map, load_diet_map_data


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    ctx = load_diet_map_data(all17=True)
    fam, n_infl = ctx["FAM"], ctx["n_infl"]

    labpos_g = {
        "Fiber density": (-0.215, -0.200, "right"), "Healthful plant-based (hPDI)": (-0.262, -0.103, "right"),
        "Mediterranean": (-0.045, -0.088, "left"), "Low-carb, healthy": (-0.262, -0.080, "right"),
        "DASH": (-0.262, -0.126, "right"), "AHEI-2010": (-0.040, -0.113, "left"),
        "Planetary health (PHDI)": (-0.050, -0.205, "left"), "Low-carb, plant": (-0.200, 0.030, "center"),
        "Plant-based (PDI)": (0.035, -0.205, "left"), "HEI-2020": (0.035, -0.082, "left"),
        "Low-carb, overall": (-0.200, 0.115, "right"), "Low-carb, animal": (-0.080, 0.272, "right"),
        "Unhealthful plant-based (uPDI)": (0.130, -0.058, "left"), "Ultra-processed share": (0.075, 0.045, "right"),
        "Hyperinsulinemia index (EDIH)": (0.030, 0.095, "right"), "Low-carb, unhealthy": (0.040, 0.207, "left"),
        "Inflammatory index (EDIP)": (0.170, 0.135, "left"),
    }
    exlab_g = {
        "animal in place of whole plant at equal energy": (0.100, 0.330, "right"),
        "animal in place of refined at equal energy": (-0.215, 0.232, "right"),
        "refined in place of whole plant at equal energy": (0.268, -0.152, "right"),
        "whole plant in place of refined at equal energy": (-0.418, -0.022, "left"),
    }
    labpos_i = {
        "Fiber density": (-0.280, -0.218, "right"), "Healthful plant-based (hPDI)": (-0.310, -0.108, "right"),
        "Mediterranean": (-0.320, -0.074, "right"), "Low-carb, healthy": (-0.300, -0.038, "right"),
        "DASH": (-0.300, -0.144, "right"), "AHEI-2010": (-0.290, -0.180, "right"),
        "Planetary health (PHDI)": (-0.145, -0.222, "center"), "Low-carb, plant": (-0.115, 0.082, "center"),
        "Plant-based (PDI)": (-0.015, -0.205, "left"), "HEI-2020": (0.030, -0.082, "left"),
        "Low-carb, overall": (-0.080, 0.122, "right"), "Low-carb, animal": (0.115, 0.248, "center"),
        "Unhealthful plant-based (uPDI)": (0.205, -0.065, "left"), "Ultra-processed share": (0.200, 0.032, "left"),
        "Hyperinsulinemia index (EDIH)": (0.225, 0.125, "left"), "Low-carb, unhealthy": (0.255, 0.192, "left"),
        "Inflammatory index (EDIP)": (0.255, 0.082, "left"),
    }
    exlab_i = {
        "animal in place of whole plant at equal energy": (0.315, 0.334, "center"),
        "animal in place of refined at equal energy": (-0.125, 0.242, "right"),
        "refined in place of whole plant at equal energy": (0.340, -0.150, "center"),
        "whole plant in place of refined at equal energy": (-0.485, 0.042, "left"),
    }

    apply_figure_style(sizes=(8, 7, 7))
    base, tick, let = 8, 7, 9
    w_in, h_in = 6.85, 7.55
    fig = plt.figure(figsize=(w_in, h_in))
    add = lambda x0, y0, w, h: fig.add_axes([x0 / w_in, y0 / h_in, w / w_in, h / h_in])

    # Panel A
    fig.text(0.05 / w_in, (h_in - 0.05) / h_in, "A", fontsize=let, fontweight="bold", ha="left", va="top")
    fig.text(0.25 / w_in, (h_in - 0.05) / h_in, "Glycemic vs Lipoprotein axes (n = 2,641): overall and animal low-carb split glucose from ApoB",
             fontsize=base, ha="left", va="top")
    ax_g = add(0.62, 4.18, 3.95, 3.00)
    draw_diet_map(ax_g, "Glycemic", labpos_g, exlab_g, (-0.425, 0.27), YLIM, ctx)

    ky = 6.95
    fig.text(4.80 / w_in, ky / h_in, "Key", fontsize=tick, fontweight="bold", ha="left", va="center")
    kk = [
        ("o", fam[0][1], fam[0][1], "Score: favorable on all 4 axes"),
        ("o", fam[1][1], fam[1][1], "Score: partial"),
        ("o", fam[2][1], fam[2][1], "Score: split (lipoprotein higher)"),
        ("o", fam[3][1], fam[3][1], "Score: unfavorable on 3\u20134 axes"),
        ("D", COL["neutral"], COL["neutral"], "Food exchange (color = added food)"),
        ("D", COL["anrf"], COL["anrf"], "Animal in place of refined"),
    ]
    ax_k = add(4.80, ky - 1.30, 1.95, 1.15)
    ax_k.set_xlim(0, 1)
    ax_k.set_ylim(len(kk) - 0.5, -0.5)
    ax_k.axis("off")
    for i, (m_, ec, fc, lab) in enumerate(kk):
        ax_k.plot(0.04, i, marker=m_, ms=4.6 if m_ == "D" else 5, mec=ec, mfc=fc, mew=1.0, ls="none")
        ax_k.text(0.11, i, lab, fontsize=tick, ha="left", va="center")
    fig.text(4.80 / w_in, 5.30 / h_in,
             "Groups as in Figure 4A\n(q < 0.05 rule on 4 axes).\nScores per SD of score;\nexchanges per SD of the\nenergy share of the food\nadded. 95% CIs.",
             fontsize=tick, ha="left", va="top", color=COL["neutral"], linespacing=1.15)

    # Panel B
    fig.text(0.05 / w_in, 3.62 / h_in, "B", fontsize=let, fontweight="bold", ha="left", va="top")
    fig.text(0.25 / w_in, 3.62 / h_in,
             f"Inflammatory (n = {n_infl}) vs Lipoprotein axes: plant-forward patterns lower inflammation, whereas\n"
             "animal in place of refined is neutral on inflammation (+0.03 SD) with wider subset CIs",
             fontsize=base, ha="left", va="top", linespacing=1.15)
    ax_i = add(0.62, 0.45, 3.95, 2.88)
    draw_diet_map(ax_i, "Inflammatory", labpos_i, exlab_i, (-0.50, 0.47), YLIM, ctx)
    fig.text(4.80 / w_in, 2.80 / h_in,
             f"Inflammatory subset:\nn = {n_infl} (hsCRP within 7 d\nof anchor draw; 2024\u20132025),\nyielding ~2.6\u00d7 wider\n"
             "horizontal 95% CIs than\nthe full cohort (n = 2,641).\n\n11 of 17 diet scores still\nmeet FDR q < 0.05 on the\nInflammatory axis.",
             fontsize=tick, ha="left", va="top", color=COL["neutral"], linespacing=1.18)

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "sfig8_diet_maps_axes")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S8 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
