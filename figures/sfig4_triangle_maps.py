"""Supplementary Figure S4: Ternary composition surfaces of the four cardiometabolic axes.

Draws observed covariate-adjusted triangular cell means (n >= 10) overlaid with linear
main-model contours directly from `source_data/sfig4_triangle_cells.csv` and
`source_data/sfig4_triangle_fit.csv` with zero participant-level data.

Usage:
    python figures/sfig4_triangle_maps.py [--out-dir outputs/figures]
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import textwrap

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Polygon
from matplotlib.path import Path as MplPath
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import COL, DOUBLE_COL_W, MM, apply_figure_style, panel_letter, save_figure

N_GRID = 8


def _xy(w, a):
    return a + w / 2.0, w * np.sqrt(3.0) / 2.0


def _cell_poly(fa: int, fw: int, fr: int):
    if fa + fw + fr == N_GRID - 1:
        verts = [(fa + 1, fw, fr), (fa, fw + 1, fr), (fa, fw, fr + 1)]
    else:
        verts = [(fa + 1, fw + 1, fr), (fa + 1, fw, fr + 1), (fa, fw + 1, fr + 1)]
    return [_xy(v[1] / N_GRID, v[0] / N_GRID) for v in verts]


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    cells = pd.read_csv(source_data_path("sfig4_triangle_cells.csv"))
    fit_df = pd.read_csv(source_data_path("sfig4_triangle_fit.csv")).set_index("axis")

    cells["fw"] = np.rint(cells.whole_plant_cell_lower_pct_of_3cat * N_GRID / 100.0).astype(int)
    cells["fa"] = np.rint(cells.animal_cell_lower_pct_of_3cat * N_GRID / 100.0).astype(int)
    cells["fr"] = np.rint(cells.refined_cell_lower_pct_of_3cat * N_GRID / 100.0).astype(int)

    apply_figure_style(sizes=(8, 7, 7))
    lim = 0.6
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    cmap = plt.get_cmap("RdBu_r")
    fig = plt.figure(figsize=(DOUBLE_COL_W, 150 * MM))
    pos = {
        "LIPO": [0.04, 0.55, 0.44, 0.38],
        "IR": [0.54, 0.55, 0.44, 0.38],
        "GLY": [0.04, 0.11, 0.44, 0.38],
        "INFL": [0.54, 0.11, 0.44, 0.38],
    }
    ttl = {
        "LIPO": "Lipoprotein axis is highest toward animal foods (n = 2,641)",
        "IR": "Insulin-triglyceride axis is lowest toward whole plant foods (n = 2,641)",
        "GLY": "Glycemic axis is highest toward refined or processed foods (n = 2,641)",
        "INFL": "Inflammatory axis is lowest toward whole plant foods (n = 393)",
    }

    for idx, ax_key in enumerate(("LIPO", "IR", "GLY", "INFL")):
        ax = fig.add_axes(pos[ax_key])
        ax.set_aspect("equal")
        ax.axis("off")
        grp = cells[cells.axis == ax_key]
        for rr in grp.itertuples():
            ax.add_patch(Polygon(
                _cell_poly(rr.fa, rr.fw, rr.fr), closed=True,
                facecolor=cmap(norm(np.clip(rr.observed_adjusted_mean_SD, -lim, lim))),
                edgecolor="white", lw=0.4, zorder=1,
            ))

        brf = float(fit_df.loc[ax_key, "b_refined_in_place_of_whole_plant"])
        ban = float(fit_df.loc[ax_key, "b_animal_in_place_of_whole_plant"])
        t3 = float(fit_df.loc[ax_key, "three_category_mean_pctE"])
        # Exact constant intercept C_0 = brf*mean(rf5) + ban*mean(an5) recovered from cell means
        c0 = float(np.average(brf * (grp.mean_refined_pctE / 5.0) + ban * (grp.mean_animal_pctE / 5.0) - grp.linear_model_mean_SD, weights=grp.n_people))

        gx = np.linspace(0, 1, 301)
        ww, aa = np.meshgrid(gx, gx)
        rr_grid = 1.0 - ww - aa
        z_surf = brf * (rr_grid * t3 / 5.0) + ban * (aa * t3 / 5.0) - c0
        z_surf[rr_grid < -1e-9] = np.nan
        x_, y_ = _xy(ww, aa)

        lev = [lv for lv in np.round(np.arange(-1.2, 1.21, 0.2), 1) if lv != 0]
        v_pts = np.array([pt for rr in grp.itertuples() for pt in _cell_poly(rr.fa, rr.fw, rr.fr)])
        h_pts = v_pts[ConvexHull(v_pts).vertices]
        hull = Polygon(h_pts, closed=True, facecolor="none", edgecolor="none", transform=ax.transData)
        ax.add_patch(hull)
        hp = MplPath(h_pts)
        cs = ax.contour(x_, y_, z_surf, levels=lev, colors="#333333", linewidths=0.5, linestyles=["--" if lv < 0 else "-" for lv in lev], zorder=3)
        cz = ax.contour(x_, y_, z_surf, levels=[0], colors="#333333", linewidths=1.0, zorder=3)
        clabels = ax.clabel(cs, levels=[lv for lv in lev if abs(lv) in (0.2, 0.4)], fmt=lambda v: f"{v:+.1f}", fontsize=7, inline=True, inline_spacing=1)
        for t_ in clabels:
            t_.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.6, alpha=0.85))
        for c_ in (cs, cz):
            c_.set_clip_path(hull)
        for t_ in clabels:
            if not hp.contains_point(t_.get_position(), radius=-0.03):
                t_.set_visible(False)

        for f in (0.25, 0.5, 0.75):
            for p0, p1 in [((f, 0), (f, 1 - f)), ((0, f), (1 - f, f))]:
                ax.plot(*zip(_xy(*p0), _xy(*p1)), color="#BBBBBB", lw=0.35, zorder=0)
            ax.plot(*zip(_xy(0, 1 - f), _xy(1 - f, 0)), color="#BBBBBB", lw=0.35, zorder=0)
        ax.add_patch(Polygon([_xy(0, 0), _xy(0, 1), _xy(1, 0)], closed=True, fill=False, edgecolor="#4D4D4D", lw=0.8, zorder=4))
        ax.text(0.5, np.sqrt(3.0) / 2.0 + 0.03, "Whole plant", ha="center", va="bottom", fontsize=7, color=COL["wp"])
        ax.text(-0.02, -0.05, "Refined or\nprocessed", ha="left", va="top", fontsize=7, color=COL["rf"])
        ax.text(1.02, -0.05, "Animal", ha="right", va="top", fontsize=7, color=COL["an"])
        ax.set_xlim(-0.08, 1.08)
        ax.set_ylim(-0.17, np.sqrt(3.0) / 2.0 + 0.10)
        panel_letter(ax, "ABCD"[idx], dx=0.0, dy=1.0, case="upper", fontsize=10)
        ax.text(0.06, 1.0, textwrap.fill(ttl[ax_key], 44), transform=ax.transAxes, ha="left", va="bottom", fontsize=8, color=COL[ax_key])

    cax = fig.add_axes([0.30, 0.06, 0.40, 0.014])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", extend="both")
    cb.set_label("Adjusted axis value, SD difference from cohort mean", fontsize=7)
    cb.set_ticks([-0.6, -0.3, 0, 0.3, 0.6])
    cb.ax.tick_params(labelsize=7)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for ax in fig.axes:
        kept = []
        for t_ in [t for t in ax.texts if t.get_visible() and t.get_text().startswith(("+", "-", "\u2212")) and len(t.get_text()) <= 5]:
            bb = t_.get_window_extent(renderer).expanded(1.15, 1.3)
            if any(bb.overlaps(k) for k in kept):
                t_.set_visible(False)
            else:
                kept.append(bb)

    written = save_figure(fig, out, "sfig4_triangle_maps")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Supplementary Figure S4 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
