"""Figure 2: Individual food groups across lipoprotein, insulin-triglyceride, and acute post-meal glucose profiles.

Draws both panels directly from `source_data/fig2_food_group_map.csv` and
`source_data/fig2_food_group_stats.csv` with zero participant-level data:
  A. Habitual Lipoprotein vs Insulin-triglyceride axis associations across all 29 food groups.
  B. Acute 2-hour post-meal glucose rise vs habitual fasting insulin association.

Usage:
    python figures/fig2_food_group_map.py [--out-dir outputs/figures]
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
import matplotlib.patheffects as pe_fx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import CAT_COL, COL, MM, apply_figure_style, panel_letter, save_figure

TXT_COL = {"Whole plant": "#006B4E", "Animal": "#A34500", "Refined or processed": "#8E3F6E", "Other": "#5A5A5A"}
SCALE, FLOOR = 7.0, 6.0
HALO = [pe_fx.withStroke(linewidth=1.6, foreground="white")]


def msize(sh):
    return np.maximum(SCALE * sh, FLOOR)


def scatter_groups(ax, x, y, xlo=None, xhi=None, ylo=None, yhi=None, shares=None, cats=None, ci_alpha=0.55, ci_lw=0.6, size=True):
    for g in x.index:
        c = CAT_COL[cats[g]]
        hollow = shares[g] < 2
        al = ci_alpha * 0.42 if hollow else ci_alpha
        lw_ = ci_lw * 0.8 if hollow else ci_lw
        if ylo is not None:
            ax.plot([x[g], x[g]], [ylo[g], yhi[g]], color=c, lw=lw_, alpha=al, zorder=1, solid_capstyle="butt")
        if xlo is not None:
            ax.plot([xlo[g], xhi[g]], [y[g], y[g]], color=c, lw=lw_, alpha=al, zorder=1, solid_capstyle="butt")
    for g in x.index:
        c = CAT_COL[cats[g]]
        s = msize(shares[g]) if size else 12
        hollow = shares[g] < 2
        ax.scatter(x[g], y[g], s=s, facecolor="white" if hollow else c, edgecolor=c,
                   linewidth=0.9 if hollow else 0.4, zorder=3 if hollow else 2)


def zero_lines(ax, x=True, y=True):
    if x:
        ax.axvline(0, color="#BDBDBD", lw=0.5, zorder=0)
    if y:
        ax.axhline(0, color="#BDBDBD", lw=0.5, zorder=0)


def _seg_cross(a, b, c, d):
    def ccw(p, q, r):
        return (r[1] - p[1]) * (q[0] - p[0]) > (q[1] - p[1]) * (r[0] - p[0])
    return ccw(a, c, d) != ccw(b, c, d) and ccw(a, b, c) != ccw(a, b, d)


def _bb_dist(bb, p):
    dx = max(bb.x0 - p[0], 0, p[0] - bb.x1)
    dy = max(bb.y0 - p[1], 0, p[1] - bb.y1)
    return np.hypot(dx, dy)


def place_labels(ax, fig, x, y, labels, colors, shares, fs=7, order=None, fixed=None, avoid=(), size=True,
                 passes=8, dists=(3, 7, 11, 16, 22, 30, 40, 52)):
    fixed = fixed or {}
    r = fig.canvas.get_renderer()
    k72 = fig.dpi / 72
    order = order or list(labels.keys())
    pts = {g: np.asarray(ax.transData.transform((x[g], y[g]))) for g in x.index}
    rad = {g: (np.sqrt(msize(shares[g]) / np.pi) if size else 2.0) * k72 for g in x.index}
    axbb = ax.get_window_extent(r)
    fixed_bbs = [a.get_window_extent(r) for a in avoid]
    dirs = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, 1), (1, -1), (-1, -1),
            (1, 0.5), (-1, 0.5), (1, -0.5), (-1, -0.5), (0.4, 1), (-0.4, 1), (0.4, -1), (-0.4, -1)]
    cands = {}
    for g in order:
        cl = [fixed[g]] if g in fixed else [(dx * d, dy * d) for d in dists for dx, dy in dirs]
        out = []
        for ox, oy in cl:
            ha = "left" if ox > 0 else ("right" if ox < 0 else "center")
            va = "bottom" if oy > 0 else ("top" if oy < 0 else "center")
            t = ax.annotate(labels[g], (x[g], y[g]), xytext=(ox, oy), textcoords="offset points", ha=ha, va=va, fontsize=fs, path_effects=HALO)
            bb = t.get_window_extent(r).expanded(1.06, 1.15)
            t.remove()
            far = np.hypot(ox, oy) > 6
            p1 = np.array([min(max(pts[g][0], bb.x0), bb.x1), min(max(pts[g][1], bb.y0), bb.y1)])
            inside = axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1 and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1
            base = np.hypot(ox, oy) * 0.03 + (0 if inside else 1000)
            for h, ph in pts.items():
                rr = rad[h] + 1.2 * k72
                if _bb_dist(bb, ph) < rr:
                    base += 40 if h == g else 18
                if far and h != g:
                    seg = pts[g][:, None] + np.linspace(0.15, 1, 30) * (p1 - pts[g])[:, None]
                    if np.min(np.hypot(*(seg - ph[:, None]))) < rad[h] + 1:
                        base += 15
            own = _bb_dist(bb, pts[g]) + rad[g]
            if any(_bb_dist(bb, ph) < own - 0.5 * k72 for h, ph in pts.items() if h != g):
                base += 25 if np.hypot(ox, oy) < 14 else 4
            base += 60 * sum(bb.overlaps(f_) for f_ in fixed_bbs)
            rel = ((p1[0] - bb.x0) / max(bb.width, 1e-9), (p1[1] - bb.y0) / max(bb.height, 1e-9))
            out.append(dict(ox=ox, oy=oy, ha=ha, va=va, bb=bb, far=far, p0=pts[g], p1=p1, base=base, rel=rel))
        cands[g] = out

    def pair_cost(c, d):
        cost = 60 * c["bb"].overlaps(d["bb"])
        if c["far"]:
            cost += 25 * any(d["bb"].contains(*(c["p0"] + t * (c["p1"] - c["p0"]))) for t in np.linspace(0.1, 1, 20))
        if d["far"]:
            cost += 25 * any(c["bb"].contains(*(d["p0"] + t * (d["p1"] - d["p0"]))) for t in np.linspace(0.1, 1, 20))
        if c["far"] and d["far"] and _seg_cross(c["p0"], c["p1"], d["p0"], d["p1"]):
            cost += 70
        return cost

    choice = {}
    for _ in range(passes + 1):
        for g in order:
            others = [cands[h][choice[h]] for h in order if h != g and h in choice]
            costs = [c["base"] + sum(pair_cost(c, d) for d in others) for c in cands[g]]
            choice[g] = int(np.argmin(costs))
    for g in order:
        c = cands[g][choice[g]]
        ax.annotate(labels[g], (x[g], y[g]), xytext=(c["ox"], c["oy"]), textcoords="offset points", ha=c["ha"],
                    va=c["va"], fontsize=fs, color=colors[g], path_effects=HALO, zorder=6,
                    arrowprops=dict(arrowstyle="-", lw=0.4, color="#8C8C8C", shrinkA=0, shrinkB=rad[g] / k72 + 0.5, relpos=c["rel"]) if c["far"] else None)


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    R = pd.read_csv(source_data_path("fig2_food_group_map.csv"))
    STATS = pd.read_csv(source_data_path("fig2_food_group_stats.csv"))

    meta = R.drop_duplicates("group").set_index("group")
    groups = list(meta.index)
    share = meta["share_S_mean_pct"]
    cats = meta["category"]
    glu = meta[["glucose_response_pct", "glucose_lo", "glucose_hi"]]

    def wide(outcome: str, col: str) -> pd.Series:
        return R[R.outcome == outcome].set_index("group")[col]

    apply_figure_style(sizes=(8, 7, 7))
    fig = plt.figure(figsize=(174 * MM, 174 * MM))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.22, 1.0], left=0.095, right=0.980, bottom=0.075, top=0.955, hspace=0.32)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])

    display = {
        "coffee, tea & unsweetened drinks": "coffee, tea &\nunsweetened drinks",
        "condiments, sauces & seasonings": "condiments &\nsauces",
        "potatoes": "potatoes & fries",
        "starchy vegetables": "sweet potato, corn & squash",
    }

    # Panel A
    xa, ya = wide("Insulin-TG axis", "est"), wide("Lipoprotein axis", "est")
    zero_lines(ax_a)
    scatter_groups(ax_a, xa, ya, wide("Insulin-TG axis", "lo"), wide("Insulin-TG axis", "hi"),
                   wide("Lipoprotein axis", "lo"), wide("Lipoprotein axis", "hi"), share, cats, ci_alpha=0.45, ci_lw=0.5)
    ax_a.set_xlim(-0.70, 0.62)
    ax_a.set_ylim(-0.64, 0.42)
    ax_a.set_xlabel("Insulin-triglyceride axis (SD per 5% of energy)", color=COL["IR"])
    ax_a.set_ylabel("Lipoprotein axis (SD per 5% of energy)", color=COL["LIPO"])
    ax_a.set_title("Food categories occupy distinct regions of lipoprotein and insulin-triglyceride risk", loc="left")

    hc = [Line2D([], [], marker="o", ls="", ms=4.5, mfc=CAT_COL[c], mec=CAT_COL[c], label=c)
          for c in ("Whole plant", "Animal", "Refined or processed", "Other")]
    leg1 = ax_a.legend(handles=hc, loc="upper left", fontsize=7, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.25, frameon=False)
    ax_a.add_artist(leg1)
    hs = [ax_a.scatter([], [], s=msize(v), facecolor=COL["neutral"], edgecolor=COL["neutral"], label=f"{v}%") for v in (2, 5, 10)]
    hs.append(ax_a.scatter([], [], s=msize(1), facecolor="white", edgecolor=COL["neutral"], linewidth=0.9, label="<2% (hollow)"))
    ax_a.legend(handles=hs, loc="upper right", fontsize=7, title="Mean energy share", title_fontsize=7,
                handletextpad=0.1, borderaxespad=0.2, labelspacing=0.3, frameon=False, ncol=2, columnspacing=0.6)
    cue_lo = ax_a.text(0.01, 0.015, "Lower lipid & insulin burden", transform=ax_a.transAxes, ha="left", va="bottom", fontsize=7, style="italic", color="#6E6E6E")
    cue_hi = ax_a.text(0.99, 0.015, "Higher = less favorable profile", transform=ax_a.transAxes, ha="right", va="bottom", fontsize=7, style="italic", color="#6E6E6E")
    leg2 = ax_a.get_legend()
    place_labels(ax_a, fig, xa, ya, {g: display.get(g, g) for g in groups}, {g: TXT_COL[cats[g]] for g in groups}, share,
                 order=list(share.sort_values(ascending=False).index),
                 fixed={"cream & butter": (6, 0), "processed meat": (6, 0), "red meat": (-6, 18), "eggs": (-8, 12)},
                 avoid=(leg1, leg2, cue_hi, cue_lo))

    # Panel B
    xb = glu.glucose_response_pct
    yb = wide("Fasting insulin", "est")
    zero_lines(ax_b)
    scatter_groups(ax_b, xb, yb, glu.glucose_lo, glu.glucose_hi, wide("Fasting insulin", "lo"),
                   wide("Fasting insulin", "hi"), share, cats, ci_alpha=0.45, ci_lw=0.5)
    rho_row = STATS.loc[STATS.statistic.str.startswith("Panel B")].iloc[0]
    txt_b = ax_b.text(0.015, 0.965, f"Spearman \u03c1 = {rho_row.value:.2f} (P = {rho_row.p:.2f} across 29 groups)",
                      transform=ax_b.transAxes, ha="left", va="top", fontsize=7, color=COL["neutral"], path_effects=HALO)
    ax_b.set_xlabel("Acute 2-h post-meal glucose response, within-person (%)")
    ax_b.set_ylabel("Fasting insulin (% per 5% of energy)", color=COL["IR"])
    ax_b.set_title("Whole grains and fruit raise post-meal glucose without tracking higher fasting insulin", loc="left")
    ax_b.set_xlim(-28, 55)
    ax_b.set_ylim(-35, 47)
    lab_b = [
        "potatoes", "sugary drinks", "savory snacks", "refined grains", "mixed dishes", "sweets & added sugars",
        "processed meat", "red meat", "eggs", "fish & seafood", "nuts & seeds", "vegetables",
        "avocado & olives", "legumes", "fruit", "whole grains", "starchy vegetables",
    ]
    place_labels(ax_b, fig, xb.loc[lab_b], yb.loc[lab_b], {g: display.get(g, g) for g in lab_b}, {g: TXT_COL[cats[g]] for g in lab_b},
                 share.loc[lab_b], order=lab_b,
                 fixed={"sugary drinks": (-8, 6), "savory snacks": (-8, -8), "refined grains": (7, -2),
                        "potatoes": (6, 4), "whole grains": (6, -2), "fruit": (6, 2), "legumes": (5, -6)},
                 avoid=(txt_b,))

    for ax_, l_ in [(ax_a, "A"), (ax_b, "B")]:
        panel_letter(ax_, l_, case="upper", fontsize=10, dx=-0.085, dy=1.035)

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "fig2_food_group_map")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 2 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
