"""Figure 4: Twelve standardized dietary pattern scores and equal-energy food exchanges on the same cardiometabolic axes.

Draws all three panels directly from `source_data/common_scale_estimates.csv`,
`source_data/diet_scores_markers_axes.csv`, and `source_data/diet_score_axis_summary.csv`
with zero participant-level data:
  A. Standardized associations across all 4 axes for the 12 completely reconstructed diet scores.
  B. Joint Insulin-triglyceride x Lipoprotein map comparing the 12 scores against the 3 equal-energy food exchanges.
  C. In-sample incremental R^2 comparing the primary food-share substitution model (4 terms) vs the single strongest score.

Also exposes `load_diet_map_data()` and `draw_diet_map()` for clean reuse by `sfig8_diet_maps_axes.py`.

Usage:
    python figures/fig4_named_diets.py [--out-dir outputs/figures]
"""
from __future__ import annotations

import argparse
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib as mpl
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import AX_COL, COL, apply_figure_style, save_figure

AXES = ["Lipoprotein", "Insulin-triglyceride", "Glycemic", "Inflammatory"]
AXN = {
    "Lipoprotein axis": "Lipoprotein",
    "Insulin-triglyceride axis": "Insulin-triglyceride",
    "Glycemic axis": "Glycemic",
    "Inflammatory axis": "Inflammatory",
}
LABEL = {
    "Fiber density": "Fiber density",
    "Healthful plant-based (hPDI)": "Healthful plant-based (hPDI)",
    "Mediterranean": "Mediterranean (aMED)",
    "Low-carb, healthy": "Healthy low-carb",
    "DASH": "DASH\u2020",
    "AHEI-2010": "AHEI-2010\u2020",
    "Planetary health (PHDI)": "Planetary health (PHDI)",
    "Low-carb, plant": "Plant-based low-carb",
    "Plant-based (PDI)": "Plant-based (PDI)",
    "HEI-2020": "HEI-2020\u2020",
    "Low-carb, overall": "Overall low-carb",
    "Low-carb, animal": "Animal-based low-carb",
    "Unhealthful plant-based (uPDI)": "Unhealthful plant-based (uPDI)",
    "Ultra-processed share": "Ultra-processed energy share",
    "Hyperinsulinemia index (EDIH)": "Hyperinsulinemia index (EDIH)",
    "Low-carb, unhealthy": "Unhealthy low-carb",
    "Inflammatory index (EDIP)": "Inflammatory index (EDIP)",
}
SHORT = {
    "Fiber density": "Fiber density",
    "Healthful plant-based (hPDI)": "hPDI",
    "Mediterranean": "aMED",
    "Low-carb, healthy": "Healthy low-carb",
    "DASH": "DASH\u2020",
    "AHEI-2010": "AHEI-2010\u2020",
    "Planetary health (PHDI)": "PHDI",
    "Low-carb, plant": "Plant-based low-carb",
    "Plant-based (PDI)": "PDI",
    "HEI-2020": "HEI-2020\u2020",
    "Low-carb, overall": "Overall low-carb",
    "Low-carb, animal": "Animal-based\nlow-carb",
    "Unhealthful plant-based (uPDI)": "uPDI",
    "Ultra-processed share": "Ultra-processed\nshare",
    "Hyperinsulinemia index (EDIH)": "EDIH",
    "Low-carb, unhealthy": "Unhealthy\nlow-carb",
    "Inflammatory index (EDIP)": "EDIP",
}
EXCH = {
    "animal in place of whole plant at equal energy": ("Animal in place of whole plant", COL["an"], False),
    "animal in place of refined at equal energy": ("Animal in place of refined", COL["anrf"], False),
    "refined in place of whole plant at equal energy": ("Refined in place of whole plant", COL["rf"], False),
    "whole plant in place of refined at equal energy": ("Whole plant in place of refined", COL["wp"], False),
}
FAM_ALL17 = [
    ("Favorable on all 4 axes", "#2166AC", ["Fiber density", "Healthful plant-based (hPDI)", "Mediterranean", "Low-carb, healthy", "DASH", "AHEI-2010", "Planetary health (PHDI)"]),
    ("Partial: favorable on 1\u20132, none unfavorable", "#4393C3", ["Low-carb, plant", "Plant-based (PDI)", "HEI-2020"]),
    ("Split: lipoprotein higher", "#333333", ["Low-carb, overall", "Low-carb, animal"]),
    ("Unfavorable on 3\u20134 axes", "#B2182B", ["Unhealthful plant-based (uPDI)", "Ultra-processed share", "Hyperinsulinemia index (EDIH)", "Low-carb, unhealthy", "Inflammatory index (EDIP)"]),
]
FAM_CORE12 = [
    ("Favorable on all 4 axes", "#2166AC", ["Fiber density", "Healthful plant-based (hPDI)", "Mediterranean", "Low-carb, healthy"]),
    ("Favorable on 2 axes, none unfavorable", "#4393C3", ["Low-carb, plant", "Plant-based (PDI)"]),
    ("Split: lipoprotein higher", "#333333", ["Low-carb, overall", "Low-carb, animal"]),
    ("Unfavorable on 3\u20134 axes", "#B2182B", ["Unhealthful plant-based (uPDI)", "Hyperinsulinemia index (EDIH)", "Low-carb, unhealthy", "Inflammatory index (EDIP)"]),
]
YLIM = (-0.25, 0.36)


def _f2(v: float) -> str:
    s = str(Decimal(str(v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
    return ("0.00" if s == "-0.00" else s).replace("-", "\u2212")


def load_diet_map_data(*, all17: bool = False) -> dict:
    """Load standardized diet-score and food-exchange coordinates from `source_data/`."""
    cs = pd.read_csv(source_data_path("common_scale_estimates.csv"))
    m_df = pd.read_csv(source_data_path("diet_scores_markers_axes.csv"))
    a_df = pd.read_csv(source_data_path("diet_score_axis_summary.csv"))

    ca = cs[cs.outcome.isin(AXN)].copy()
    ca["axis"] = ca.outcome.map(AXN)
    sc = ca[ca.exposure_type == "diet score"].rename(
        columns={"exposure": "score", "est_per_SD": "est", "lo_per_SD": "lo", "hi_per_SD": "hi", "q_locked": "q"}
    )
    ex = ca[ca.exposure_type == "food exchange"].copy()
    n_infl = int(sc.loc[sc.axis == "Inflammatory", "n"].iloc[0])

    est, lo, hi, q = [sc.pivot(index="score", columns="axis", values=v) for v in ("est", "lo", "hi", "q")]
    exe, exl, exh = [ex.pivot(index="exposure", columns="axis", values=v) for v in ("est_per_SD", "lo_per_SD", "hi_per_SD")]
    chk = sc.assign(b=(sc.q < 0.05) & (sc.est < 0), w=(sc.q < 0.05) & (sc.est > 0)).groupby("score")[["b", "w"]].sum()
    a_df = a_df.sort_values(["n_axes_better", "sum_sd"], ascending=[False, True]).reset_index(drop=True)

    fam = FAM_ALL17 if all17 else FAM_CORE12
    core12_set = {s for *_, ss in FAM_CORE12 for s in ss}
    order = [s for s in a_df.score if (all17 or s in core12_set)]
    fam_col = {s: c for _, c, ss in fam for s in ss}
    return dict(M=m_df, EST=est, LO=lo, HI=hi, Q=q, EXE=exe, EXL=exl, EXH=exh, chk=chk,
                FAM=fam, FAMC=fam_col, order=order, core12_set=core12_set, n_infl=n_infl)


def draw_diet_map(ax, xa: str, labpos: dict, exlab: dict, xlim: tuple[float, float], ylim: tuple[float, float], ctx: dict) -> None:
    """Draw diet scores (circles) and equal-energy food exchanges (diamonds) on an axis plane."""
    est, lo, hi = ctx["EST"], ctx["LO"], ctx["HI"]
    exe, exl, exh = ctx["EXE"], ctx["EXL"], ctx["EXH"]
    order, fam_col, n_infl = ctx["order"], ctx["FAMC"], ctx["n_infl"]

    ax.axhline(0, color="#BDBDBD", lw=0.6, zorder=0)
    ax.axvline(0, color="#BDBDBD", lw=0.6, zorder=0)
    for e, (lab, clr, hollow) in EXCH.items():
        x, y_ = exe.loc[e, xa], exe.loc[e, "Lipoprotein"]
        lsx = (0, (2.5, 1.2)) if hollow else "-"
        ax.plot([exl.loc[e, xa], exh.loc[e, xa]], [y_, y_], color=clr, lw=0.8, ls=lsx, zorder=2)
        ax.plot([x, x], [exl.loc[e, "Lipoprotein"], exh.loc[e, "Lipoprotein"]], color=clr, lw=0.8, ls=lsx, zorder=2)
        ax.plot(x, y_, marker="D", ms=5.2, mec=clr, mew=1.0, mfc="white" if hollow else clr, ls="none", zorder=4)
        tx, ty, ha = exlab[e]
        ax.annotate(lab.replace(" in place of", "\nin place of"), xy=(x, y_), xytext=(tx, ty), textcoords="data",
                    fontsize=7, color=clr, ha=ha, va="center", fontweight="bold", zorder=5, linespacing=1.0,
                    annotation_clip=False, arrowprops=dict(arrowstyle="-", color=clr, lw=0.5, shrinkA=1.5, shrinkB=3.5))
    for s in order:
        x, y_ = est.loc[s, xa], est.loc[s, "Lipoprotein"]
        clr = fam_col[s]
        ax.plot([lo.loc[s, xa], hi.loc[s, xa]], [y_, y_], color=clr, lw=0.5, alpha=0.55, zorder=2)
        ax.plot([x, x], [lo.loc[s, "Lipoprotein"], hi.loc[s, "Lipoprotein"]], color=clr, lw=0.5, alpha=0.55, zorder=2)
        ax.plot(x, y_, marker="o", ms=4.2, mec="white", mew=0.5, mfc=clr, ls="none", zorder=3)
        tx, ty, ha = labpos[s]
        ax.annotate(SHORT[s], xy=(x, y_), xytext=(tx, ty), textcoords="data", fontsize=7, color=clr, ha=ha,
                    va="center", zorder=5, annotation_clip=False, clip_on=False,
                    arrowprops=dict(arrowstyle="-", color=clr, lw=0.45, shrinkA=1.5, shrinkB=2.5, alpha=0.8))

    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    xl = {"Insulin-triglyceride": "Insulin-triglyceride axis", "Glycemic": "Glycemic axis", "Inflammatory": f"Inflammatory axis (n = {n_infl})"}[xa]
    ax.set_xlabel(f"{xl}, SD per SD (95% CI)", fontsize=8, color=AX_COL[xa])
    ax.set_ylabel("Lipoprotein axis, SD per SD (95% CI)", fontsize=8, color=AX_COL["Lipoprotein"])
    tk = [-0.2, -0.1, 0, 0.1, 0.2, 0.3]
    ax.set_xticks([t for t in tk if xlim[0] <= t <= xlim[1]])
    ax.set_yticks([t for t in tk if ylim[0] <= t <= ylim[1]])
    ax.set_xticklabels([f"{t:g}".replace("-", "\u2212") for t in ax.get_xticks()])
    ax.set_yticklabels([f"{t:g}".replace("-", "\u2212") for t in ax.get_yticks()])
    ax.text(xlim[0] + 0.008, ylim[0] + 0.008, "Lower on both axes", fontsize=7, color=COL["neutral"], style="italic", ha="left", va="bottom")


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    ctx = load_diet_map_data(all17=False)
    est, q_df, chk = ctx["EST"], ctx["Q"], ctx["chk"]
    fam, order, core12_set, n_infl = ctx["FAM"], ctx["order"], ctx["core12_set"], ctx["n_infl"]
    mk = ctx["M"][~ctx["M"].outcome.str.startswith("Axis")]

    c_rows = []
    for m_, ax_ in [("ApoB", "Lipoprotein"), ("Fasting insulin", "Insulin-triglyceride"), ("CGM mean glucose", "Glycemic"), ("hsCRP", "Inflammatory")]:
        sh = mk[(mk.zcol == "shares") & (mk.outcome == m_)].iloc[0]
        sc_ = mk[(mk.score.isin(core12_set)) & (mk.outcome == m_)]
        b = sc_.loc[sc_.dR2.idxmax()]
        c_rows.append(dict(marker=m_, axis=ax_, shares=sh.dR2, best=b.dR2, best_score=b.score, n=int(sh.n)))
    c_df = pd.DataFrame(c_rows)

    apply_figure_style(sizes=(8, 7, 7))
    base, tick, let = 8, 7, 9
    w_in, h_in = 6.85, 7.75
    fig = plt.figure(figsize=(w_in, h_in))
    add = lambda x0, y0, w, h: fig.add_axes([x0 / w_in, y0 / h_in, w / w_in, h / h_in])

    def head_(x, y, letter_ch, title):
        fig.text(x / w_in, y / h_in, letter_ch, fontsize=let, fontweight="bold", ha="left", va="top")
        fig.text((x + 0.2) / w_in, y / h_in, title, fontsize=base, ha="left", va="top", linespacing=1.15)

    cmap = plt.get_cmap("RdBu_r")
    norm = mpl.colors.Normalize(-0.25, 0.25)
    blue, red = cmap(0.12), cmap(0.88)
    tcol = lambda fc: "white" if np.dot(mpl.colors.to_rgb(fc), [0.299, 0.587, 0.114]) < 0.5 else "black"

    # Panel A
    ypos, y, fam_rows = [], -0.5, []
    for fname, fcol, ss in fam:
        y += 1.0
        fam_rows.append((fname, fcol, y - 0.62, y, y + len(ss) - 1))
        for s in ss:
            ypos.append(y)
            y += 1
    ymax = ypos[-1] + 0.5
    rh, cw, xa = 0.175, 0.64, 1.92
    h_a = (ymax + 0.5) * rh
    y_a0 = h_in - 0.66 - h_a
    head_(0.05, h_in - 0.05, "A", "Twelve complete food-log diet indices across the 4 cardiometabolic axes")
    ax_a = add(xa, y_a0, 4 * cw, h_a)
    ax_a.set_xlim(-0.5, 3.5)
    ax_a.set_ylim(ymax, -0.5)
    for i, s in enumerate(order):
        for j, a_ in enumerate(AXES):
            e, qv = est.loc[s, a_], q_df.loc[s, a_]
            sig = qv < 0.05
            fc = cmap(norm(e)) if sig else "white"
            ax_a.add_patch(Rectangle((j - 0.46, ypos[i] - 0.44), 0.92, 0.88, facecolor=fc, edgecolor="none" if sig else "#BDBDBD", lw=0.5))
            ax_a.text(j, ypos[i], _f2(e), ha="center", va="center", fontsize=tick, color=tcol(fc) if sig else "#737373")
    ax_a.set_yticks(ypos)
    ax_a.set_yticklabels([LABEL[s] for s in order], fontsize=tick)
    ax_a.set_xticks([])
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.tick_params(axis="y", length=0, pad=3)
    ax_head = {"Lipoprotein": "Lipo-\nprotein", "Insulin-triglyceride": "Insulin-\ntriglyceride", "Glycemic": "Glycemic", "Inflammatory": f"Inflam-\nmatory\n(n = {n_infl})"}
    for j, a_ in enumerate(AXES):
        ax_a.text(j, -0.8, ax_head[a_], ha="center", va="bottom", fontsize=tick, color=AX_COL[a_], fontweight="bold", clip_on=False, linespacing=1.0)
    bt = mpl.transforms.blended_transform_factory(fig.transFigure, ax_a.transData)
    for fname, fcol, yh, y0_, y1_ in fam_rows:
        fig.text(0.20 / w_in, yh, fname, transform=bt, ha="left", va="center", fontsize=tick, style="italic", color=fcol)
        for xs, ys in [([0.12, 0.12], [y0_ - 0.4, y1_ + 0.4]), ([0.12, 0.17], [y0_ - 0.4] * 2), ([0.12, 0.17], [y1_ + 0.4] * 2)]:
            fig.add_artist(Line2D(np.array(xs) / w_in, ys, transform=bt, color=fcol, lw=0.8))

    xm = xa + 4 * cw + 0.10
    ax_m = add(xm, y_a0, 0.62, h_a)
    ax_m.set_xlim(-4.6, 4.6)
    ax_m.set_ylim(ymax, -0.5)
    for i, s in enumerate(order):
        b_, w_ = chk.loc[s, "b"], chk.loc[s, "w"]
        if b_:
            ax_m.barh(ypos[i], -b_, height=0.55, color=blue, lw=0)
        if w_:
            ax_m.barh(ypos[i], w_, height=0.55, color=red, lw=0)
    ax_m.axvline(0, color=COL["neutral"], lw=0.5)
    ax_m.set_xticks([-4, 0, 4])
    ax_m.set_xticklabels(["4", "0", "4"], fontsize=tick)
    ax_m.set_yticks([])
    for sp in ("left", "right", "top"):
        ax_m.spines[sp].set_visible(False)
    ax_m.spines["bottom"].set_linewidth(0.5)
    ax_m.text(-0.4, -0.8, "Better", ha="right", va="bottom", fontsize=tick, color=blue)
    ax_m.text(0.4, -0.8, "Worse", ha="left", va="bottom", fontsize=tick, color=red)
    ax_m.set_xlabel("Axes, q < 0.05", fontsize=tick, labelpad=1.5)

    cax = add(xm + 0.95, y_a0 + 0.35, 0.09, max(1.2, h_a - 0.85))
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm, cmap), cax=cax, orientation="vertical", ticks=[-0.2, -0.1, 0, 0.1, 0.2])
    cb.ax.tick_params(labelsize=tick, length=2, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.ax.set_yticklabels(["\u22120.2", "\u22120.1", "0", "0.1", "0.2"])
    cb.set_label("SD of marker axis per SD of score\n(filled, q < 0.05; open, q \u2265 0.05)", fontsize=tick, labelpad=3)
    cax.text(0.5, 1.03, "Higher", transform=cax.transAxes, ha="center", va="bottom", fontsize=tick, color=red)
    cax.text(0.5, -0.03, "Lower", transform=cax.transAxes, ha="center", va="top", fontsize=tick, color=blue)

    # Panel B
    labpos_ir = {
        "Fiber density": (-0.215, -0.205, "right"), "Healthful plant-based (hPDI)": (-0.270, -0.106, "right"),
        "Mediterranean": (-0.088, -0.068, "left"), "Low-carb, healthy": (-0.270, -0.070, "right"),
        "Low-carb, plant": (-0.180, 0.035, "center"), "Plant-based (PDI)": (0.004, -0.172, "left"),
        "Low-carb, overall": (-0.140, 0.110, "right"), "Low-carb, animal": (0.008, 0.243, "left"),
        "Unhealthful plant-based (uPDI)": (0.132, -0.092, "center"), "Hyperinsulinemia index (EDIH)": (0.030, 0.095, "right"),
        "Low-carb, unhealthy": (0.205, 0.205, "left"), "Inflammatory index (EDIP)": (0.170, 0.135, "left"),
    }
    exlab_ir = {
        "animal in place of whole plant at equal energy": (0.140, 0.330, "right"),
        "animal in place of refined at equal energy": (-0.150, 0.235, "right"),
        "refined in place of whole plant at equal energy": (0.265, -0.140, "right"),
        "whole plant in place of refined at equal energy": (-0.418, -0.015, "left"),
    }
    head_(0.05, 3.98, "B", "Healthy-pattern scores lie near whole plant in place of refined;\noverall and animal-based low-carb, near animal in place of refined")
    ax_b = add(0.62, 0.45, 3.95, 3.10)
    draw_diet_map(ax_b, "Insulin-triglyceride", labpos_ir, exlab_ir, (-0.425, 0.27), YLIM, ctx)

    # Panel C
    head_(4.80, 3.98, "C", "In-sample incremental R\u00b2:\nprimary substitution model\nvs. best single diet score")
    ax_c = add(5.55, 1.85, 1.22, 1.20)
    yc = np.arange(len(c_df))[::-1].astype(float) * 1.4
    ctick = {"ApoB": "ApoB", "Fasting insulin": "Fasting\ninsulin", "CGM mean glucose": "CGM mean\nglucose", "hsCRP": "hsCRP"}
    for i, r in c_df.iterrows():
        clr = AX_COL[r.axis]
        ax_c.plot([r.best, r.shares], [yc[i]] * 2, color=clr, lw=1.0, zorder=1)
        ax_c.plot(r.shares, yc[i], "o", ms=4.2, mfc=clr, mec=clr, zorder=2)
        ax_c.plot(r.best, yc[i], "o", ms=7.0, mfc="none", mec=clr, mew=1.0, zorder=3)
        ax_c.text(0, yc[i] + 0.50, SHORT[r.best_score].replace("\u2020", "").replace("\n", " "), fontsize=tick, color=COL["neutral"], ha="left", va="center")
    ax_c.set_xlim(0, 10.5)
    ax_c.set_ylim(-0.45, yc.max() + 0.75)
    ax_c.set_yticks(yc)
    ax_c.set_yticklabels([ctick[m] for m in c_df.marker], fontsize=tick, linespacing=1.0)
    for t, a_ in zip(ax_c.get_yticklabels(), c_df.axis):
        t.set_color(AX_COL[a_])
        t.set_fontweight("bold")
    ax_c.tick_params(axis="y", length=0)
    ax_c.set_xticks([0, 2, 4, 6, 8, 10])
    ax_c.spines["left"].set_visible(False)
    ax_c.set_xlabel("In-sample incremental R\u00b2 (%)", fontsize=tick, x=0.44)
    kx = 4.95
    fig.text(kx / w_in, 3.33 / h_in, "\u25cf", fontsize=tick, color=COL["neutral"], ha="left", va="center")
    fig.text((kx + 0.12) / w_in, 3.33 / h_in, "Substitution model (4 terms)", fontsize=tick, ha="left", va="center")
    fig.text(kx / w_in, 3.19 / h_in, "\u25cb", fontsize=tick, color=COL["neutral"], ha="left", va="center")
    fig.text((kx + 0.12) / w_in, 3.19 / h_in, "Best single score, named", fontsize=tick, ha="left", va="center")

    ky = 1.38
    fig.text(4.80 / w_in, ky / h_in, "Panel B key", fontsize=tick, fontweight="bold", ha="left", va="center")
    kk = [
        ("o", fam[0][1], fam[0][1], "Score: favorable on all 4 axes"),
        ("o", fam[1][1], fam[1][1], "Score: favorable on 2, none worse"),
        ("o", fam[2][1], fam[2][1], "Score: split (lipoprotein higher)"),
        ("o", fam[3][1], fam[3][1], "Score: unfavorable on 3\u20134 axes"),
        ("D", COL["neutral"], COL["neutral"], "Food exchange (color = added food)"),
        ("D", COL["anrf"], COL["anrf"], "Animal in place of refined"),
    ]
    ax_k = add(4.80, 0.30, 2.0, ky - 0.42)
    ax_k.set_xlim(0, 1)
    ax_k.set_ylim(len(kk) - 0.5, -0.5)
    ax_k.axis("off")
    for i, (m_, ec, fc, lab) in enumerate(kk):
        ax_k.plot(0.04, i, marker=m_, ms=4.6 if m_ == "D" else 5, mec=ec, mfc=fc, mew=1.0, ls="none")
        ax_k.text(0.11, i, lab, fontsize=tick, ha="left", va="center")

    mpl.rcParams["savefig.bbox"] = "standard"
    written = save_figure(fig, out, "fig4_named_diets")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 4 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
