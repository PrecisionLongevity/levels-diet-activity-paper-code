"""Figure 1: Diet composition and logging depth in a digital health cohort (n = 2,641).

Draws all four panels directly from `source_data/fig1_cohort_and_logging.csv` and
`source_data/sfig1_logging_depth.csv` with zero participant-level data:
  A. Five-stream cohort assembly (n = 3,970 -> n = 2,641) and complete logged-day histogram.
  B. Median (IQR) energy shares across all 29 food groups.
  C. Ternary dietary composition density across cells with n >= 10 participants.
  D. Habitual diet-biomarker signal recovery from 1 to 28 logged days (n = 2,650).

Usage:
    python figures/fig1_cohort_and_logging.py [--out-dir outputs/figures]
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
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np
import pandas as pd

from dietpaper.paths import figure_output_dir, source_data_path
from dietpaper.style import CAT_COL, COL, apply_figure_style, panel_letter, save_figure


def draw(out_dir: Path | None = None) -> list[Path]:
    out = figure_output_dir(out_dir)
    df = pd.read_csv(source_data_path("fig1_cohort_and_logging.csv"))
    f4 = pd.read_csv(source_data_path("sfig1_logging_depth.csv"))

    # Panel A aggregates
    pa = df[df.panel == "A"]
    def _val(sub_df: pd.DataFrame, prefix: str) -> pd.Series:
        return sub_df[sub_df.item.str.startswith(prefix)].iloc[0]

    n_all = int(_val(pa, "adults without diabetes").value)
    exc_steps = int(_val(pa, "excluded: no valid wearable").value)
    exc_labs = int(_val(pa, "excluded: missing ApoB").value)
    n_s = int(_val(pa, "analytic sample").value)
    nd_row = _val(pa, "complete logged days, median")
    nd_q = [float(nd_row.lo), float(nd_row.value), float(nd_row.hi)]
    pdays = int(_val(pa, "complete person-days").value)
    ai_med = float(_val(pa, "AI-assisted logging share").value)
    steps_med = float(_val(pa, "daily steps, median").value)
    exd_med = float(_val(pa, "exercise days, median").value)
    n28_full = int(_val(pa, "participants with >=28 complete days (full cohort").value)

    hist_df = pa[pa.item == "logged-days histogram bin"].sort_values("lo")
    edges = np.r_[hist_df.lo.values, hist_df.hi.values[-1] + 1]
    hcnt = hist_df.value.values

    # Panel B aggregates
    pb = df[df.panel == "B"]
    totals = pb[pb.item.str.endswith(" total")].copy()
    tot_med = {r.category: float(r.value) for r in totals.itertuples()}
    fg = pb[~pb.item.str.endswith(" total") & (pb.item != "unclassified")].copy()
    fg = fg.rename(columns={"item": "group", "value": "median", "lo": "p25", "hi": "p75"})
    cat_order = sorted(tot_med, key=lambda c: (c == "Other", -tot_med[c]))

    # Panel C aggregates (hex cells with n >= 10)
    pc = df[df.panel == "C"]
    hex_df = pc[pc.item == "hex cell"].copy()
    cent = pc[pc.item.str.startswith("cohort centroid")].iloc[0]
    coh = np.array([float(cent.wholeplant_pct), float(cent.animal_pct), float(cent.refined_pct)])
    an50 = float(_val(pc, "animal >=50%").value)
    an40 = float(_val(pc, "animal >=40%").value)
    an_top = float(_val(pc, "animal the largest").value)

    # Panel D aggregates
    rr = f4[f4.series == "k80"].set_index("r_category")
    ks = [1, 2, 3, 5, 7, 10, 14, 21, 28]
    pk = f4[(f4.series == "predicted_at_k") & (f4.days != "all") & f4.contrast.str.endswith("in place of whole plant")].copy()
    pk["k"] = pk.days.astype(int)
    pk["fcat"] = np.where(pk.contrast.str.startswith("Animal"), "Animal", "Refined or processed")
    pk["r"] = pk.fcat.map(rr.r_value)
    pk["lam_k"] = 1.0 / (1.0 + pk.r / pk.k)
    pk["lam_all"] = pk.lam_k / pk.ratio_pred
    pk["obs"] = 100.0 * pk.ratio_obs * pk.lam_all
    cur = pk.groupby(["fcat", "k"]).agg(obs=("obs", "mean")).reset_index()
    k80 = {c: float(rr.loc[c, "k_value"]) for c in ("Whole plant", "Animal", "Refined or processed")}
    rv = {c: float(rr.loc[c, "r_value"]) for c in k80}
    lam = lambda k, r: 100.0 / (1.0 + r / k)

    # Plotting
    apply_figure_style(sizes=(8, 7, 7))
    fs_t, fs_a, fs_k = 8, 7, 7
    mpl.rcParams.update({"axes.titlelocation": "left", "axes.titlesize": fs_t, "axes.titleweight": "normal", "savefig.bbox": None})
    fig = plt.figure(figsize=(6.85, 8.5))
    c_neu = COL["neutral"]
    sq = np.sqrt(3.0) / 2.0

    def tern(w, a, r):
        return a + 0.5 * w, w * sq

    # Panel A
    ax_a = fig.add_axes([0.035, 0.47, 0.44, 0.5])
    ax_a.set_xlim(0, 1)
    ax_a.set_ylim(0, 1)
    ax_a.axis("off")
    ax_a.set_title("Five data streams, one analytic sample", pad=4)

    def box(ax, x, y, w, h, txt, ec=c_neu, lw=0.7, fs=fs_k, color="black"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.015", ec=ec, fc="white", lw=lw))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color, linespacing=1.2)

    streams = [
        ("Food logs (app)", f"{pdays / 1000:.1f}k days; {ai_med:.0f}% AI-assisted", c_neu),
        ("Daily steps (wearable)", f"median {steps_med / 1000:.1f}k steps/day", COL["steps"]),
        ("Exercise (logged)", f"median {exd_med:.1f} exercise days/wk", COL["exd"]),
        ("Continuous glucose monitor", "CGM mean glucose", COL["GLY"]),
        ("Lab panels", "ApoB, insulin, triglycerides, HbA1c", c_neu),
    ]
    sy0, sh, sg = 0.95, 0.088, 0.016
    ys = []
    for i, (t1, t2, clr) in enumerate(streams):
        y = sy0 - i * (sh + sg) - sh
        ax_a.add_patch(Rectangle((0.0, y), 0.012, sh, fc=clr, ec="none"))
        ax_a.add_patch(FancyBboxPatch((0.0, y), 0.585, sh, boxstyle="round,pad=0,rounding_size=0.012", ec="#BBBBBB", fc="none", lw=0.5))
        ax_a.text(0.03, y + sh * 0.70, t1, fontsize=fs_a, va="center")
        ax_a.text(0.03, y + sh * 0.28, t2, fontsize=fs_k, va="center", color=c_neu)
        ys.append(y + sh / 2)

    fx, fw = 0.645, 0.355
    by1, bh = 0.79, 0.14
    box(ax_a, fx, by1, fw, bh, f"{n_all:,} adults\nwithout diabetes\n(Levels cohort)", fs=fs_a)
    for y in ys:
        ax_a.annotate("", xy=(fx - 0.005, by1 + bh / 2), xytext=(0.59, y),
                      arrowprops=dict(arrowstyle="-", color="#BBBBBB", lw=0.5, shrinkA=0, shrinkB=0))
    ey, eh = 0.525, 0.215
    box(ax_a, fx, ey, fw, eh, f"Excluded\n{exc_steps:,}: <14 days of\nstep data\n{exc_labs:,}: missing\nApoB, insulin or\ntriglycerides", ec="#999999", color=c_neu)
    ay, ah = 0.355, 0.11
    box(ax_a, fx, ay, fw, ah, f"Analytic sample\nn = {n_s:,}", ec="black", lw=1.0, fs=fs_a)
    for y0, y1 in [(by1, ey + eh), (ey, ay + ah)]:
        ax_a.annotate("", xy=(fx + fw / 2, y1 + 0.004), xytext=(fx + fw / 2, y0 - 0.004),
                      arrowprops=dict(arrowstyle="-|>", color=c_neu, lw=0.7, mutation_scale=5))

    ax_h = fig.add_axes([0.095, 0.51, 0.38, 0.075])
    wbar = np.r_[np.diff(edges)[:-1], 7]
    ax_h.bar(edges[:-1], hcnt, width=wbar, align="edge", color="#BDBDBD", ec="white", lw=0.3)
    ax_h.axvspan(nd_q[0], nd_q[2], color=c_neu, alpha=0.10, lw=0)
    ax_h.axvline(nd_q[1], color="black", lw=0.8)
    ax_h.axvline(28, color=c_neu, lw=0.6, ls=(0, (2, 1.5)))
    ax_h.text(nd_q[1] + 2, hcnt.max() * 1.02, f"median {nd_q[1]:.0f} (IQR {nd_q[0]:.0f}\u2013{nd_q[2]:.0f})", fontsize=fs_k, va="bottom", ha="left")
    ax_h.text(27, hcnt.max() * 1.02, "28", fontsize=fs_k, va="bottom", ha="right", color=c_neu)
    ax_h.set_xlim(10, 134)
    ax_h.set_ylim(0, hcnt.max() * 1.34)
    ax_h.set_xlabel("Complete logged days per person", labelpad=1.5, fontsize=fs_a)
    ax_h.set_ylabel("People", labelpad=1.5, fontsize=fs_a)
    ax_h.set_xticks([14, 28, 60, 90, 128.5])
    ax_h.set_xticklabels(["14", "28", "60", "90", "125+"])
    ax_h.set_yticks([0, 200, 400])
    ax_h.text(-0.14, 1.22, "Logging volume in the analytic sample", transform=ax_h.transAxes, fontsize=fs_a, va="bottom")

    # Panel B
    ax_b = fig.add_axes([0.745, 0.475, 0.24, 0.495])
    ypos, hdr, ycur = [], [], 0.0
    for c in cat_order:
        sub = fg[fg.category == c].sort_values("median", ascending=False)
        hdr.append((c, ycur))
        ycur += 1
        for _, r in sub.iterrows():
            ypos.append((ycur, r, c))
            ycur += 1
        ycur += 0.35
    for y, r, c in ypos:
        clr = CAT_COL[c]
        ax_b.plot([r.p25, r.p75], [y, y], color=clr, lw=1.4, alpha=0.35, solid_capstyle="butt")
        ax_b.plot(r["median"], y, "o", ms=3.2, color=clr, mec="white", mew=0.3, zorder=3)
    for c, y in hdr:
        ax_b.text(-0.4, y, f"{c}  {tot_med[c]:.1f}%", color=CAT_COL[c] if c != "Other" else "#6B6B6B", fontsize=fs_a, fontweight="bold", va="center", ha="left")
    disp_b = {"potatoes": "potatoes and fries", "starchy vegetables": "sweet potato, corn and squash"}
    ax_b.set_yticks([y for y, _, _ in ypos])
    ax_b.set_yticklabels([disp_b.get(r.group, r.group.replace("&", "and")) for _, r, _ in ypos])
    ax_b.tick_params(axis="y", length=0, pad=2)
    ax_b.set_ylim(ycur - 0.2, -0.8)
    ax_b.set_xlim(-0.4, 15.5)
    ax_b.set_xticks([0, 5, 10, 15])
    ax_b.spines["left"].set_visible(False)
    ax_b.set_xlabel("Share of logged energy (%)", labelpad=1.5)
    ax_b.set_title("Animal foods supplied the largest share of energy", pad=4, x=-1.15, ha="left")
    ky = ycur - 3.2
    ax_b.plot(10.2, ky, "o", ms=3.2, color=c_neu)
    ax_b.text(10.9, ky, "median", fontsize=fs_k, va="center")
    ax_b.plot([9.4, 11.0], [ky + 1.1, ky + 1.1], color=c_neu, lw=1.4, alpha=0.35, solid_capstyle="butt")
    ax_b.text(11.4, ky + 1.1, "IQR", fontsize=fs_k, va="center")

    # Panel C (exact hex cells from source_data, n >= 10)
    ax_c = fig.add_axes([0.035, 0.015, 0.45, 0.375])
    ax_c.set_aspect("equal")
    ax_c.set_anchor("N")
    ax_c.axis("off")
    ax_c.set_title(f"Most diets were mixed; animal foods were the\nlargest of the three for {an_top:.0f}% of participants", pad=4)
    tri = Polygon([(0, 0), (1, 0), (0.5, sq)], closed=True, fc="none", ec=c_neu, lw=0.8, zorder=5)
    ax_c.add_patch(tri)
    for v in (0.2, 0.4, 0.6, 0.8):
        kw = dict(color="#DDDDDD", lw=0.4, zorder=0)
        ax_c.plot([v / 2, 1 - v / 2], [v * sq, v * sq], **kw)
        ax_c.plot([v, v + (1 - v) / 2], [0, (1 - v) * sq], **kw)
        ax_c.plot([1 - v, (1 - v) / 2], [0, (1 - v) * sq], **kw)
        ax_c.text(v / 2 - 0.02, v * sq, f"{v * 100:.0f}", fontsize=fs_k, color=COL["wp"], ha="right", va="center")
        ax_c.text(1 - v, -0.03, f"{v * 100:.0f}", fontsize=fs_k, color=COL["rf"], ha="center", va="top")
        ax_c.text(v + (1 - v) / 2 + 0.02, (1 - v) * sq, f"{v * 100:.0f}", fontsize=fs_k, color=COL["an"], ha="left", va="center")

    cmap_c = LinearSegmentedColormap.from_list("neu", ["#E6E6E6", "#1A1A1A"])
    hcount = hex_df.value.values
    norm_c = Normalize(10, hcount.max())
    hb = ax_c.hexbin(
        hex_df.x.values,
        hex_df.y.values,
        C=hcount,
        reduce_C_function=np.sum,
        gridsize=17,
        extent=(0, 1, 0, sq),
        mincnt=1,
        cmap=cmap_c,
        norm=norm_c,
        lw=0.15,
        edgecolors="white",
        zorder=1,
    )
    assert np.array_equal(np.sort(hb.get_array()), np.sort(hcount))
    hb.set_clip_path(tri)
    cx_, cy_ = tern(*(coh / 100.0))
    ax_c.plot(cx_, cy_, "o", ms=5.5, mfc="white", mec="black", mew=1.0, zorder=6)
    ax_c.plot(-0.085, 0.47, "o", ms=5.5, mfc="white", mec="black", mew=1.0, clip_on=False)
    ax_c.text(-0.05, 0.47, "Cohort mean", fontsize=fs_a, ha="left", va="center")
    ax_c.text(0.80, 0.56, f"On total logged energy,\nanimal foods \u226550%:\n{an50:.0f}% of participants;\n\u226540%: {an40:.0f}%",
              fontsize=fs_k, color=COL["an"], ha="left", va="center", linespacing=1.15, zorder=7)
    ax_c.text(0.5, sq + 0.03, "Whole plant", color=COL["wp"], fontsize=fs_t, ha="center", va="bottom")
    ax_c.text(-0.02, -0.075, "Refined or\nprocessed", color=COL["rf"], fontsize=fs_t, ha="center", va="top")
    ax_c.text(1.02, -0.075, "Animal", color=COL["an"], fontsize=fs_t, ha="center", va="top")
    ax_c.set_xlim(-0.13, 1.27)
    ax_c.set_ylim(-0.2, sq + 0.08)
    cax = ax_c.inset_axes([-0.10, 0.56, 0.028, 0.2], transform=ax_c.transData)
    cb = fig.colorbar(hb, cax=cax)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=fs_k, length=2, width=0.4)
    cb.set_ticks([t for t in (10, 30, 50, 70, 90) if t <= hcount.max()])
    cax.set_title("People\nper cell", fontsize=fs_k, loc="left", pad=3)

    # Panel D
    ax_d = fig.add_axes([0.6, 0.055, 0.3, 0.30])
    ax_d.set_title("Refined or processed shares needed the most\nlogged days to reach 80%", pad=4)
    ax_d.set_xscale("log")
    ax_d.axvspan(1.8, 2.2, color="#E5E5E5", lw=0, zorder=0)
    ax_d.text(2.0, 2.5, "2 survey\ndays", fontsize=fs_k, ha="center", va="bottom", color=c_neu)
    kk = np.geomspace(1, 30, 200)
    ax_d.axhline(80, color="#9A9A9A", lw=0.5, ls=(0, (2, 1.5)), zorder=1)
    ax_d.text(1.03, 81.5, "80%", fontsize=fs_k, color=c_neu, va="bottom", ha="left")
    for c in ("Whole plant", "Animal", "Refined or processed"):
        clr = CAT_COL[c]
        ax_d.plot(kk, lam(kk, rv[c]), color=clr, lw=1.0, zorder=2)
        if c != "Whole plant":
            cc = cur[cur.fcat == c].sort_values("k")
            ax_d.plot(cc.k, cc.obs, "o", color=clr, ms=3.4, mec="white", mew=0.4, zorder=4)
        ax_d.plot([k80[c]] * 2, [0, 80], color=clr, lw=0.6, ls=(0, (1, 1)), zorder=1)
        ax_d.plot(k80[c], 80, "v", color=clr, ms=3.5, zorder=5)
    for c, dy in [("Whole plant", 22), ("Animal", 14), ("Refined or processed", 6)]:
        left = c == "Whole plant"
        ax_d.text(k80[c] / 1.05 if left else k80[c] * 1.05, dy, f"{k80[c]:.1f} d", fontsize=fs_k, color=CAT_COL[c],
                  ha="right" if left else "left", va="center", zorder=6, bbox=dict(fc="white", ec="none", pad=0.6))
    for c, ly, txt in [
        ("Whole plant", 99.0, "Whole plant\n(predicted)"),
        ("Animal", 91.0, "Animal"),
        ("Refined or processed", 82.5, "Refined or\nprocessed"),
    ]:
        ax_d.text(31, ly, txt, fontsize=fs_k, color=CAT_COL[c], ha="left", va="center", linespacing=1.1)
    ax_d.set_xlim(0.92, 30.5)
    ax_d.set_ylim(0, 104)
    ax_d.set_xticks(ks)
    ax_d.xaxis.set_major_formatter(mpl.ticker.FixedFormatter([str(k) for k in ks]))
    ax_d.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax_d.set_yticks([0, 20, 40, 60, 80, 100])
    ax_d.set_xlabel("Logged days used per person", labelpad=1.5)
    ax_d.set_ylabel("Habitual association recovered (%)", labelpad=1.5)
    ax_d.plot(8.4, 36, "o", color=c_neu, ms=3.4, mec="white", mew=0.4)
    ax_d.text(9.4, 36, "observed", fontsize=fs_k, va="center")
    ax_d.plot([7.4, 9.0], [29, 29], color=c_neu, lw=1.0)
    ax_d.text(9.4, 29, "prediction", fontsize=fs_k, va="center")
    ax_d.text(1.03, 101, f"n = {n28_full:,} with \u226528 logged days", fontsize=fs_k, color=c_neu, va="center", ha="left")

    for ax, letter_ch, dx in [(ax_a, "A", -0.07), (ax_b, "B", -1.25), (ax_c, "C", -0.07), (ax_d, "D", -0.2)]:
        panel_letter(ax, letter_ch, dx=dx, dy=1.0, case="upper", fontsize=9)

    written = save_figure(fig, out, "fig1_cohort_and_logging")
    plt.close(fig)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 1 from source_data/.")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()
    paths = draw(args.out_dir)
    print("Wrote:", ", ".join(str(p) for p in paths))
