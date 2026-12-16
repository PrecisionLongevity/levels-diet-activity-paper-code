"""Shared publication typography, Okabe-Ito colorblind-safe palette, and figure export helpers."""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl

mpl.use("Agg")

MM = 1.0 / 25.4
DOUBLE_COL_W = 174.0 * MM  # 6.85 inches (standard double-column print width)

COL = {
    "wp": "#009E73",       # Whole plant (bluish green)
    "an": "#D55E00",       # Animal (vermilion)
    "anrf": "#C88200",     # Animal in place of refined (amber)
    "rf": "#CC79A7",       # Refined or processed (reddish purple)
    "ot": "#999999",       # Other (gray)
    "exd": "#0072B2",      # Exercise / vigorous cardio (blue)
    "steps": "#56B4E9",    # Daily steps (sky blue)
    "stre": "#1F4E78",     # Strength training (dark blue)
    "walk": "#7F7F7F",     # Logged walking (neutral gray)
    "neutral": "#4D4D4D",
    "shared": "#D0D0D0",
    "LIPO": "#7F3C8D",     # Lipoprotein axis
    "IR": "#E68310",       # Insulin-triglyceride axis
    "GLY": "#3969AC",      # Glycemic axis
    "INFL": "#66A61E",     # Inflammatory axis
}

CAT_COL = {
    "Whole plant": COL["wp"],
    "Animal": COL["an"],
    "Refined or processed": COL["rf"],
    "Other": COL["ot"],
}

AX_COL = {
    "Lipoprotein": COL["LIPO"],
    "Insulin-triglyceride": COL["IR"],
    "Glycemic": COL["GLY"],
    "Inflammatory": COL["INFL"],
}


def apply_figure_style(
    *,
    frame: str = "open",
    font: str | None = None,
    sizes: tuple[int, int, int] = (8, 7, 7),
    grid: bool = False,
) -> None:
    """Configure Matplotlib rcParams for print-width vector publication figures."""
    base, secondary, tick = sizes
    rc = {
        "font.size": base,
        "axes.labelsize": base,
        "axes.titlesize": base,
        "axes.titlelocation": "left",
        "legend.fontsize": secondary,
        "legend.frameon": False,
        "xtick.labelsize": tick,
        "ytick.labelsize": tick,
        "axes.linewidth": 0.6,
        "lines.linewidth": 1.2,
        "patch.linewidth": 0.6,
        "xtick.major.size": 3.0,
        "xtick.major.width": 0.6,
        "ytick.major.size": 3.0,
        "ytick.major.width": 0.6,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "axes.grid": bool(grid),
    }
    if frame == "open":
        rc.update({"axes.spines.top": False, "axes.spines.right": False})
    elif frame == "none":
        rc.update({f"axes.spines.{s}": False for s in ("top", "right", "left", "bottom")})
    if font:
        rc["font.family"] = "sans-serif"
        rc["font.sans-serif"] = [font]
    mpl.rcParams.update(rc)


def panel_letter(
    ax,
    letter: str,
    dx: float = -0.16,
    dy: float = 1.04,
    case: str = "upper",
    fontsize: float | None = None,
):
    """Draw a bold panel identifier relative to `ax.transAxes`."""
    text = letter.upper() if case == "upper" else letter.lower()
    return ax.text(
        dx,
        dy,
        text,
        transform=ax.transAxes,
        fontweight="bold",
        va="bottom",
        ha="left",
        fontsize=fontsize or (mpl.rcParams["font.size"] + 2),
    )


def save_figure(
    fig,
    out_dir: Path,
    stem: str,
    *,
    formats: tuple[str, ...] = ("pdf", "png"),
    bbox_inches=None,
    png_dpi: int = 200,
) -> list[Path]:
    """Save a figure cleanly to `out_dir/stem.{ext}`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for ext in formats:
        dest = out_dir / f"{stem}.{ext}"
        kw: dict = {"facecolor": "white"}
        if bbox_inches is not None:
            kw["bbox_inches"] = bbox_inches
        else:
            kw["bbox_inches"] = None
        if ext == "png":
            kw["dpi"] = png_dpi
        elif ext in ("tif", "tiff"):
            kw["dpi"] = 600
            kw["pil_kwargs"] = {"compression": "tiff_lzw"}
        fig.savefig(dest, **kw)
        written.append(dest)
    return written
