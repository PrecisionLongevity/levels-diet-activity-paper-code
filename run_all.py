#!/usr/bin/env python3
"""Single-command runner for public figure redrawing, the synthetic demo, and authorized DUA runs.

Public commands (require zero restricted data):
    python run_all.py --stage draw                 # redraw all 14 figures from source_data/
    python run_all.py --stage demo                 # run end-to-end synthetic methods demo
    python run_all.py --list                       # list all figures and analysis modules

Authorized DUA commands (require LEVELS_DB and derived data/inputs/):
    python run_all.py --stage analysis             # refit participant-level models
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time

REPO_ROOT = Path(__file__).resolve().parent

FIGURE_SCRIPTS: list[tuple[str, str]] = [
    ("Graphical Abstract", "figures/graphical_abstract.py"),
    ("Figure 1: Cohort assembly, 29 food groups, composition & logging depth", "figures/fig1_cohort_and_logging.py"),
    ("Figure 2: Individual food groups across lipids, insulin & acute glucose", "figures/fig2_food_group_map.py"),
    ("Figure 3: Equal-energy food exchanges & within-person repeat draws", "figures/fig3_food_exchanges.py"),
    ("Figure 4: Twelve diet scores & substitution model R^2", "figures/fig4_named_diets.py"),
    ("Figure 5: Diet vs daily steps & structured exercise modalities", "figures/fig5_diet_and_activity.py"),
    ("Supplementary Figure S1: Logging-depth curves by biomarker", "figures/sfig1_logging_depth.py"),
    ("Supplementary Figure S2: NHANES benchmark & logging robustness", "figures/sfig2_nhanes_and_timing.py"),
    ("Supplementary Figure S3: Simultaneous 29-group & high-tier food maps", "figures/sfig3_food_map_sensitivity.py"),
    ("Supplementary Figure S4: Ternary composition surfaces (4 axes)", "figures/sfig4_triangle_maps.py"),
    ("Supplementary Figure S5: Dose-response splines across intake tenths", "figures/sfig5_dose_response.py"),
    ("Supplementary Figure S6: Diet & activity mutual adjustment", "figures/sfig6_mutual_adjustment.py"),
    ("Supplementary Figure S7: Diet-score ranking robustness", "figures/sfig7_ranking_robustness.py"),
    ("Supplementary Figure S8: All 17 diet scores on Glycemic & Inflammatory axes", "figures/sfig8_diet_maps_axes.py"),
]

DEMO_SCRIPT = "examples/demo_pipeline.py"


def _run_py(script_rel: str, extra_args: list[str] | None = None) -> None:
    cmd = [sys.executable, "-B", str(REPO_ROOT / script_rel)] + (extra_args or [])
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=REPO_ROOT)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise SystemExit(f"FAILED ({res.returncode}): {script_rel}")
    print(f"  OK ({dt:.1f}s): {script_rel}")


def list_steps() -> None:
    print("Public stage `draw` (runs with zero restricted data; reads source_data/):")
    for title, path in FIGURE_SCRIPTS:
        print(f"  - {path:42s} {title}")
    print("\nPublic stage `demo` (runs with zero restricted data; synthetic cohort):")
    print(f"  - {DEMO_SCRIPT:42s} End-to-end synthetic food classifier, reliability, diet scores & OLS demo")
    print("\nRestricted stage (requires authorized Levels Health DUA + LEVELS_DB):")
    print("  - analysis/cohort_pipeline/                Stage 1 feature extraction from study DuckDB")
    print("  - analysis/cohort/, food_classification/, substitution/, diet_and_activity/")
    print("  - analysis/nhanes_reference/               Public CDC NHANES 2005-2016 comparison scripts")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run public figure redraws, synthetic demo, or list pipeline steps.")
    parser.add_argument("--stage", choices=["draw", "demo", "public"], default="draw",
                        help="draw = redraw all 14 figures; demo = run synthetic pipeline; public = draw + demo")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "figures",
                        help="Directory where rendered PDF/PNG figures are written (default: outputs/figures)")
    parser.add_argument("--list", action="store_true", help="List available scripts and stages without running")
    args = parser.parse_args()

    if args.list:
        list_steps()
        return

    if args.stage in ("demo", "public"):
        print("Running synthetic methods demo...")
        _run_py(DEMO_SCRIPT)

    if args.stage in ("draw", "public"):
        print(f"\nRedrawing all {len(FIGURE_SCRIPTS)} publication figures into {args.out_dir} ...")
        for _, rel in FIGURE_SCRIPTS:
            _run_py(rel, ["--out-dir", str(args.out_dir)])
        print(f"\nAll {len(FIGURE_SCRIPTS)} figures rendered cleanly to {args.out_dir}")


if __name__ == "__main__":
    main()
