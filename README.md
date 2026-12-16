# levels-diet-activity-paper-code

Analysis code, reusable methods, and aggregate source data for

> Paul Ginart and Michael Loesche. **Multiweek digital food logging and wearable activity resolve diet and exercise trade-offs across glucose, insulin, inflammation, and apolipoprotein B.** *medRxiv* (2026).

This study evaluates 125,700 complete food-logged days paired with wearable daily steps, logged exercise modalities, 24-hour continuous glucose monitoring (CGM), and fasting blood panels in 2,641 nondiabetic US adults (Levels Health IRB protocol LH-001, Advarra Pro00058897). It asks how equal-calorie food substitutions, 12 standardized diet scores, and distinct movement modalities align across four cardiometabolic axes: Lipoprotein (ApoB, LDL-C), Insulin-triglyceride (fasting insulin, triglycerides, HDL-C), Glycemic (24-hour CGM mean glucose, HbA1c, fasting glucose), and Inflammatory (hsCRP).

Everything in this repository is organized so readers without access to participant-level data can immediately **redraw every publication figure**, **browse every supplementary table**, and **run or adapt the statistical methods** (food-group classification, Spearman-Brown logging reliability, diet scoring, and equal-calorie substitution modeling).

## Data access

Individual-level participant data (food-log text, CGM traces, wearable streams, and clinical laboratories) cannot be shared publicly under participant privacy protections and electronic informed consent (protocol LH-001). Qualified researchers may submit data-access inquiries to Levels Health, Inc. (`research@levels.com`) and the corresponding author (`paul@precisionlongevity.io`), subject to institutional review and data-use agreements.

What is shared publicly instead is `source_data/`:
- Aggregate plotting datasets for **every main and supplementary figure** (1-to-1 filenames),
- The **38 ordered food-classification rules** (`source_data/food_group_rules.csv`),
- All **24 supplementary tables** as browsable UTF-8 CSVs (`source_data/supplementary_tables/`).

All aggregate participant cells enforce `n >= 10`, with zero participant identifiers, dates, or raw food-log entries. See [`source_data/README.md`](source_data/README.md) for a file-by-file guide.

## Setup

Python 3.11+ (tested on Python 3.13):

```bash
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

For exact pinned package versions used during manuscript verification, install `-r requirements-lock.txt`.

## Running without raw data

Everything below runs immediately on a fresh clone with **zero restricted data**:

### 1. Redraw all 14 publication figures from `source_data/`

```bash
python run_all.py --stage draw
```

This renders the Graphical Abstract, Main Figures 1–5, and Supplementary Figures S1–S8 as vector PDFs and PNGs into `outputs/figures/`. You can also redraw any single figure:

```bash
python figures/fig3_food_exchanges.py --out-dir outputs/figures
```

### 2. Run the end-to-end synthetic methods demo

```bash
python run_all.py --stage demo
```

This runs [`examples/demo_pipeline.py`](examples/demo_pipeline.py) on 300 simulated free-living adults to demonstrate the exact 38-rule food classifier, multi-day Spearman-Brown `k80` attenuation math, healthy vs. animal low-carbohydrate diet scores, equal-calorie substitution OLS with HC3 robust SEs, and diet-vs.-activity variance partitioning.

### 3. Reuse the 38-rule food classifier on your own food logs

```python
from dietpaper import FoodClassifier

clf = FoodClassifier()
for item in ["grilled wild salmon", "rolled oats with blueberries", "white toast with jam"]:
    group = clf.classify(item)
    print(f"{item:32s} -> {group:22s} ({clf.category(group)})")
```

## Repository layout

| Path | Contents | Runs publicly? |
|---|---|---|
| `dietpaper/` | Reusable Python package: 38-rule food classifier (`food_classifier.py`), diet scores (`diet_scores.py`), equal-calorie substitution OLS + variance partitioning (`substitution.py`), Spearman-Brown reliability (`reliability.py`), shared plotting style (`style.py`) | Yes |
| `examples/` | End-to-end runnable synthetic demonstration (`demo_pipeline.py`) | Yes |
| `figures/` | One script per display item (`graphical_abstract.py`, `fig1`–`fig5`, `sfig1`–`sfig8`) | Yes (`source_data/`) |
| `source_data/` | Aggregate plotting CSVs, `food_group_rules.csv`, core result tables, `supplementary_tables/` (`Table_S00_Index.csv`–`Table_S24B.csv`), and [`source_data/README.md`](source_data/README.md) | Yes |
| `run_all.py` | Single-command CLI (`--stage draw`, `--stage demo`, `--stage public`, `--list`) | Yes |
| `analysis/` | Full study model-fitting scripts organized by topic (`cohort_pipeline/`, `cohort/`, `food_classification/`, `substitution/`, `diet_and_activity/`, `nhanes_reference/`) | Reference / DUA (`nhanes_reference/` uses public CDC data) |
| `AGENTS.md` | Short technical guide for AI coding agents and researchers | Yes |

## Display items, scripts, and source data

| Display item | Script | Primary source data (`source_data/`) |
|---|---|---|
| Graphical Abstract | `figures/graphical_abstract.py` | `sfig1_logging_depth.csv`, `food_group_associations.csv`, `common_scale_estimates.csv`, `substitution_markers_axes.csv`, `diet_scores_markers_axes.csv`, `variance_partition.csv`, `exercise_modalities.csv` |
| Fig. 1 Cohort assembly, 29 food groups, composition & logging depth | `figures/fig1_cohort_and_logging.py` | `fig1_cohort_and_logging.csv`, `sfig1_logging_depth.csv` |
| Fig. 2 Individual food groups across lipids, insulin & acute glucose | `figures/fig2_food_group_map.py` | `fig2_food_group_map.csv`, `fig2_food_group_stats.csv` |
| Fig. 3 Equal-energy food exchanges & within-person repeat draws | `figures/fig3_food_exchanges.py` | `fig3_food_exchanges.csv`, `within_person_shares.csv`, `calibration_summary_shares.csv` |
| Fig. 4 Twelve standardized diet scores & substitution model R² | `figures/fig4_named_diets.py` | `common_scale_estimates.csv`, `diet_scores_markers_axes.csv`, `diet_score_axis_summary.csv` |
| Fig. 5 Diet vs. daily steps & structured exercise modalities | `figures/fig5_diet_and_activity.py` | `fig5_diet_and_activity.csv`, `variance_partition.csv`, `activity_share_correlation.csv`, `exercise_modalities.csv`, `common_scale_estimates.csv`, `substitution_markers_axes.csv` |
| Table 1 Cohort characteristics | `analysis/cohort/table1_characteristics.py` | `table1_cohort.md` |
| Table 2 Common-scale per-1-SD summary | `analysis/substitution/common_scale_estimates.py` | `common_scale_estimates.csv`, `supplementary_tables/Table_S16.csv` |
| Supplementary Fig. S1 Logging-depth curves by biomarker | `figures/sfig1_logging_depth.py` | `sfig1_logging_depth.csv` |
| Supplementary Fig. S2 NHANES benchmark & logging robustness | `figures/sfig2_nhanes_and_timing.py` | `sfig2_nhanes_and_timing.csv` |
| Supplementary Fig. S3 Simultaneous 29-group & high-tier food maps | `figures/sfig3_food_map_sensitivity.py` | `fig2_food_group_map.csv`, `sfig3_food_map_sensitivity.csv`, `sfig3_food_map_agreement.csv` |
| Supplementary Fig. S4 Ternary composition surfaces (4 axes) | `figures/sfig4_triangle_maps.py` | `sfig4_triangle_cells.csv`, `sfig4_triangle_fit.csv` |
| Supplementary Fig. S5 Dose-response splines across intake tenths | `figures/sfig5_dose_response.py` | `sfig5_dose_response.csv` |
| Supplementary Fig. S6 Mutual adjustment of diet & activity | `figures/sfig6_mutual_adjustment.py` | `mutual_adjustment.csv` |
| Supplementary Fig. S7 Diet-score ranking robustness | `figures/sfig7_ranking_robustness.py` | `diet_score_ranking_rho.csv` |
| Supplementary Fig. S8 All 17 diet scores on Glycemic & Inflammatory axes | `figures/sfig8_diet_maps_axes.py` | `common_scale_estimates.csv`, `diet_scores_markers_axes.csv`, `diet_score_axis_summary.csv` |
| Supplementary Tables S1–S24 | `analysis/` (by topic) | `source_data/supplementary_tables/Table_S00_Index.csv` – `Table_S24B.csv` |

## Full participant-level reproduction (authorized DUA only)

Researchers granted authorized access to the restricted study database under protocol LH-001 can inspect the exact person-level feature builders in `analysis/cohort_pipeline/` and topic-organized regression scripts in `analysis/cohort/`, `analysis/food_classification/`, `analysis/substitution/`, and `analysis/diet_and_activity/`. Set `LEVELS_DB` to the authorized local database path and keep all derived participant-level tables inside git-ignored `data/` and `outputs/` on a secure workstation. The CDC NHANES 2005–2016 comparison pipeline in [`analysis/nhanes_reference/`](analysis/nhanes_reference/README.md) uses public-use CDC data.

## License

Source code and analysis scripts in this repository are released under the [MIT License](LICENSE) (Copyright © 2026 Precision Longevity Consultants, PLLC). This license applies to code only; participant-level data remain restricted under IRB protocol LH-001 (Advarra Pro00058897), and the accompanying manuscript is licensed separately on medRxiv.
