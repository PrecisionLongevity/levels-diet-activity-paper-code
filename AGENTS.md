# AGENTS.md — Repository Navigation & Execution Guide

Concise technical orientation for AI coding agents and researchers working with this repository.

## 1. Repository layout

- `dietpaper/` — Clean, importable Python library: 38-rule food classifier (`food_classifier.py`), diet-score helpers (`diet_scores.py`), equal-calorie substitution OLS/HC3 & variance partitioning (`substitution.py`), Spearman-Brown reliability (`reliability.py`), shared styling (`style.py`), and path resolution (`paths.py`).
- `examples/demo_pipeline.py` — End-to-end synthetic demonstration (zero real participant data).
- `figures/` — 14 standalone figure scripts named **1-to-1** with the manuscript (`graphical_abstract.py`, `fig1_cohort_and_logging.py`–`fig5_diet_and_activity.py`, `sfig1_logging_depth.py`–`sfig8_diet_maps_axes.py`). All 14 read only `source_data/`.
- `source_data/` — Aggregate plotting CSVs (`n >= 10` enforced), `food_group_rules.csv`, core result tables, `supplementary_tables/` (`Table_S00_Index.csv`–`Table_S24B.csv`), and `source_data/README.md`.
- `analysis/` — Full study model-fitting scripts organized by topic (`cohort_pipeline/`, `cohort/`, `food_classification/`, `substitution/`, `diet_and_activity/`, `nhanes_reference/`).
- `run_all.py` — Single CLI entrypoint (`--stage draw`, `--stage demo`, `--stage public`, `--list`).

## 2. Public vs. restricted commands

- **Runs immediately with zero restricted data:**
  - `python run_all.py --stage draw` — redraws all 14 figures into `outputs/figures/`.
  - `python run_all.py --stage demo` — runs the synthetic food-classification, reliability, diet-score, and substitution OLS demo.
- **Requires authorized Levels Health DUA (`LEVELS_DB` + `data/inputs/`):**
  - Participant-level model refits under `analysis/` (except `analysis/nhanes_reference/`, which uses public CDC NHANES 2005–2016 files).

## 3. Key methodological details to keep straight

- **Scale distinction:** `source_data/substitution_markers_axes.csv` (Table S3, Fig. 3A) is scaled per **5% of energy**; `source_data/common_scale_estimates.csv` (Table 2, Table S16, Abstract) is scaled per **1 SD** (`11.8%` whole plant, `12.9%` animal, `11.7%` refined).
- **Diet-score families:** `Low-carb, healthy` and `Low-carb, plant` are distinct scores. Numeric `q` values in `diet_scores_markers_axes.csv` reflect the 68-test score–axis family (all 17 scores); the 48 shared tests among the 12 primary scores produce identical `q < 0.05` calls under both 48- and 68-test BH-FDR control.
- **Small counts in `Table_S13.csv`:** Values `< 10` are counts of distinct food-item titles in the 300-title classification audit, not participant counts.

## 4. Safety & privacy rules

- Never commit participant-level data, database files, raw food-log strings, or credentials; keep all generated artifacts in git-ignored `outputs/` or `data/`.
- MIT `LICENSE` applies to source code only; participant data remain restricted under IRB protocol LH-001.
