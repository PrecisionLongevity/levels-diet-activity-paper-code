# Source Data Guide (`source_data/`)

Aggregate source-data tables backing every main figure, supplementary figure, and supplementary table in Ginart & Loesche (2026).

**Privacy guarantee:** All files contain aggregate statistical summaries only. No participant identifiers, per-participant rows, per-meal rows, dates, or raw food-log strings appear anywhere in this directory. All participant cell counts enforce `n >= 10`. (In `Table_S13.csv`, small counts `< 10` represent distinct food-item titles in the 300-title regex-versus-LLM classification audit, not participant counts.)

## Figure Source Tables

| File | Display item | Contents |
|---|---|---|
| `fig1_cohort_and_logging.csv` | Figure 1 (Panels A–D) | Cohort exclusion flow counts, logged-day histogram bins (`n >= 10`), 29 food-group medians/IQRs, ternary hexbin cell centers and counts (`n >= 10`), and logging-depth curves |
| `fig2_food_group_map.csv` | Figure 2 & S3 | Per-5%-energy associations of all 29 food groups across 7 outcomes (`est`, `lo`, `hi`, `p`, `q_BH`), mean/p90 shares, and within-person acute 2-h glucose excursion (`glucose_response_pct`) |
| `fig2_food_group_stats.csv` | Figure 2 | Cross-group Spearman correlations (`rho`, `p`) and significant quadrant counts |
| `fig3_food_exchanges.csv` | Figure 3 | Standardized SD and percentage differences across 6 biomarkers per 5% energy (Panel A) and 30 within-person repeat-draw vs. cross-sectional pairs plus calibration slope (Panel B) |
| `fig3_within_person_sample.csv` | Figure 3B / Table S18 | Repeat-draw pair counts, unique people, analytic-sample overlap, and median inter-draw intervals (`>=60` days) |
| `fig4_named_diets_plotted.csv` | Figure 4 | Plotted axis coordinates, significance counts, nearest food exchange, and incremental R² values for the 12 primary diet scores |
| `fig5_diet_and_activity.csv` | Figure 5 | Food-share means (95% CIs) across deciles of daily steps and exercise days (`n = 264–265`/decile), variance partition, and movement modality estimates |
| `sfig1_logging_depth.csv` | Figure 1D, Graphical Abstract, S1 | Subsampling recovery curves (`k = 1..28` days vs. all days), variance ratios `r`, and `k80`/`k90` estimates across food categories (`n = 2,650`) |
| `sfig2_nhanes_and_timing.csv` | S2 | Cohort vs. NHANES 2005–2016 mean food shares (Panel A), 2-day subsampled cohort vs. NHANES estimates (Panel B), and logging-window/tier/AI-share subgroup estimates (Panel C) |
| `sfig3_food_map_sensitivity.csv` | S3 | Simultaneous 29-group model and highest logging-tier (`n = 632`) sensitivity estimates vs. primary Figure 2 estimates |
| `sfig3_food_map_agreement.csv` | S3 | Spearman correlations and sign-agreement counts across the 29 food groups |
| `sfig4_triangle_cells.csv` | S4 | Covariate-adjusted triangular simplex cell means (`observed_adjusted_mean_SD`, `observed_SE`, `linear_model_mean_SD`, `n_people >= 10`) across all 4 axes |
| `sfig4_triangle_fit.csv` | S4 / Table S15 | Weighted linear-surface agreement (`weighted_r`, slope, RMS error) and primary food-share slopes |
| `sfig5_dose_response.csv` | S5 / Table S19 | 4-knot Harrell restricted cubic spline curves, linear curves, decile predictive margins (`n >= 10`), and nonlinearity Wald/F tests |
| `sfig6_mutual_adjustment.csv` | S6 / Table S8 | Alone vs. mutually adjusted marker estimates and percentage attenuation |
| `sfig7_ranking_robustness.csv` | S7 / Table S11 | Spearman rank correlations of all 17 diet scores across 5 specification/logging variants |
| `sfig8_diet_maps_axes.csv` | S8 | All 17 diet scores (12 primary + 5 supplementary partial/exploratory) mapped onto Glycemic & Inflammatory vs. Lipoprotein planes |

## Core Model Results & Rules

| File | Description |
|---|---|
| `food_group_rules.csv` | Exact 38 ordered regular-expression rules (`order`, `rule_id`, `food_group`, `include_regex`, `exclude_regex`) used by `dietpaper.FoodClassifier` (Table S1) |
| `table1_cohort.md` | Cohort characteristics across all nondiabetic participants (`n = 3,970`) and the analytic sample (`n = 2,641`) |
| `substitution_markers_axes.csv` | Primary equal-calorie food-exchange and activity estimates scaled **per 5% of energy** (`n = 2,641`; Table S3) |
| `common_scale_estimates.csv` | Food exchanges, physical activity, and all 17 diet scores on a common **per 1 SD** scale (Table 2, Table S16) |
| `food_group_associations.csv` | All 29 food groups × 7 outcomes plus acute post-meal glucose excursions (Table S4) |
| `diet_scores_markers_axes.csv` | All 17 diet scores × 8 biomarkers & 4 axes, including incremental R² (`dR2`) and BH-FDR `q` values (Table S5) |
| `diet_score_axis_summary.csv` | Concordance counts (`n_axes_better`, `n_axes_worse`) and net SD sums across all 17 diet scores (Table S6) |
| `diet_score_r2_cv.csv` | Adjusted, 10-fold repeated cross-validated, and nested training-fold incremental R² comparisons (Table S5B) |
| `diet_score_sensitivity.csv` & `diet_score_ranking_rho.csv` | Diet-score sensitivity estimates and rank correlations across 5 variants (Table S11) |
| `variance_partition.csv` | Unique diet, shared, and unique physical activity incremental R² over covariates (Table S7) |
| `activity_share_correlation.csv` | Spearman correlations between daily steps, exercise days, and food-category shares (Table S10) |
| `exercise_modalities.csv` | Jointly modeled daily steps, vigorous cardio, strength training, and logged walking estimates (Table S24B) |
| `mutual_adjustment.csv` | Diet and physical activity marker coefficients fitted alone vs. mutually adjusted (Table S8) |
| `within_person_shares.csv` & `calibration_summary_shares.csv` | First-difference repeat blood draw estimates (`>=60` d apart) and inverse-variance weighted slope (Table S18) |
| `nhanes_share_distribution.csv` | Survey-weighted NHANES 2005–2016 adult food-category energy shares |

## Publication Supplementary Tables (`source_data/supplementary_tables/`)

Contains `Table_S00_Index.csv` plus all 30 publication CSV tables (`Table_S01.csv` through `Table_S24B.csv`), matching the medRxiv companion Supplementary Tables CSV archive verbatim.
