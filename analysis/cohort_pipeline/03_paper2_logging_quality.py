"""Build paper2_logging_quality.parquet: food-logging completeness, energy-reporting plausibility and logging tier.

One row per diet_ok participant (>=14 days with >=800 kcal within anchor_date +/-90 d), same window as the cohort.
  logged_days / complete_days   food days in the window / days with >=800 kcal (meal events with 0 < kcal <= 3000)
  kcal_complete_median          median daily kcal over complete days
  events_per_logged_day         median meal events per logged day; complete_share = complete_days / logged_days
  macro_complete_share          share of the person's in-window meal events with carbs, protein and fat all present
  bmr_schofield                 Schofield BMR (kcal/d) from weight_lb x 0.4536 kg, sex and age_bucket (<30, 30-59, >=60)
  ei_bmr_ratio                  kcal_complete_median / bmr_schofield; plausible_ei = 1.1 <= ratio <= 2.4 (NaN if no weight)
  logging_tier                  high: >=28 complete days, plausible EI, complete_share >= 0.7;
                                medium: >=14 complete days and EI not implausible (plausible or unknown); else low

Inputs
  DuckDB: none.
  Paper 1 outputs (P.paper1_output()):
    postprandial_response/meal_events_all_food.parquet  (USER_ID, MEAL_TS, tz_offset, CALORIES, CARBS_G, PROTEIN_G, FAT_G)
        <- scripts/postprandial_response/build_publication_meals.py
  Upstream Paper 2 tables (P.inp): paper2_cohort.parquet (USER_ID, anchor_date, age_bucket, sex, weight_lb, diet_ok)
    <- analysis/build/02_paper2_cohort.py

Output (P.out): paper2_logging_quality.parquet, 3,973 rows x 15 columns
  USER_ID, age_bucket, sex, weight_lb, diet_ok, logged_days, complete_days, kcal_complete_median,
  events_per_logged_day, complete_share, macro_complete_share, bmr_schofield, ei_bmr_ratio, plausible_ei, logging_tier.


"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P  # noqa: E402

t0 = time.time()
PUB = P.paper1_output()
cohX = pd.read_parquet(P.inp('paper2_cohort.parquet'))

AF = pd.read_parquet(PUB / 'postprandial_response/meal_events_all_food.parquet',
                     columns=['USER_ID', 'MEAL_TS', 'tz_offset', 'CALORIES', 'CARBS_G', 'PROTEIN_G', 'FAT_G'])
AF = AF[AF.USER_ID.isin(cohX.USER_ID) & (AF.CALORIES > 0) & (AF.CALORIES <= 3000)]
AF['DAY'] = (pd.to_datetime(AF.MEAL_TS) + pd.to_timedelta(AF.tz_offset.fillna(0), unit='h')).dt.normalize()

# cell 141: per-person-day kcal with offset from the anchor draw
fd = AF.groupby(['USER_ID', 'DAY']).CALORIES.sum().reset_index().merge(cohX[['USER_ID', 'anchor_date']], on='USER_ID')
fd['off'] = (fd.DAY - fd.anchor_date).dt.days

# cell 146
q = fd[(fd.off >= -90) & (fd.off <= 90)].copy()
AFn = AF[AF.USER_ID.isin(cohX.USER_ID[cohX.diet_ok])]   # same kcal filter and local DAY as the session's second read
AFn = AFn.merge(cohX[['USER_ID', 'anchor_date']], on='USER_ID'); AFn = AFn[(AFn.DAY - AFn.anchor_date).dt.days.abs() <= 90]
ev = AFn.groupby(['USER_ID', 'DAY']).size().rename('events').reset_index()
q = q.merge(ev, on=['USER_ID', 'DAY'], how='left')
Qp = q.groupby('USER_ID').agg(logged_days=('DAY', 'size'), complete_days=('CALORIES', lambda s: (s >= 800).sum()),
                              kcal_complete_median=('CALORIES', lambda s: s[s >= 800].median()),
                              events_per_logged_day=('events', 'median'))
Qp['complete_share'] = Qp.complete_days / Qp.logged_days
macro_cov = AFn.assign(has=AFn[['CARBS_G', 'PROTEIN_G', 'FAT_G']].notna().all(axis=1)).groupby('USER_ID').has.mean().rename('macro_complete_share')
Qp = Qp.join(macro_cov)
d = cohX.set_index('USER_ID')[['age_bucket', 'sex', 'weight_lb', 'diet_ok']].join(Qp, how='inner'); d = d[d.diet_ok]
w = d.weight_lb * 0.4536; a = d.age_bucket; male = d.sex.eq('male')
bmr = np.where(male, np.where(a < 30, 15.057 * w + 692.2, np.where(a < 60, 11.472 * w + 873.1, 11.711 * w + 587.7)),
               np.where(a < 30, 14.818 * w + 486.6, np.where(a < 60, 8.126 * w + 845.6, 9.082 * w + 658.5)))
d['bmr_schofield'] = bmr; d['ei_bmr_ratio'] = d.kcal_complete_median / d.bmr_schofield
d['plausible_ei'] = np.where(d.ei_bmr_ratio.isna(), np.nan, (d.ei_bmr_ratio >= 1.1) & (d.ei_bmr_ratio <= 2.4))


def tier(r):
    if r.complete_days >= 28 and r.plausible_ei == 1 and r.complete_share >= 0.7: return 'high'
    if r.complete_days >= 14 and (r.plausible_ei != 0): return 'medium'
    return 'low'


d['logging_tier'] = d.apply(tier, axis=1)
tiers = d.logging_tier.value_counts().to_dict()
print('n', len(d), 'with weight', int(d.weight_lb.notna().sum()), 'EI/BMR < 1.1:', int((d.ei_bmr_ratio < 1.1).sum()), 'tiers', tiers)
# counts reported in the session (cell 150 inventory note): 1,771 of 2,910 with weight below 1.1; high 856 / medium 1,346 / low 1,771
assert len(d) == 3973 and d.index.is_unique
assert int(d.ei_bmr_ratio.notna().sum()) == 2910 and int((d.ei_bmr_ratio < 1.1).sum()) == 1771
assert tiers == {'low': 1771, 'medium': 1346, 'high': 856}, f'logging tiers changed: {tiers}'
d.reset_index().to_parquet(P.out('paper2_logging_quality.parquet'))
print('done', d.shape, round(time.time() - t0), 's')
