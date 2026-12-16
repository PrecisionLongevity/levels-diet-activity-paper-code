"""Build paper2_cohort.parquet: the Paper 2 cohort (no-diabetes-range lab cohort) with diet/steps/sleep/exercise coverage.

Cross-sectional pairing: logs within anchor_date-90 .. anchor_date+90 days of the Paper 1 anchor draw.
  food day     = local calendar day (MEAL_TS + tz_offset h) summed over meal events with 0 < kcal <= 3000
  food_days    = logged food days in the window; food_days800 = days with >=800 kcal; kcal_median = median kcal
                 over the >=800-kcal days (NaN if none)
  step_days    = days with TOTAL_STEPS > 0; sleep_nights = nights with SLEEP_DURATION_MIN > 180; ex_days = EX_ANY days
  diet_ok      = food_days800 >= 14; steps_ok = step_days >= 14; sleep_ok = sleep_nights >= 14;
  multimodal_ok = diet_ok & steps_ok & sleep_ok.  Counts are 0 (not NaN) for people with no logs in the window.

Inputs
  DuckDB: none.
  Paper 1 outputs (P.paper1_output()):
    canonical_panel/canonical_lab_cgm_panel.csv  (USER_ID, no_diabetes_range, mean_glucose, a1c, anchor_date,
        anchor_year, age_bucket, sex, bmi, weight_lb)  <- scripts/canonical_panel/build_canonical_lab_cgm_panel.py
    postprandial_response/meal_events_all_food.parquet  (USER_ID, MEAL_TS, tz_offset, CALORIES)
        <- scripts/postprandial_response/build_publication_meals.py
    temporal_glycemia/_cache/daily_exposures_unique.parquet  (USER_ID, DAY, TOTAL_STEPS, SLEEP_DURATION_MIN, EX_ANY)
        <- scripts/temporal_glycemia/00_build_local_day_panel.py (build_exposure_cache in temporal_glycemia/_publication.py)
  Upstream Paper 2 tables: none.

Output (P.out): paper2_cohort.parquet, 7,930 rows x 18 columns
  USER_ID, anchor_date, anchor_year, age_bucket, sex, bmi, weight_lb, food_days, food_days800, kcal_median, step_days,
  sleep_nights, ex_days, diet_ok, steps_ok, sleep_ok, multimodal_ok, window.  diet_ok 3,973; multimodal_ok 2,249.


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

# cell 141: lab cohort and per-day food / activity exposures
Pp = pd.read_csv(PUB / 'canonical_panel/canonical_lab_cgm_panel.csv', low_memory=False)
base = Pp[Pp.no_diabetes_range.astype(bool) & Pp.mean_glucose.notna() & Pp.a1c.notna()].copy()
base['anchor_date'] = pd.to_datetime(base.anchor_date)
AF = pd.read_parquet(PUB / 'postprandial_response/meal_events_all_food.parquet', columns=['USER_ID', 'MEAL_TS', 'tz_offset', 'CALORIES'])
AF = AF[AF.USER_ID.isin(base.USER_ID) & (AF.CALORIES > 0) & (AF.CALORIES <= 3000)]
AF['DAY'] = (pd.to_datetime(AF.MEAL_TS) + pd.to_timedelta(AF.tz_offset.fillna(0), unit='h')).dt.normalize()
fd = AF.groupby(['USER_ID', 'DAY']).CALORIES.sum().reset_index().merge(base[['USER_ID', 'anchor_date']], on='USER_ID')
fd['off'] = (fd.DAY - fd.anchor_date).dt.days
X = pd.read_parquet(PUB / 'temporal_glycemia/_cache/daily_exposures_unique.parquet', columns=['USER_ID', 'DAY', 'TOTAL_STEPS', 'SLEEP_DURATION_MIN', 'EX_ANY'])
X = X[X.USER_ID.isin(base.USER_ID)].merge(base[['USER_ID', 'anchor_date']], on='USER_ID'); X['DAY'] = pd.to_datetime(X.DAY); X['off'] = (X.DAY - X.anchor_date).dt.days


def win(lo, hi, tag):
    f = fd[(fd.off >= lo) & (fd.off <= hi)].groupby('USER_ID').agg(**{
        f'food_days_{tag}': ('DAY', 'size'),
        f'food_days800_{tag}': ('CALORIES', lambda s: (s >= 800).sum()),
        f'kcal_median_{tag}': ('CALORIES', lambda s: s[s >= 800].median() if (s >= 800).any() else np.nan)})
    x = X[(X.off >= lo) & (X.off <= hi)].groupby('USER_ID').agg(**{
        f'step_days_{tag}': ('TOTAL_STEPS', lambda s: (s > 0).sum()),
        f'sleep_nights_{tag}': ('SLEEP_DURATION_MIN', lambda s: (s > 180).sum()),
        f'ex_days_{tag}': ('EX_ANY', lambda s: (s == 1).sum())})
    return f.join(x, how='outer')


W = win(-90, 90, 'pm')   # session: win(-90,0,'pre').join(win(-90,90,'pm'), how='outer'); only the 'pm' columns are kept
coh = base[['USER_ID', 'anchor_date', 'anchor_year', 'age_bucket', 'sex', 'bmi', 'weight_lb']].set_index('USER_ID').join(W) \
    .fillna({c: 0 for c in W.columns if not c.startswith('kcal')})
for t in ['pm']:
    coh[f'diet_ok_{t}'] = coh[f'food_days800_{t}'] >= 14; coh[f'steps_ok_{t}'] = coh[f'step_days_{t}'] >= 14
    coh[f'sleep_ok_{t}'] = coh[f'sleep_nights_{t}'] >= 14
    coh[f'multimodal_ok_{t}'] = coh[f'diet_ok_{t}'] & coh[f'steps_ok_{t}'] & coh[f'sleep_ok_{t}']

# cells 143-144: keep the +/-90 d columns, drop the '_pm' suffix
coh2 = coh.reset_index()
keep = ['USER_ID', 'anchor_date', 'anchor_year', 'age_bucket', 'sex', 'bmi', 'weight_lb'] + [c for c in coh2.columns if c.endswith('_pm')]
cohX = coh2[keep].rename(columns=lambda c: c.replace('_pm', ''))
cohX['window'] = 'anchor_date-90 .. anchor_date+90 (cross-sectional pairing)'
# The session ran pandas 2.3.3, where to_datetime gave datetime64[ns]; pandas 3 parses to [us]. Keep the stored unit.
cohX['anchor_date'] = cohX.anchor_date.astype('datetime64[ns]')

# counts reported in the session (cell 145 plan update: 3,973 with diet, 2,249 with diet + steps + sleep)
print(cohX.shape, int(cohX.diet_ok.sum()), int(cohX.multimodal_ok.sum()))
assert cohX.USER_ID.is_unique
assert len(cohX) == 7930 and int(cohX.diet_ok.sum()) == 3973 and int(cohX.multimodal_ok.sum()) == 2249, 'cohort counts changed'
cohX.to_parquet(P.out('paper2_cohort.parquet'))
print('done', round(time.time() - t0), 's')
