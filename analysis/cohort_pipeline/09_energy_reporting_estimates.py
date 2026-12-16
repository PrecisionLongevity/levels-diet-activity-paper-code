"""Build energy_reporting_estimates.csv: per-participant energy-reporting ratio (logged kcal / expected energy intake).

Expected intake = Schofield BMR x step-based PAL + energy equivalent of the weight trend (+/-90 d of anchor).
This is the table paper2_pipeline.py reads as INPUTS['report'] (column report_ratio).

Inputs
  DuckDB tables     weight (USER_ID, DAY, WEIGHT)
  Paper 1 outputs   none
  Paper 2 tables    paper2_cohort.parquet (USER_ID, anchor_date, diet_ok)
                    paper2_logging_quality.parquet (bmr_schofield, kcal_complete_median, ei_bmr_ratio, logging_tier)
                    lifestyle_features.parquet (steps_mean)

"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P
import numpy as np, pandas as pd

# cell 222: diet-eligible cohort, registered in DuckDB as `coh`
coh = pd.read_parquet(P.inp('paper2_cohort.parquet'), columns=['USER_ID', 'anchor_date', 'diet_ok'])
coh = coh[coh.diet_ok]
con = P.connect()
con.register('coh', coh)

# cells 227, 245: lifestyle steps and logging-quality table
lf = pd.read_parquet(P.inp('lifestyle_features.parquet'), columns=['USER_ID', 'steps_mean'])
lq2 = pd.read_parquet(P.inp('paper2_logging_quality.parquet'))

# cell 246: weight trend within +/-90 d of the anchor date (>=2 weights spanning >=14 d)
Wt = con.execute("""select w.USER_ID, w.DAY, w.WEIGHT from weight w join coh c using(USER_ID)
where abs(date_diff('day',w.DAY,c.anchor_date::date))<=90 and w.WEIGHT>0""").df()
con.close()
# Not in the session: pin the row order (user-days are unique) so np.polyfit is bit-reproducible run to run. The
# session's join order was unspecified, so its slopes carry ~1e-14 kg/d floating-point noise that cannot be replayed.
Wt = Wt.sort_values(['USER_ID', 'DAY'], kind='stable').reset_index(drop=True)
assert not Wt.duplicated(['USER_ID', 'DAY']).any()
Wt['t']= (pd.to_datetime(Wt.DAY) - pd.Timestamp('2020-01-01')).dt.days


def slope(g):
    if len(g) < 2 or g.t.max() - g.t.min() < 14:
        return pd.Series(dict(n_w=len(g), span=g.t.max() - g.t.min(), slope=np.nan))
    b = np.polyfit(g.t, g.WEIGHT, 1)[0]
    return pd.Series(dict(n_w=len(g), span=g.t.max() - g.t.min(), slope=b))


WS = Wt.groupby('USER_ID').apply(slope).reset_index()
lbs = Wt.WEIGHT.median() > 100  # weights stored in pounds?
WS['slope_kg_d'] = WS.slope * (0.4536 if lbs else 1)
print('units lb?', lbs, '| people with weight slope:', int(WS.slope.notna().sum()))

E = lq2[['USER_ID', 'bmr_schofield', 'kcal_complete_median', 'ei_bmr_ratio', 'logging_tier']] \
    .merge(lf[['USER_ID', 'steps_mean']], on='USER_ID', how='left') \
    .merge(WS[['USER_ID', 'slope_kg_d']], on='USER_ID', how='left')
E['PAL'] = pd.cut(E.steps_mean, [-1, 5000, 7500, 10000, 1e9], labels=[1.40, 1.55, 1.65, 1.80]).astype(float).fillna(1.55)
E['TEE'] = E.bmr_schofield * E.PAL
E['wchg_kcal_d'] = (7700 * E.slope_kg_d).clip(-1000, 1000)
E['exp_EI'] = E.TEE + E.wchg_kcal_d.fillna(0)
E['report_ratio'] = E.kcal_complete_median / E.exp_EI
E['delta_kcal'] = E.exp_EI - E.kcal_complete_median
E['has_wt'] = E.slope_kg_d.notna()

assert len(E) == len(lq2) and E.USER_ID.is_unique
print('n with ratio', int(E.report_ratio.notna().sum()), 'with weight slope', int(E[E.report_ratio.notna()].has_wt.sum()))
print('share ratio <0.7', round((E.report_ratio < 0.7).mean(), 3), ' 0.7-1.3', round(E.report_ratio.between(0.7, 1.3).mean(), 3),
      ' >1.3', round((E.report_ratio > 1.3).mean(), 3))

# cell 247
E.to_csv(P.out('energy_reporting_estimates.csv'), index=False)
print('wrote', P.out('energy_reporting_estimates.csv'), E.shape)
