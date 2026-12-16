"""Build shape_participants.parquet: per-participant spike-shape measures (recovery time, width, upslope, rise, decline).

Every spike measure comes from Paper 1 script 184 (spike width check), imported unchanged: same rise-30 detector as
scripts 96/97, same eligible days (>=192 searchable 5-min cells), participant value = mean over resolved spikes on
eligible days, NaN unless >=5 eligible days and >=5 resolved spikes (script 97 MIN_DAYS / MIN_RES).

Inputs
  DuckDB (P.connect()): glucose_readings (USER_ID, TS, VALUE), queried per 300-person batch by script 96
    raw_day_query() against the registered dense-day selection.
  Paper 1 helpers (P.paper1_repo()):
    scripts/metabolic_phenotyping/184_spike_width_check.py  (extract, add_shape, aggregate, MEASURES); it loads
    scripts/postprandial_response/97_spike_facets_meal_anchored.py (day_events, MIN_DAYS, MIN_RES), which loads
    scripts/postprandial_response/96_carletti_spike_replication.py (raw_day_query) and _spike_analysis.py (detector).
  Paper 1 outputs (P.paper1_output()):
    postprandial_response/_cache/spike_daily.parquet   (USER_ID, DAY: dense person-days)
        <- scripts/postprandial_response/96_carletti_spike_replication.py
    canonical_panel/canonical_lab_cgm_panel.csv        (USER_ID, no_diabetes_range, tz_offset_hours)
        <- scripts/canonical_panel/build_canonical_lab_cgm_panel.py
  Upstream Paper 2 tables: none.

Output (P.out): shape_participants.parquet, 7,930 rows (no-diabetes-range lab cohort) x 10 columns
  USER_ID, n_eligible_days, n_resolved, all_clearance, spike_width, upslope_half_time, rise_time, decline_rate,
  spike_width_contiguous, decline_rate_nominal.


"""
import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P  # noqa: E402

t0 = time.time()
ROOT = P.paper1_repo()
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location('m184', ROOT / 'scripts/metabolic_phenotyping/184_spike_width_check.py')
m184 = importlib.util.module_from_spec(spec); sys.modules['m184'] = m184; spec.loader.exec_module(m184)

PUB = P.paper1_output()
daily = pd.read_parquet(PUB / 'postprandial_response/_cache/spike_daily.parquet', columns=['USER_ID', 'DAY'])
Pp = pd.read_csv(PUB / 'canonical_panel/canonical_lab_cgm_panel.csv', low_memory=False)
pan = Pp[Pp.no_diabetes_range == True].copy()  # noqa: E712  (as in the session)
days = daily.merge(pan[['USER_ID', 'tz_offset_hours']], on='USER_ID'); days['DAY'] = pd.to_datetime(days.DAY)

with P.connect() as c:
    E, Dd, bad = m184.extract(c, days, pan.USER_ID.to_numpy())
print('person-days where the shape extractor disagrees with script 97 day_events():', bad)
assert bad == 0, 'spike extraction no longer reproduces script 97 day_events()'

Pn = m184.aggregate(m184.add_shape(E), Dd, m184.MEASURES)
assert Pn.USER_ID.is_unique
Pn.to_parquet(P.out('shape_participants.parquet'))
print('done', Pn.shape, round(time.time() - t0), 's')
