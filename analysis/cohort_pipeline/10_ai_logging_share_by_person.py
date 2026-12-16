"""Build ai_logging_share_by_person.csv: per-participant share of logged energy entered by AI (text description or photo).

Share = kcal from macro_nutrients items with SOURCE_TYPE in ('ai_describe','image') / kcal from items with a non-NULL
SOURCE_TYPE, over items with 0 < CALORIES <= 3000 logged within +/-90 d of the anchor date.
This is the table paper2_pipeline.py reads as INPUTS['ai_share'].

Inputs
  DuckDB tables     macro_nutrients (USER_ID, TIMESTAMP, SOURCE_TYPE, CALORIES)
  Paper 1 outputs   none
  Paper 2 tables    paper2_cohort.parquet (USER_ID, anchor_date, diet_ok)

"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P
import pandas as pd

# cells 222, 266: diet-eligible cohort, registered in DuckDB as `cohd`
coh = pd.read_parquet(P.inp('paper2_cohort.parquet'), columns=['USER_ID', 'anchor_date', 'diet_ok'])
coh = coh[coh.diet_ok]
con = P.connect()
con.register('cohd', coh[['USER_ID', 'anchor_date']])

# cell 267: per-person energy by AI vs non-AI source. Items with NULL SOURCE_TYPE get ai = NULL and drop out of the pivot.
pp = con.execute("""select m.USER_ID, (m.SOURCE_TYPE in ('ai_describe','image')) ai, count(*) n_items, sum(m.CALORIES) kcal
from macro_nutrients m join cohd c using(USER_ID)
where abs(date_diff('day', cast(m.TIMESTAMP as date), c.anchor_date::date))<=90 and m.CALORIES>0 and m.CALORIES<=3000
group by 1,2""").df()
con.close()
w = pp.pivot_table(index='USER_ID', columns='ai', values='kcal', aggfunc='sum').fillna(0)
w['ai_share'] = w[True] / (w[True] + w[False])
print('per-person AI energy share:', w.ai_share.describe(percentiles=[.1, .25, .5, .75, .9]).round(3).to_dict(),
      ' >50%:', round((w.ai_share > 0.5).mean(), 3))

out = w[['ai_share']].reset_index()
assert out.USER_ID.is_unique and out.ai_share.between(0, 1).all()
out.to_csv(P.out('ai_logging_share_by_person.csv'), index=False)
print('wrote', P.out('ai_logging_share_by_person.csv'), out.shape)
