"""Direct database verification of AI-assisted food logging share (Table S17).

Queries `macro_nutrients` in `levels.duckdb` within +/-90 days of the anchor draw (0 < kcal <= 3,000),
verifies exact numeric identity (`< 1e-9`) with `ai_logging_share_by_person.csv`, and summarizes both
energy-weighted and item-count AI shares (`SOURCE_TYPE IN ('ai_describe', 'image')`).

Output:
  ai_share_definition_check.csv
"""
from __future__ import annotations

import os
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

ai_query = (
    con.sql(
        """
        SELECT m.USER_ID,
               sum(m.CALORIES) AS kcal,
               sum(CASE WHEN m.SOURCE_TYPE IN ('ai_describe', 'image') THEN m.CALORIES ELSE 0 END) AS kcal_ai,
               count(*) AS n,
               sum(CASE WHEN m.SOURCE_TYPE IN ('ai_describe', 'image') THEN 1 ELSE 0 END) AS n_ai
        FROM macro_nutrients m
        JOIN anc a
          ON m.USER_ID = a.USER_ID
         AND m.TIMESTAMP >= a.start
         AND m.TIMESTAMP < a.end
        WHERE m.CALORIES > 0 AND m.CALORIES <= 3000
        GROUP BY 1
        """
    )
    .df()
    .set_index("USER_ID")
)

energy_ai_pct = (ai_query.kcal_ai / ai_query.kcal).reindex(S.USER_ID.values) * 100.0
items_ai_pct = (ai_query.n_ai / ai_query.n).reindex(S.USER_ID.values) * 100.0

assert float((energy_ai_pct / 100.0 - S.set_index("USER_ID").ai_share).abs().max()) < 1e-9

summary_row = lambda label, s: dict(
    measure=label,
    median_pct=round(s.median(), 1),
    q25_pct=round(s.quantile(0.25), 1),
    q75_pct=round(s.quantile(0.75), 1),
    n=len(s),
)

pd.DataFrame([
    summary_row("AI-assisted share of logged energy", energy_ai_pct),
    summary_row("AI-assisted share of logged items", items_ai_pct),
]).to_csv("ai_share_definition_check.csv", index=False)
