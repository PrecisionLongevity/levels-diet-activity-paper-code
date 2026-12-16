"""Energy-weighted sample of 300 distinct logged food item names (Supplementary Methods 5, Table S13).

Draws 300 distinct normalized item names without replacement with probability proportional to total
logged energy across complete days in the analytic sample S (n = 2,641; fixed seed 20261114).

The release verifies the sampling step in memory and exports only the sample count.
The existing restricted coding sheet is separately supplied for analysis a11.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

exec(compile(open(os.path.join(REPO_ROOT, "lib", "common.py")).read(), "lib/common.py", "exec"), globals())

ids_s = set(S.USER_ID)
items_s = it[it.USER_ID.isin(ids_s)]
item_energy = items_s.groupby("nm").kcal.sum()

rng = np.random.default_rng(20261114)
probs = (item_energy / item_energy.sum()).values
picked = rng.choice(item_energy.index.values, size=300, replace=False, p=probs)
assert len(set(picked)) == 300

print("Classification sample size", len(picked))
