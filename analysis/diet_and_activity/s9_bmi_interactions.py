"""Sensitivity analysis for Supplementary Table S9. Run with the repo's lib/run_script.py.

The rows contain HC3 estimates and Wald CIs on the log outcome scale. An interaction
is the change in slope per 5 percentage points of energy for each one-SD higher
activity score. Whole plant is the omitted share. Each fit uses its available outcome.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

# Reuse the exact sample, outcome names, covariates and composite exposure from Paper 2.
root = Path(REPO_ROOT)
common_file = root / "lib" / "common.py"
exec(compile(common_file.read_text(), str(common_file), "exec"), globals())
markers = {k: v for k, v in OUTCOMES.items() if v.startswith("ln_")}
assert len(markers) == 8
with_bmi = S.dropna(subset=["bmi"])
blocks = []
for label, sample, additional in [
    ("primary", S, ""),
    ("matched", with_bmi, ""),
    ("adjusted", with_bmi, "+bmi"),
]:
    records = []
    for marker, column in markers.items():
        df = sample.dropna(subset=[column])
        fit = hc3(f"{column} ~ {MAINF}+rf5:act+an5:act{additional}", df)
        assert fit.nobs == len(df), "Unexpected loss of observations"
        ci = fit.conf_int()
        for term in ["rf5:act", "an5:act"]:
            records.append(dict(analysis=label, outcome=marker, n=int(fit.nobs),
                                term=term, b=fit.params[term], p=fit.pvalues[term],
                                lo=ci.loc[term, 0], hi=ci.loc[term, 1]))
    block = pd.DataFrame(records)
    assert len(block) == 16
    block["q"] = multipletests(block.p, method="fdr_bh")[1]
    blocks.append(block)

# Match both the labels and the signed estimates, including every reported interval.
def by_test(frame):
    return frame.set_index(["outcome", "term"], verify_integrity=True).sort_index()

saved = by_test(pd.read_csv(root / "results/locked/interactions_prespecified.csv"))
check = by_test(blocks[0])
pd.testing.assert_index_equal(saved.index, check.index)
fields = ["n", "b", "lo", "hi", "p", "q"]
np.testing.assert_allclose(saved[fields], check[fields], rtol=1e-6, atol=1e-9)
pd.testing.assert_series_equal(by_test(blocks[1]).n, by_test(blocks[2]).n)
result = pd.concat(blocks, ignore_index=True)
result.to_csv("s9_bmi.csv", index=False)
print(result[(result.outcome == "Fasting insulin") & (result.term == "an5:act")].to_string(index=False))
