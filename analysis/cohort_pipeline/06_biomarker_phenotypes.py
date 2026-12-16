"""Build biomarker_phenotypes.parquet: one row per Paper 2 cohort participant with the Cardiometabolic
Benchmark Score (CBS), its z-scored components, k-means biomarker profiles, and attached Paper 1 CGM phenotypes.

Inputs
  DuckDB: none.
  Paper 1 outputs (P.paper1_output()), with the levels-cgm-paper-code script that writes each:
    canonical_panel/canonical_lab_cgm_panel.csv
        <- scripts/canonical_panel/build_canonical_lab_cgm_panel.py
    postprandial_response/spike_facets/spike_facets_participants.parquet
        <- scripts/postprandial_response/97_spike_facets_meal_anchored.py
    question_specific_populations/_cache/window_mixed_participants.parquet
        <- scripts/postprandial_response/131_question_specific_populations.py
  Upstream Paper 2 tables (P.inp): paper2_cohort.parquet, paper2_logging_quality.parquet, shape_participants.parquet
  Static files: none.

Method
  Labs come from the canonical panel rows with no_diabetes_range true and non-missing mean_glucose and a1c,
  joined 1:1 to the cohort. CBS components (higher = worse): ln fasting insulin, ln TG, -ln HDL, ln ApoB,
  ln uric acid, HbA1c. Each is z-scored against two reference populations (dietref = diet_ok rows, fullref =
  all rows), plus age-decade x sex standardised versions (zas_*). cbs_* = mean of available z over 6 components
  (missing if < 4); cbs_cc5_* = 5-component complete case (no HDL). Biomarker profiles: k-means (k = 2 primary,
  k = 3 alternative; n_init=10, random_state=1) on z_fullref of the 5 core components among complete cases.


"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P

R = P.paper1_output()

# ---- inputs (cell 10, plus window_mixed from cell 5) ----
coh = pd.read_parquet(P.inp('paper2_cohort.parquet'))
lq = pd.read_parquet(P.inp('paper2_logging_quality.parquet'))
shp = pd.read_parquet(P.inp('shape_participants.parquet'))
sf = pd.read_parquet(R / 'postprandial_response/spike_facets/spike_facets_participants.parquet')
wm = pd.read_parquet(R / 'question_specific_populations/_cache/window_mixed_participants.parquet')
pan = pd.read_csv(R / 'canonical_panel/canonical_lab_cgm_panel.csv', low_memory=False)

# ---- lab panel joined to the cohort (cell 11) ----
p = pan[(pan.no_diabetes_range == True) & pan.mean_glucose.notna() & pan.a1c.notna()].copy()
assert set(p.USER_ID) == set(coh.USER_ID), 'canonical-panel analysis rows do not match the Paper 2 cohort'
labs = ['fasting_insulin', 'homa_ir', 'triglycerides', 'hdl_cholesterol', 'tg_hdl_ratio', 'ldl_cholesterol', 'apo_b',
        'hscrp', 'uric_acid', 'alt', 'ast', 'a1c', 'bmi', 'fasting_glucose']
base = coh[['USER_ID', 'anchor_date', 'anchor_year', 'age_bucket', 'sex', 'diet_ok', 'steps_ok', 'sleep_ok', 'multimodal_ok']].merge(
    p[['USER_ID'] + labs + ['mean_glucose', 'mean_night']], on='USER_ID', how='left', validate='1:1')
base = base.merge(lq[['USER_ID', 'logging_tier']], on='USER_ID', how='left')

# ---- CBS components, z-scores, scores (cell 14) ----
df = base.copy()
# transformed components (higher = worse)
df['t_insulin'] = np.log(df.fasting_insulin); df['t_tg'] = np.log(df.triglycerides)
df['t_hdl_neg'] = -np.log(df.hdl_cholesterol); df['t_apob'] = np.log(df.apo_b)
df['t_uric'] = np.log(df.uric_acid); df['t_a1c'] = df.a1c
comp = {'insulin': 't_insulin', 'tg': 't_tg', 'hdl_neg': 't_hdl_neg', 'apob': 't_apob', 'uric': 't_uric', 'a1c': 't_a1c'}
core5 = ['insulin', 'tg', 'apob', 'uric', 'a1c']
# age decade merged (<=20s, 30..60, >=70s); age 0 treated as missing
ag = df.age_bucket.where(df.age_bucket > 0)
df['age_decade'] = pd.cut(ag, [-1, 29.9, 39.9, 49.9, 59.9, 69.9, 200],
                          labels=['<=20s', '30s', '40s', '50s', '60s', '>=70s']).astype(object)
refs = {'dietref': df.diet_ok.astype(bool), 'fullref': pd.Series(True, index=df.index)}
for rn, mask in refs.items():
    for c, t in comp.items():
        mu, sd = df.loc[mask, t].mean(), df.loc[mask, t].std(ddof=1)
        df[f'z_{rn}_{c}'] = (df[t] - mu) / sd
        # age-sex standardised: stratum moments in the reference population; fall back to
        # age-only / sex-only / overall if the stratum is missing or has n < 30
        z = pd.Series(np.nan, index=df.index)
        r = df.loc[mask & df[t].notna()]
        g_as = r.groupby(['age_decade', 'sex'])[t].agg(['mean', 'std', 'size'])
        g_a = r.groupby('age_decade')[t].agg(['mean', 'std', 'size']); g_s = r.groupby('sex')[t].agg(['mean', 'std', 'size'])
        for i in df.index[df[t].notna()]:
            a_, s_ = df.at[i, 'age_decade'], df.at[i, 'sex']
            if pd.notna(a_) and pd.notna(s_) and (a_, s_) in g_as.index and g_as.loc[(a_, s_), 'size'] >= 30: m_, s2 = g_as.loc[(a_, s_), ['mean', 'std']]
            elif pd.notna(a_) and a_ in g_a.index: m_, s2 = g_a.loc[a_, ['mean', 'std']]
            elif pd.notna(s_) and s_ in g_s.index: m_, s2 = g_s.loc[s_, ['mean', 'std']]
            else: m_, s2 = mu, sd
            z[i] = (df.at[i, t] - m_) / s2
        df[f'zas_{rn}_{c}'] = z
for rn in refs:
    for pre, lab in [('z', 'cbs'), ('zas', 'cbs_agesex')]:
        Z = df[[f'{pre}_{rn}_{c}' for c in comp]]
        n = Z.notna().sum(axis=1)
        df[f'{lab}_{rn}'] = Z.mean(axis=1).where(n >= 4)
        Z5 = df[[f'{pre}_{rn}_{c}' for c in core5]]
        df[f'{lab}_cc5_{rn}'] = Z5.mean(axis=1).where(Z5.notna().all(axis=1))
df['cbs_n_components'] = df[[f'z_fullref_{c}' for c in comp]].notna().sum(axis=1)
df['hscrp_gt10'] = (df.hscrp > 10).where(df.hscrp.notna())
df['hscrp_le10'] = df.hscrp.where(df.hscrp <= 10)

# ---- attach Paper 1 CGM phenotypes; clustering matrix (cell 16) ----
df = df.merge(shp[['USER_ID', 'spike_width', 'upslope_half_time', 'all_clearance', 'decline_rate', 'n_eligible_days']]
              .rename(columns={'n_eligible_days': 'shape_n_eligible_days'}), on='USER_ID', how='left', validate='1:1')
df = df.merge(sf[['USER_ID', 'all_frequency', 'all_size', 'n_eligible_days']]
              .rename(columns={'all_frequency': 'spike_frequency', 'all_size': 'spike_size', 'n_eligible_days': 'facet_n_eligible_days'}),
              on='USER_ID', how='left', validate='1:1')
df = df.merge(wm[['USER_ID', 'acs', 'ucs', 'n_meals', 'carb_sd', 'slope_se_ols']]
              .rename(columns={'acs': 'carb_sensitivity', 'ucs': 'carb_sensitivity_unadjusted', 'n_meals': 'carb_n_meals',
                               'carb_sd': 'carb_sd_g', 'slope_se_ols': 'carb_slope_se'}), on='USER_ID', how='left', validate='1:1')
X_ids = df.index[df[[f'z_fullref_{c}' for c in core5]].notna().all(axis=1)]
X = df.loc[X_ids, [f'z_fullref_{c}' for c in core5]].to_numpy()

# ---- k-means profiles (cell 17 reference labels, cell 19) ----
def fitpred_kmeans(k, Xfit, Xall, seed):
    return KMeans(k, n_init=10, random_state=seed).fit(Xfit).predict(Xall)
refl = {('kmeans', k): fitpred_kmeans(k, X, X, 1) for k in (2, 3)}
zc5 = [f'z_fullref_{c}' for c in core5]
for k in (2, 3):
    df[f'_bp{k}'] = pd.Series(refl[('kmeans', k)], index=X_ids)

# ---- profile names and k=2 assignment margin (cell 20) ----
m2 = df.groupby('_bp2').cbs_cc5_fullref.mean().sort_values()
lab2 = {m2.index[0]: ('BP2-1', 'Favourable (below-average insulin, TG, ApoB, urate, HbA1c)'),
        m2.index[1]: ('BP2-2', 'Adverse insulin-lipid (above-average on all five markers)')}
# k3: identify by pattern
g3 = df.groupby('_bp3')[zc5].mean()
fav = g3.mean(axis=1).idxmin(); adv = g3['z_fullref_insulin'].idxmax(); apo = [i for i in g3.index if i not in (fav, adv)][0]
lab3 = {fav: ('BP3-1', 'Favourable (low on all markers)'), apo: ('BP3-2', 'ApoB-urate elevated, insulin-normal'),
        adv: ('BP3-3', 'Hyperinsulinaemic-hypertriglyceridaemic (globally adverse)')}
df['biomarker_profile'] = df._bp2.map(lambda v: lab2[v][0] if pd.notna(v) else np.nan)
df['biomarker_profile_name'] = df._bp2.map(lambda v: lab2[v][1] if pd.notna(v) else np.nan)
df['biomarker_profile_k3'] = df._bp3.map(lambda v: lab3[v][0] if pd.notna(v) else np.nan)
df['biomarker_profile_k3_name'] = df._bp3.map(lambda v: lab3[v][1] if pd.notna(v) else np.nan)
km2 = KMeans(2, n_init=10, random_state=1).fit(X); assert adjusted_rand_score(km2.labels_, refl[('kmeans', 2)]) == 1
d = km2.transform(X); df.loc[X_ids, 'biomarker_profile_margin'] = np.abs(d[:, 0] - d[:, 1])

# ---- finalise and write (cell 21) ----
df['biomarker_profile_status'] = np.where(df.biomarker_profile.notna(), 'profiled', 'not_profiled_incomplete_core5')
out = df.drop(columns=[c for c in df.columns if c.startswith(('t_', '_bp'))])
out = out.rename(columns={'mean_glucose': 'cgm_mean_glucose', 'mean_night': 'cgm_mean_night'})
assert len(out) == 7930 and out.USER_ID.is_unique
out.to_parquet(P.out('biomarker_phenotypes.parquet'), index=False)
print('wrote', P.out('biomarker_phenotypes.parquet'), out.shape,
      '| profiled', int(out.biomarker_profile.notna().sum()), '| k2', out.biomarker_profile.value_counts().to_dict(),
      '| k3', out.biomarker_profile_k3.value_counts().to_dict())
