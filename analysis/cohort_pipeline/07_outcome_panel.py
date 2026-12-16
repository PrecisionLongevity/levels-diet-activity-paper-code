"""Build outcome_panel.parquet: the Paper 2 expanded outcome panel (SAP amendment A1.3), one row per diet-cohort participant.

Cross-sectional; labs at the anchor draw.

Lab rule (identical to the Paper 1 canonical panel and to the v1 outcomes in biomarker_phenotypes):
  * rows normalised by Paper 1 `scripts/shared/lab_normalization.normalize_labs` (explicit unit whitelist,
    validity bounds, daily median, insulin before 2023-03-01 excluded). The canonical whitelist entries are used
    unchanged; whitelist/bounds entries are ADDED only for analytes the canonical panel does not carry.
  * per analyte, the non-missing daily value nearest the anchor draw within +/-7 days (ties -> earlier);
    `<col>_offset_days` is kept (0 = same calendar day as the anchor HbA1c draw).
  * derived indices use same-day input pairs: HOMA-IR = glucose x insulin / 405; TG/HDL; non-HDL = TC - HDL;
    omega-3 index = EPA + DHA (% of RBC fatty acids by weight).

Inputs
  DuckDB (P.connect()): labs (USER_ID, RAW_TYPE, TYPE, DRAW_DATE, VALUE, UNIT), biomarker_map (raw_type, canonical_type)
  Paper 1 helpers (P.paper1_repo()): scripts/shared/lab_normalization.py (UNIT_TRANSFORMS, BOUNDS, normalize_labs);
    scripts/canonical_panel/_window_features.py (DERIVED_SPECS bounds for HOMA-IR and TG/HDL, which it takes from
    scripts/sugimoto_replication/01_sugimoto_preventive_analysis.py)
  Upstream Paper 2 tables (P.inp): paper2_cohort.parquet (USER_ID, diet_ok, anchor_date);
    biomarker_phenotypes.parquet (a1c, cbs_dietref, cbs_cc5_dietref, cbs_n_components, hscrp_le10, hscrp_gt10,
    plus the v1 lab outcomes used for the reconciliation check)

Outputs (P.out)
  outcome_panel.parquet               participant-level, 3973 rows x 57 columns (diet_ok participants), USER_ID unique
  outcome_panel_inventory.csv         aggregate: n / same-day n / distribution per registry outcome
  outcome_panel_reconciliation.csv    aggregate: panel vs biomarker_phenotypes presence/value mismatch counts
  outcome_panel_audit.json            aggregate: normalize_labs row counts + biomarker_map/TYPE disagreement count


"""
import sys, json
from pathlib import Path

import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P  # noqa: E402

REPO = P.paper1_repo()
sys.path[:0] = [str(REPO), str(REPO / 'scripts'), str(REPO / 'scripts/canonical_panel')]
import shared.lab_normalization as LN          # noqa: E402
import _window_features as wf                  # noqa: E402

BAND = 7
CANON = ['fasting_glucose', 'fasting_insulin', 'triglycerides', 'hdl_cholesterol', 'ldl_cholesterol',
         'total_cholesterol', 'apo_b', 'hscrp', 'uric_acid', 'alt', 'ast']
# --- additions for analytes outside the canonical panel (no magnitude-based unit inference) ---
U = lambda keys, m=1.0: {k: (m, 0.0) for k in keys}
NEW_TRANSFORMS = {
    'alkaline_phosphatase': U(['u/l', 'iu/l', 'unit/l', 'units/l', 'iunit/l']),
    'egfr_creatinine': U(['ml/min/1.73m2', 'ml/min/1.73', 'ml/min/1.73m²', 'ml/min/{1.73_m2}', 'ml/min/1.73m^2',
                          'ml/min/1.73sqm', 'ml/min/1.73m*2']),          # unindexed 'ml/min' excluded
    'ggt': U(['u/l', 'iu/l']),
    'ferritin': U(['ng/ml', 'ug/l', 'mcg/l']),
    'vitamin_d': {**U(['ng/ml']), 'nmol/l': (1 / 2.496, 0.0)},          # pg/mL (likely 1,25-(OH)2D) excluded
    'homocysteine': U(['umol/l']),
    'epa': U(['%bywt', '%', 'wt%']),
    'dha': U(['%bywt', '%', 'wt%']),
    'lipoprotein_a': U(['nmol/l']),        # mg/dL not convertible to nmol/L without isoform info -> excluded
    'non_hdl_cholesterol': U(['mg/dl', 'mg/dl(calc)']) | {'mmol/l': (38.67, 0.0)},  # measured; QC only
}
NEW_BOUNDS = {'alkaline_phosphatase': (10, 1000), 'egfr_creatinine': (5, 200), 'ggt': (1, 1000),
              'ferritin': (1, 5000), 'vitamin_d': (3, 200), 'homocysteine': (1, 100), 'epa': (0.05, 20),
              'dha': (0.05, 20), 'lipoprotein_a': (1, 1000), 'non_hdl_cholesterol': (10, 700)}
NEW = list(NEW_TRANSFORMS)

# outcome registry: name -> (tier, transform, favourable sign (+1 lower better, -1 higher better), unit, label)
REGISTRY = {
    'cbs_dietref':        ('primary', 'none', 1, 'z units', 'CBS (>=4 of 6 components)'),
    'fasting_insulin':    ('core', 'log', 1, 'uIU/mL', 'Fasting insulin'),
    'triglycerides':      ('core', 'log', 1, 'mg/dL', 'Triglycerides'),
    'apo_b':              ('core', 'log', 1, 'mg/dL', 'ApoB'),
    'uric_acid':          ('core', 'log', 1, 'mg/dL', 'Uric acid'),
    'a1c':                ('core', 'log', 1, '%', 'HbA1c'),
    'ldl_cholesterol':    ('lipid_glucose', 'log', 1, 'mg/dL', 'LDL-C'),
    'hdl_cholesterol':    ('lipid_glucose', 'log', -1, 'mg/dL', 'HDL-C'),
    'total_cholesterol':  ('lipid_glucose', 'log', 1, 'mg/dL', 'Total cholesterol'),
    'non_hdl_cholesterol':('lipid_glucose', 'log', 1, 'mg/dL', 'Non-HDL-C (TC - HDL)'),
    'tg_hdl_ratio':       ('lipid_glucose', 'log', 1, 'ratio', 'TG/HDL'),
    'fasting_glucose':    ('lipid_glucose', 'log', 1, 'mg/dL', 'Fasting glucose'),
    'homa_ir':            ('lipid_glucose', 'log', 1, 'index', 'HOMA-IR'),
    'hscrp_le10':         ('inflammation', 'log', 1, 'mg/L', 'hsCRP (<=10 mg/L)'),
    'alt':                ('liver_kidney', 'log', 1, 'U/L', 'ALT'),
    'ast':                ('liver_kidney', 'log', 1, 'U/L', 'AST'),
    'alkaline_phosphatase': ('liver_kidney', 'log', 1, 'U/L', 'ALP'),
    'egfr_creatinine':    ('liver_kidney', 'none', -1, 'mL/min/1.73m2', 'eGFR (creatinine, lab-reported)'),
    'ggt':                ('small_panel', 'log', 1, 'U/L', 'GGT'),
    'ferritin':           ('small_panel', 'log', 1, 'ng/mL', 'Ferritin'),
    'vitamin_d':          ('small_panel', 'log', -1, 'ng/mL', '25-OH vitamin D'),
    'homocysteine':       ('small_panel', 'log', 1, 'umol/L', 'Homocysteine'),
    'omega3_index':       ('intake_validation', 'none', -1, '% RBC FA', 'Omega-3 index (EPA+DHA)'),
    'lipoprotein_a':      ('negative_control', 'log', 1, 'nmol/L', 'Lp(a)'),
}


def day_number(s):
    return (pd.to_datetime(s) - pd.Timestamp('1970-01-01')).dt.days


def nearest(anchors, wide, cols, band=BAND):
    m = anchors[['USER_ID', 'anchor_date']].merge(wide, on='USER_ID', how='inner')
    m['offset_days'] = day_number(m.DRAW_DATE) - day_number(m.anchor_date)
    m = m[m.offset_days.abs() <= band].assign(ao=lambda x: x.offset_days.abs())
    m = m.sort_values(['USER_ID', 'ao', 'DRAW_DATE'], kind='stable')
    out = anchors[['USER_ID']].copy()
    for c in cols:
        p = m.loc[m[c].notna()].drop_duplicates('USER_ID')[['USER_ID', c, 'offset_days']]
        out = out.merge(p.rename(columns={'offset_days': c + '_offset_days'}), on='USER_ID', how='left')
    return out


def build(cohort_path, bio_path):
    LN.UNIT_TRANSFORMS.update({k: v for k, v in NEW_TRANSFORMS.items() if k not in LN.UNIT_TRANSFORMS})
    LN.BOUNDS.update({k: v for k, v in NEW_BOUNDS.items() if k not in LN.BOUNDS})
    con = P.connect()
    # canonical type: biomarker_map where the raw type is mapped, else labs.TYPE (checked identical where mapped)
    raw = con.execute("""SELECT l.USER_ID, COALESCE(m.canonical_type, l.TYPE) AS TYPE, l.DRAW_DATE, l.VALUE, l.UNIT,
                                (m.canonical_type IS NOT NULL AND m.canonical_type <> l.TYPE) AS map_disagrees
                         FROM labs l LEFT JOIN biomarker_map m ON l.RAW_TYPE = m.raw_type""").fetchdf()
    con.close()
    n_map_disagree = int(raw.map_disagrees.sum())
    names = list(LN.BOUNDS)
    raw = raw[raw.TYPE.isin(names)].drop(columns='map_disagrees')
    daily, _, audit = LN.normalize_labs(raw)
    del raw
    daily = daily[daily.TYPE != 'a1c']
    daily['DRAW_DATE'] = pd.to_datetime(daily.DRAW_DATE)
    wide = daily.pivot(index=['USER_ID', 'DRAW_DATE'], columns='TYPE', values='value').reset_index()
    wide.columns.name = None
    for a in CANON + NEW:
        if a not in wide:
            wide[a] = np.nan
    wide['homa_ir'] = wide.fasting_glucose * wide.fasting_insulin / 405.0
    wide['tg_hdl_ratio'] = wide.triglycerides / wide.hdl_cholesterol
    wide.loc[~wide.homa_ir.between(*wf.DERIVED_SPECS['HOMA_IR']), 'homa_ir'] = np.nan
    wide.loc[~wide.tg_hdl_ratio.between(*wf.DERIVED_SPECS['TG_HDL_RATIO']), 'tg_hdl_ratio'] = np.nan
    wide['non_hdl_calc'] = wide.total_cholesterol - wide.hdl_cholesterol
    wide.loc[~(wide.non_hdl_calc > 0), 'non_hdl_calc'] = np.nan
    wide['omega3_index'] = wide.epa + wide.dha
    wide = wide.rename(columns={'non_hdl_cholesterol': 'non_hdl_measured'})

    coh = pd.read_parquet(cohort_path)
    coh = coh[coh.diet_ok].copy()
    coh['anchor_date'] = pd.to_datetime(coh.anchor_date)
    cols = CANON + ['homa_ir', 'tg_hdl_ratio', 'non_hdl_calc', 'non_hdl_measured', 'omega3_index'] + \
        [a for a in NEW if a != 'non_hdl_cholesterol']
    out = nearest(coh[['USER_ID', 'anchor_date']], wide, cols)
    out = out.rename(columns={'non_hdl_calc': 'non_hdl_cholesterol',
                              'non_hdl_calc_offset_days': 'non_hdl_cholesterol_offset_days'})
    bio = pd.read_parquet(bio_path).set_index('USER_ID')
    out = out.set_index('USER_ID')
    for c in ['a1c', 'cbs_dietref', 'cbs_cc5_dietref', 'cbs_n_components', 'hscrp_le10', 'hscrp_gt10']:
        out[c] = bio.loc[out.index, c]
    out['hscrp_le10_check'] = out.hscrp.where(out.hscrp <= 10)
    out = out.reset_index()
    # --- reconciliation with biomarker_phenotypes (core and v1 values must match exactly) ---
    rec = []
    for c in ['fasting_insulin', 'triglycerides', 'hdl_cholesterol', 'apo_b', 'uric_acid', 'ldl_cholesterol',
              'fasting_glucose', 'homa_ir', 'tg_hdl_ratio', 'hscrp', 'alt', 'ast']:
        j = out.set_index('USER_ID')[[c]].join(bio[[c]], rsuffix='_bio')
        a, b = j[c], j[c + '_bio']
        rec.append(dict(variable=c, n_panel=int(a.notna().sum()), n_bio=int(b.notna().sum()),
                        presence_mismatch=int((a.isna() != b.isna()).sum()),
                        value_mismatch=int(((a - b).abs() > 1e-9 * np.maximum(1, b.abs())).sum())))
    j = out.hscrp_le10_check.values, out.hscrp_le10.values
    rec.append(dict(variable='hscrp_le10', n_panel=int(np.isfinite(j[0]).sum()), n_bio=int(np.isfinite(j[1]).sum()),
                    presence_mismatch=int((np.isnan(j[0]) != np.isnan(j[1])).sum()),
                    value_mismatch=int((np.abs(j[0] - j[1]) > 1e-9).sum())))
    out = out.drop(columns='hscrp_le10_check')
    audit['n_rows_where_biomarker_map_disagrees_with_TYPE'] = n_map_disagree
    assert out.USER_ID.is_unique and len(out) == len(coh)
    return out, pd.DataFrame(rec), audit


def inventory(panel):
    """n per outcome, unit, transform, same-day share, distribution (aggregate)."""
    rows = []
    for o, (tier, tr, sgn, unit, lab) in REGISTRY.items():
        v = panel[o]; ok = v.notna()
        off = panel.get(o + '_offset_days')
        r = dict(outcome=o, label=lab, tier=tier, unit=unit, transform=tr, favourable='lower' if sgn == 1 else 'higher',
                 n=int(ok.sum()), n_same_day=int((off[ok] == 0).sum()) if off is not None else int(ok.sum()),
                 median=v.median(), p5=v.quantile(.05), p95=v.quantile(.95), min=v.min(), max=v.max())
        if tr == 'log':
            r['n_nonpositive'] = int((v <= 0).sum())
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    panel, rec, audit = build(P.inp('paper2_cohort.parquet'), P.inp('biomarker_phenotypes.parquet'))
    inv = inventory(panel)
    panel.to_parquet(P.out('outcome_panel.parquet'), index=False)
    inv.to_csv(P.out('outcome_panel_inventory.csv'), index=False)
    rec.to_csv(P.out('outcome_panel_reconciliation.csv'), index=False)
    with open(P.out('outcome_panel_audit.json'), 'w') as f:
        json.dump(audit, f, indent=1, default=str)
    print(f'outcome_panel: {panel.shape}')
    print(inv[['outcome', 'tier', 'n', 'n_same_day']].to_string()); print(rec.to_string())
