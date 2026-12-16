# NHANES replication of Levels diet-axis (PCA of 29 food-group energy shares), carbohydrate-restriction and activity associations.
# Cycles 2005-2016. Reuses sections B-C (recall items + FNDDS -> 29-group classification) of nhanes_crp_pipeline.py.
# Caller sets: CRP_SRC, PROJ_PATH (levels_diet_axis_projection.csv), LREF_PATH (levels_reference_diet_axes.csv).
import os, re, numpy as np, pandas as pd
from scipy import stats
P = 'nhanes'
CYC = {'D': 2005, 'E': 2007, 'F': 2009, 'G': 2011, 'H': 2013, 'I': 2015}
FPEDV = {'D': '0506', 'E': '0708', 'F': '0910', 'G': '1112', 'H': '1314', 'I': '1516'}
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); LOG.append(s); print(s)
def rd(f, s):
    p = f'{P}/{f}_{s}.xpt'
    return pd.read_sas(p, format='xport', encoding='latin1') if os.path.exists(p) else None
def pick(df, cols): return df[[c for c in cols if c in df.columns]] if df is not None else pd.DataFrame({'SEQN': []})
kw = lambda p: re.compile(p, re.I)
DMRX = kw(r'METFORMIN|INSULIN|GLIPIZIDE|GLYBURIDE|GLIMEPIRIDE|PIOGLITAZONE|ROSIGLITAZONE|SITAGLIPTIN|SAXAGLIPTIN|LINAGLIPTIN|ALOGLIPTIN|EXENATIDE|LIRAGLUTIDE|DULAGLUTIDE|SEMAGLUTIDE|CANAGLIFLOZIN|DAPAGLIFLOZIN|EMPAGLIFLOZIN|REPAGLINIDE|NATEGLINIDE|ACARBOSE|MIGLITOL|CHLORPROPAMIDE|TOLBUTAMIDE|TOLAZAMIDE|PRAMLINTIDE|GLICLAZIDE')
LIPRX = kw(r'STATIN|EZETIMIBE|FENOFIBR|GEMFIBROZIL|NIACIN|COLESEVELAM|COLESTIPOL|CHOLESTYRAMINE|EVOLOCUMAB|ALIROCUMAB')
GPAQ = ['PAQ650', 'PAQ655', 'PAD660', 'PAQ665', 'PAQ670', 'PAD675', 'PAQ635', 'PAQ640', 'PAD645']

# ---------------- A. sample ----------------
rows, avail = [], {}
for s, yr in CYC.items():
    demo = pick(rd('DEMO', s), ['SEQN', 'RIDAGEYR', 'RIAGENDR', 'RIDRETH1', 'SDMVSTRA', 'SDMVPSU', 'RIDEXPRG', 'RIDSTATR'])
    tri = pick(rd('TRIGLY', s), ['SEQN', 'WTSAF2YR', 'LBXTR', 'LBDLDL'] + (['LBXAPB'] if s == 'D' else []))
    apo = pick(rd('APOB', s), ['SEQN', 'LBXAPB']) if s != 'D' else pd.DataFrame({'SEQN': []})
    hdl = pick(rd('HDL', s), ['SEQN', 'LBDHDD'])
    glu = pick(rd('GLU', s), ['SEQN', 'LBXGLU', 'LBXIN'])
    ins = pick(rd('INS', s), ['SEQN', 'LBXIN'])
    if 'LBXIN' in ins.columns and 'LBXIN' in glu.columns: glu = glu.drop(columns='LBXIN')
    ghb = pick(rd('GHB', s), ['SEQN', 'LBXGH'])
    if s == 'I' and rd('HSCRP', s) is not None: crp = rd('HSCRP', s)[['SEQN', 'LBXHSCRP']].rename(columns={'LBXHSCRP': 'crp_mgL'})
    elif rd('CRP', s) is not None: c = rd('CRP', s); crp = c[['SEQN']].assign(crp_mgL=c.LBXCRP * 10)
    else: crp = pd.DataFrame({'SEQN': [], 'crp_mgL': []})
    diq = rd('DIQ', s); oral = [c for c in ['DIQ070', 'DID070'] if c in diq]
    diq = diq[['SEQN', 'DIQ010', 'DIQ050'] + oral].rename(columns={oral[0]: 'DIQ070'})
    bmx = pick(rd('BMX', s), ['SEQN', 'BMXBMI'])
    rx = rd('RXQ_RX', s); rx['RXDDRUG'] = rx.RXDDRUG.astype(str)
    rxp = rx.groupby('SEQN').RXDDRUG.agg(lambda x: ' | '.join(x)).reset_index()
    rxp['dm_med'] = rxp.RXDDRUG.str.contains(DMRX); rxp['lipid_med'] = rxp.RXDDRUG.str.contains(LIPRX)
    t1 = pick(rd('DR1TOT', s), ['SEQN', 'DR1DRSTZ', 'DR1TKCAL', 'DR1TCARB', 'WTDRD1'])
    t2 = pick(rd('DR2TOT', s), ['SEQN', 'DR2DRSTZ', 'DR2TKCAL', 'DR2TCARB'])
    paq = rd('PAQ', s)
    pa_cols = [c for c in GPAQ + ['PAD440', 'PAD460'] if paq is not None and c in paq.columns]
    avail[s] = dict(apob=('LBXAPB' in tri.columns) or ('LBXAPB' in apo.columns), hdl='LBDHDD' in hdl.columns, glucose='LBXGLU' in glu.columns,
                    insulin=('LBXIN' in ins.columns) or ('LBXIN' in glu.columns), crp=len(crp) > 0, gpaq=all(c in pa_cols for c in GPAQ),
                    muscle_strengthening=[c for c in ['PAD440', 'PAD460'] if c in pa_cols])
    d = demo
    for o in [tri, apo, hdl, glu, ins, ghb, crp, diq, bmx, rxp[['SEQN', 'dm_med', 'lipid_med']], t1, t2, pick(paq, ['SEQN'] + pa_cols)]:
        if len(o.columns) > 1: d = d.merge(o, on='SEQN', how='left')
    d['cycle'] = s; d['cycle_year'] = yr; rows.append(d)
A = pd.concat(rows, ignore_index=True)
for c in ['dm_med', 'lipid_med']: A[c] = A[c].fillna(False).astype(bool)
log('availability by cycle:', avail)
A['day1_ok'] = A.DR1DRSTZ == 1; A['day2_ok'] = A.DR2DRSTZ == 1
flow = []; m = pd.Series(True, index=A.index)
def step(lbl, cond):
    global m; m = m & cond; flow.append((lbl, int(m.sum())))
step('MEC-examined, 2005-2016', A.RIDSTATR == 2)
step('Age 20-79', A.RIDAGEYR.between(20, 79))
step('Not pregnant', A.RIDEXPRG.ne(1))
step('No diagnosed diabetes (DIQ010=1)', A.DIQ010.ne(1))
step('No insulin / diabetic pills / glucose-lowering drug (DIQ050, DIQ070|DID070, RXQ_RX)', ~((A.DIQ050 == 1) | (A.DIQ070 == 1) | A.dm_med))
step('HbA1c measured and <6.5%', A.LBXGH < 6.5)
step('>=1 reliable 24-h recall (DRxDRSTZ=1)', A.day1_ok | A.day2_ok)
A['elig'] = m

# ---------------- B-C. items + 29-group classification (from nhanes_crp_pipeline.py) ----------------
_src = open(CRP_SRC).read()
exec(_src[_src.find('# ---------------- B.'):_src.find('# ---------------- D.')])

# ---------------- D. axis scores ----------------
PJ = pd.read_csv(PROJ_PATH); GRP = list(PJ.food_group)
assert set(GRP) <= set(U.g29.unique()) | set(GRP), 'group names'
missing_groups = sorted(set(GRP) - set(U.g29.unique())); log('Levels groups with no NHANES food code:', missing_groups)
mapped = I[I.g29 != 'unmapped']
DK = mapped.pivot_table(index=['SEQN', 'day'], columns='g29', values='kcal', aggfunc='sum', fill_value=0).reindex(columns=GRP, fill_value=0)
mu_, sd_ = PJ.set_index('food_group').levels_mean_pctE, PJ.set_index('food_group').levels_sd_pctE
L1, L2 = PJ.set_index('food_group').loading_PC1_quality, PJ.set_index('food_group').loading_PC2_source
def axes(K):
    pct = 100 * K.div(K.sum(1).where(K.sum(1) > 0), axis=0)
    z = (pct - mu_) / sd_
    return pd.DataFrame({'PC1_quality': (z * L1).sum(1), 'PC2_source': (z * L2).sum(1)}, index=K.index).where(K.sum(1) > 0)
AX_day = axes(DK).reset_index()
AX_mean = axes(DK.groupby('SEQN').sum())                                    # pooled energy share over available recall days
AX_d1 = AX_day[AX_day.day == 1].set_index('SEQN')[['PC1_quality', 'PC2_source']]
unm = I.assign(u=I.g29.eq('unmapped') * I.kcal).groupby('SEQN')[['u', 'kcal']].sum()
log('unmapped energy share excluded from denominator (pooled):', round(float(unm.u.sum() / unm.kcal.sum()), 4))
# reliability among two-day respondents (one-way ICC, unweighted)
two = AX_day.pivot_table(index='SEQN', columns='day', values=['PC1_quality', 'PC2_source']).dropna()
def icc1(x):
    n = len(x); k = 2; gm = x.mean(); msb = k * ((x.mean(1) - gm) ** 2).sum() / (n - 1); msw = ((x - x.mean(1, keepdims=True)) ** 2).sum() / (n * (k - 1))
    return (msb - msw) / (msb + (k - 1) * msw)
REL = []
for ax in ['PC1_quality', 'PC2_source']:
    x = two[ax][[1, 2]].values; r1 = icc1(x); sb2 = 2 * r1 / (1 + r1)
    REL.append(dict(axis=ax, n_two_day=len(x), icc_day1_day2=r1, pearson_day1_day2=np.corrcoef(x.T)[0, 1], spearman_brown_2day=sb2))
REL = pd.DataFrame(REL).set_index('axis')

# ---------------- E. analysis frame ----------------
EN = I.groupby(['SEQN', 'day']).kcal.sum().unstack()
D0 = A.copy()
D0 = D0.merge(AX_mean.add_suffix('_mean').reset_index(), on='SEQN', how='left').merge(AX_d1.add_suffix('_day1').reset_index(), on='SEQN', how='left')
D0['kcal_mean'] = D0.SEQN.map(EN.mean(1)); D0['kcal_day1'] = D0.SEQN.map(EN[1]) if 1 in EN else np.nan
D0['ndays'] = D0.SEQN.map(EN.notna().sum(1))
D0['female'] = (D0.RIAGENDR == 2).astype(float)
def plaus(k): return np.where(D0.female == 1, k.between(500, 5000), k.between(800, 8000))
D0['ok_mean'] = D0.elig & D0.kcal_mean.notna() & plaus(D0.kcal_mean) & D0.PC1_quality_mean.notna()
D0['ok_day1'] = D0.elig & D0.day1_ok & D0.kcal_day1.notna() & plaus(D0.kcal_day1) & D0.PC1_quality_day1.notna()
D0['age_c'] = (D0.RIDAGEYR - 50) / 10; D0['age2'] = D0.age_c ** 2; D0['bmi'] = D0.BMXBMI
D0['psu'] = D0.SDMVSTRA.astype(int).astype(str) + '_' + D0.SDMVPSU.astype(int).astype(str)
# reliability of the measure used (mean of k available days)
kk = D0.loc[D0.ok_mean, 'ndays']
for ax in REL.index:
    r1 = REL.loc[ax, 'icc_day1_day2']
    REL.loc[ax, 'reliability_mean_of_available_days'] = float(np.mean(kk * r1 / (1 + (kk - 1) * r1)))
    REL.loc[ax, 'reliability_day1_only'] = r1
OUT = {'apob': ('LBXAPB', 'fasting', 'ApoB'), 'ldl': ('LBDLDL', 'fasting', 'LDL-C'), 'hdl': ('LBDHDD', 'mec', 'HDL-C'), 'tg': ('LBXTR', 'fasting', 'Triglycerides'),
       'insulin': ('LBXIN', 'fasting', 'Fasting insulin'), 'glucose': ('LBXGLU', 'fasting', 'Fasting glucose'), 'hba1c': ('LBXGH', 'mec', 'HbA1c'),
       'crp': ('crp_mgL', 'crp', 'hsCRP')}
LIPIDS = ['apob', 'ldl', 'hdl', 'tg']
def domain(o, days='mean', cycles=None):
    y, kind, _ = OUT[o]; ok = D0['ok_' + days]
    base = ok & D0[y].notna() & (D0[y] > 0) & D0.bmi.notna()
    cy = [c for c in CYC if (cycles is None or c in cycles)]
    if kind == 'fasting': dm, w, cy = base & (D0.WTSAF2YR > 0), D0.WTSAF2YR, cy
    elif kind == 'mec': dm, w = base & D0.day1_ok & (D0.WTDRD1 > 0), D0.WTDRD1
    else:
        cy = [c for c in cy if avail[c]['crp']]; dm, w = base & (D0.crp_mgL <= 10) & D0.day1_ok & (D0.WTDRD1 > 0), D0.WTDRD1
    dm = dm & D0.cycle.isin(cy)
    return dm, w / len(cy), cy
def design(df, extra, lnk):
    cols = [pd.Series(1.0, index=df.index, name='const'), df.age_c, df.age2, df.female, np.log(df[lnk]).rename('lnkcal'),
            pd.get_dummies(df.RIDRETH1.astype(int), prefix='race', drop_first=True, dtype=float)]
    if df.cycle.nunique() > 1: cols.append(pd.get_dummies(df.cycle, prefix='cyc', drop_first=True, dtype=float))
    return pd.concat(cols + [df[e] for e in extra], axis=1)
def svyfit(df, y, terms, adj, allp, lnk):
    Xm = design(df, list(adj) + list(terms), lnk); names = list(Xm.columns); Xm = Xm.values; w = df.w.values
    XtW = Xm.T * w; Ainv = np.linalg.pinv(XtW @ Xm); b = Ainv @ (XtW @ y); e = y - Xm @ b
    U_ = pd.DataFrame(Xm * (w * e)[:, None]); U_['psu'] = df.psu.values; U_['SDMVSTRA'] = df.SDMVSTRA.values
    Up = allp.merge(U_.groupby(['SDMVSTRA', 'psu']).sum().reset_index(), on=['psu', 'SDMVSTRA'], how='left').fillna(0)
    k = Xm.shape[1]; V = np.zeros((k, k))
    for _, g in Up.groupby('SDMVSTRA'):
        nh = len(g)
        if nh < 2: continue
        Z = g[list(range(k))].values; Z = Z - Z.mean(0); V += nh / (nh - 1) * Z.T @ Z
    Vb = Ainv @ V @ Ainv; se = np.sqrt(np.diag(Vb)); DF = allp.psu.nunique() - allp.SDMVSTRA.nunique(); t = stats.t.ppf(.975, DF)
    return {nm: dict(b=b[i], se=se[i], lo=b[i] - t * se[i], hi=b[i] + t * se[i], p=2 * stats.t.sf(abs(b[i] / se[i]), DF), df=DF) for i, nm in enumerate(names) if nm in terms}
def wsd(x, w):
    mu = np.average(x, weights=w); return np.sqrt(np.average((x - mu) ** 2, weights=w))
def allp_for(cy): return D0[D0.cycle.isin(cy) & D0.SDMVSTRA.notna()][['psu', 'SDMVSTRA']].drop_duplicates()
MODELS = {'M1': (), 'M3': ('bmi',)}

# ---------------- F. A: diet axes ----------------
LREF = pd.read_csv(LREF_PATH); LEV_SD = {'PC1_quality': 1.74, 'PC2_source': 1.64}
AXN = {'PC1_quality': 'quality', 'PC2_source': 'source'}
res, ncyc = [], []
for o, (ycol, kind, lname) in OUT.items():
    for days in ['mean', 'day1']:
        for sens in ['main', 'excl_lipid_lowering_meds']:
            if sens != 'main' and o not in LIPIDS: continue
            dm, wt, cy = domain(o, days)
            if sens != 'main': dm = dm & ~D0.lipid_med
            df = D0[dm].copy(); df['w'] = wt[dm]; y = np.log(df[ycol].values); ysd = wsd(y, df.w.values); allp = allp_for(cy)
            if sens == 'main': ncyc.append(df.groupby('cycle_year').size().rename(f'{o}_{days}'))
            for ax in LEV_SD:
                c_ = f'{ax}_{days}'; df['z_' + ax] = (df[c_] - np.average(df[c_], weights=df.w)) / wsd(df[c_].values, df.w.values)
            for mn, adj in MODELS.items():
                rr = svyfit(df, y, ['z_PC1_quality', 'z_PC2_source'], adj, allp, 'kcal_' + days)
                for ax in LEV_SD:
                    r = rr['z_' + ax]; axsd = wsd(df[f'{ax}_{days}'].values, df.w.values); bu = r['b'] / axsd
                    rel = REL.loc[ax, 'reliability_mean_of_available_days' if days == 'mean' else 'reliability_day1_only']
                    lv = LREF[(LREF.marker == lname) & (LREF.model == ('base' if mn == 'M1' else '+BMI')) & (LREF.diet_axis == AXN[ax])]
                    lsd = float(lv.sd_per_sd.iloc[0]) if len(lv) else np.nan
                    est = r['b'] / ysd
                    res.append(dict(outcome=o, outcome_label=lname, axis=ax, model=mn, days_used=days, sensitivity=sens, n=len(df), n_two_days=int((df.ndays == 2).sum()),
                                    nhanes_axis_sd=axsd, nhanes_axis_mean=np.average(df[f'{ax}_{days}'], weights=df.w), outcome_ln_sd=ysd,
                                    sd_per_sd=est, lo=r['lo'] / ysd, hi=r['hi'] / ysd, p=r['p'],
                                    pct_per_nhanes_sd=100 * (np.exp(r['b']) - 1), pct_lo=100 * (np.exp(r['lo']) - 1), pct_hi=100 * (np.exp(r['hi']) - 1),
                                    pct_per_levels_sd=100 * (np.exp(bu * LEV_SD[ax]) - 1), pct_levels_sd_lo=100 * (np.exp(r['lo'] / axsd * LEV_SD[ax]) - 1),
                                    pct_levels_sd_hi=100 * (np.exp(r['hi'] / axsd * LEV_SD[ax]) - 1),
                                    levels_sd_per_sd=lsd, levels_n=int(lv.n.iloc[0]) if len(lv) else np.nan, ratio=est / lsd if lsd else np.nan,
                                    sign_agree=bool(np.sign(est) == np.sign(lsd)) if lsd == lsd else None, ci_excludes_0=bool(r['lo'] > 0 or r['hi'] < 0),
                                    reliability_used=rel, deattenuated_sd_per_sd=est / np.sqrt(rel), deattenuated_lo=r['lo'] / ysd / np.sqrt(rel),
                                    deattenuated_hi=r['hi'] / ysd / np.sqrt(rel), design_df=r['df']))
AXR = pd.DataFrame(res); NCYC = pd.concat(ncyc, axis=1).fillna(0).astype(int)

# ---------------- G. B: carbohydrate restriction ----------------
TD = []
for day in (1, 2):
    t = D0.loc[D0[f'day{day}_ok'], ['SEQN', f'DR{day}TCARB', f'DR{day}TKCAL']].rename(columns={f'DR{day}TCARB': 'carb', f'DR{day}TKCAL': 'kcal'}); TD.append(t)
TD = pd.concat(TD); TD['lt50'] = TD.carb < 50; TD['lt26'] = 400 * TD.carb / TD.kcal.where(TD.kcal > 0) < 26
LC = TD.groupby('SEQN').agg(lc50_all=('lt50', 'all'), lc26_all=('lt26', 'all'))
D0 = D0.drop(columns=[c for c in ['lc50_all', 'lc26_all'] if c in D0]).merge(LC.reset_index(), on='SEQN', how='left')
lcr = []
for o in ['apob', 'ldl', 'tg', 'insulin', 'glucose', 'hba1c']:
    ycol = OUT[o][0]
    for expo in ['lc50_all', 'lc26_all']:
        dm, wt, cy = domain(o, 'mean'); df = D0[dm].copy(); df['w'] = wt[dm]; df['x'] = df[expo].fillna(False).astype(float); y = np.log(df[ycol].values)
        for mn, adj in MODELS.items():
            r = svyfit(df, y, ['x'], adj, allp_for(cy), 'kcal_mean')['x']
            lcr.append(dict(outcome=o, exposure={'lc50_all': 'carbohydrate <50 g/d on every recall day', 'lc26_all': 'carbohydrate <26% energy on every recall day'}[expo],
                            model=mn, n=len(df), n_restricted=int(df.x.sum()), n_restricted_two_days=int(((df.x == 1) & (df.ndays == 2)).sum()), n_other=int((df.x == 0).sum()),
                            weighted_share_restricted=float(np.average(df.x, weights=df.w)),
                            pct_vs_other=100 * (np.exp(r['b']) - 1), lo=100 * (np.exp(r['lo']) - 1), hi=100 * (np.exp(r['hi']) - 1), p=r['p']))
LCR = pd.DataFrame(lcr)

# ---------------- H. C: activity (GPAQ 2007-2016; PAD440/PAD460 2005-2006) ----------------
def mpw(flag, days, mins):
    d_ = D0[days].where(D0[days].between(1, 7)); m_ = D0[mins].where(D0[mins].between(1, 1440))
    return np.where(D0[flag] == 2, 0.0, np.where(D0[flag] == 1, d_ * m_, np.nan)) / 60
gcy = [c for c in CYC if avail[c]['gpaq']]
if gcy:
    D0['vig_rec_h'] = mpw('PAQ650', 'PAQ655', 'PAD660'); D0['mod_rec_h'] = mpw('PAQ665', 'PAQ670', 'PAD675'); D0['transport_h'] = mpw('PAQ635', 'PAQ640', 'PAD645')
    D0.loc[~D0.cycle.isin(gcy), ['vig_rec_h', 'mod_rec_h', 'transport_h']] = np.nan
    CAPS = {}
    for c in ['vig_rec_h', 'mod_rec_h', 'transport_h']:
        v = D0.loc[D0.ok_mean & D0.cycle.isin(gcy), c].dropna(); CAPS[c] = float(np.quantile(v, 0.99)); D0[c + '_cap'] = D0[c].clip(upper=CAPS[c])
    log('activity caps (99th pct, h/wk):', {k: round(v, 1) for k, v in CAPS.items()})
act = []
ACT_OUT = ['apob', 'ldl', 'hdl', 'tg', 'insulin', 'glucose', 'hba1c', 'crp']
for o in ACT_OUT:
    ycol = OUT[o][0]
    dm, wt, cy = domain(o, 'mean', cycles=gcy)
    dm = dm & D0[['vig_rec_h_cap', 'mod_rec_h_cap', 'transport_h_cap']].notna().all(1)
    df = D0[dm].copy(); df['w'] = wt[dm]; y = np.log(df[ycol].values)
    for mn, adj in {'M1+axes': ('PC1_quality_mean', 'PC2_source_mean'), 'M1+axes+BMI': ('PC1_quality_mean', 'PC2_source_mean', 'bmi')}.items():
        rr = svyfit(df, y, ['vig_rec_h_cap', 'mod_rec_h_cap', 'transport_h_cap'], adj, allp_for(cy), 'kcal_mean')
        for t_, lab in [('vig_rec_h_cap', 'vigorous recreational, per h/wk'), ('mod_rec_h_cap', 'moderate recreational, per h/wk'), ('transport_h_cap', 'walking/cycling for transport, per h/wk')]:
            r = rr[t_]
            act.append(dict(outcome=o, exposure=lab, source='GPAQ self-report', cycles='+'.join(str(CYC[c]) for c in cy), model=mn, n=len(df),
                            n_any=int((df[t_] > 0).sum()), pct_per_unit=100 * (np.exp(r['b']) - 1), lo=100 * (np.exp(r['lo']) - 1), hi=100 * (np.exp(r['hi']) - 1), p=r['p']))
# muscle-strengthening (2005-2006 PAD440 yes/no, PAD460 times in past 30 days)
mcy = [c for c in CYC if 'PAD440' in avail[c]['muscle_strengthening']]
if mcy:
    n460 = D0.PAD460.where(D0.PAD460.between(0, 900)) if 'PAD460' in D0 else np.nan
    D0['ms_sessions_wk'] = np.where(D0.PAD440 == 2, 0.0, np.where(D0.PAD440 == 1, n460 * 7 / 30, np.nan))
    D0['ms_any'] = np.where(D0.PAD440.isin([1, 2]), (D0.PAD440 == 1).astype(float), np.nan)
    capm = float(np.nanquantile(D0.loc[D0.ok_mean & D0.cycle.isin(mcy), 'ms_sessions_wk'], 0.99)); D0['ms_sessions_wk_cap'] = D0.ms_sessions_wk.clip(upper=capm)
    for o in ACT_OUT:
        ycol = OUT[o][0]; dm, wt, cy = domain(o, 'mean', cycles=mcy)
        if not cy: continue
        dm = dm & D0.ms_sessions_wk_cap.notna(); df = D0[dm].copy(); df['w'] = wt[dm]; y = np.log(df[ycol].values)
        for mn, adj in {'M1+axes': ('PC1_quality_mean', 'PC2_source_mean'), 'M1+axes+BMI': ('PC1_quality_mean', 'PC2_source_mean', 'bmi')}.items():
            for t_, lab in [('ms_sessions_wk_cap', 'muscle-strengthening, per session/wk (PAD460; no duration item)'), ('ms_any', 'muscle-strengthening, any vs none (PAD440)')]:
                r = svyfit(df, y, [t_], adj, allp_for(cy), 'kcal_mean')[t_]
                act.append(dict(outcome=o, exposure=lab, source='PAQ_D self-report', cycles='+'.join(str(CYC[c]) for c in cy), model=mn, n=len(df),
                                n_any=int((df[t_] > 0).sum()), pct_per_unit=100 * (np.exp(r['b']) - 1), lo=100 * (np.exp(r['lo']) - 1), hi=100 * (np.exp(r['hi']) - 1), p=r['p']))
ACT = pd.DataFrame(act)
LEV_ACT = {('insulin', 'vig'): -2.7, ('tg', 'vig'): -1.6, ('ldl', 'vig'): -1.4, ('hdl', 'vig'): 1.1, ('apob', 'vig'): -0.8,
           ('insulin', 'str'): -4.3, ('tg', 'str'): -2.6, ('crp', 'str'): -6.6, ('hdl', 'str'): 1.2, ('apob', 'str'): -0.8}
ACT['levels_reference'] = [LEV_ACT.get((o, 'vig' if e.startswith('vigorous') else 'str' if e.startswith('muscle-strengthening, per') else 'x'), np.nan) for o, e in zip(ACT.outcome, ACT.exposure)]
ACT['sign_agree'] = np.where(ACT.levels_reference.notna(), np.sign(ACT.pct_per_unit) == np.sign(ACT.levels_reference), None)

AXR.to_csv('nhanes_diet_axes_replication.csv', index=False)
REL.reset_index().to_csv('nhanes_axis_reliability.csv', index=False)
LCR.to_csv('nhanes_lowcarb_contrasts.csv', index=False); ACT.to_csv('nhanes_activity_replication.csv', index=False)
NCYC.to_csv('nhanes_axes_n_per_cycle.csv'); pd.DataFrame(flow, columns=['step', 'n_remaining']).to_csv('nhanes_axes_flow.csv', index=False)

# ---------------- I. optional: 2005-2006 accelerometer steps (nhanes_steps_d.py -> nhanes_steps_2005_person.csv) ----------------
LCR['estimable'] = LCR.n_restricted >= 30
LCR.to_csv('nhanes_lowcarb_contrasts.csv', index=False)
if os.path.exists('nhanes_steps_2005_person.csv'):
    ST = pd.read_csv('nhanes_steps_2005_person.csv')
    ST = ST[(ST.valid_days >= 4) & ST.reliable_calibrated][['SEQN', 'steps_per_day', 'valid_days']]
    D0 = D0.drop(columns=[c for c in ['steps_per_day', 'valid_days'] if c in D0]).merge(ST, on='SEQN', how='left')
    D0['steps2k'] = D0.steps_per_day / 2000
    st_rows = []
    for o in ACT_OUT:
        ycol = OUT[o][0]; dm, wt, cy = domain(o, 'mean', cycles=['D'])
        if not cy: continue
        dm = dm & D0.steps2k.notna(); df = D0[dm].copy(); df['w'] = wt[dm]; y = np.log(df[ycol].values)
        for mn, adj in {'M1+axes': ('PC1_quality_mean', 'PC2_source_mean'), 'M1+axes+BMI': ('PC1_quality_mean', 'PC2_source_mean', 'bmi')}.items():
            r = svyfit(df, y, ['steps2k'], adj, allp_for(cy), 'kcal_mean')['steps2k']
            st_rows.append(dict(outcome=o, exposure='accelerometer steps, per 2,000/day (>=4 valid days of >=10 h wear)', source='PAXRAW_D ActiGraph',
                                cycles='2005', model=mn, n=len(df), n_any=len(df), pct_per_unit=100 * (np.exp(r['b']) - 1),
                                lo=100 * (np.exp(r['lo']) - 1), hi=100 * (np.exp(r['hi']) - 1), p=r['p'], levels_reference=np.nan, sign_agree=None))
    ACT = pd.concat([ACT, pd.DataFrame(st_rows)], ignore_index=True)
    ACT.to_csv('nhanes_activity_replication.csv', index=False)
    log('steps: persons with >=4 valid days', len(ST), '; weighted mean steps/day in ApoB domain:',
        round(float(np.average(D0.loc[domain('apob', 'mean', ['D'])[0] & D0.steps2k.notna(), 'steps_per_day'],
                               weights=D0.loc[domain('apob', 'mean', ['D'])[0] & D0.steps2k.notna(), 'WTSAF2YR'])), 0))
