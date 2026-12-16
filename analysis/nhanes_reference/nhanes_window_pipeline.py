# NHANES replication of the Levels eating-window finding (window length vs ApoB, TG, insulin, LDL-C, CRP).
# Cycles 2005-2016 (ApoB in TRIGLY_D 2005-06, APOB_E..I 2007-16). Reuses sections B-E (items, food classification,
# intakes, diet scores) of nhanes_crp_pipeline.py by text slice; the caller sets CRP_SRC, PARAM_PATH, CENT_PATH.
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
def pick(df, cols): return df[[c for c in cols if c in df.columns]]
kw = lambda p: re.compile(p, re.I)
DMRX = kw(r'METFORMIN|INSULIN|GLIPIZIDE|GLYBURIDE|GLIMEPIRIDE|PIOGLITAZONE|ROSIGLITAZONE|SITAGLIPTIN|SAXAGLIPTIN|LINAGLIPTIN|ALOGLIPTIN|EXENATIDE|LIRAGLUTIDE|DULAGLUTIDE|SEMAGLUTIDE|CANAGLIFLOZIN|DAPAGLIFLOZIN|EMPAGLIFLOZIN|REPAGLINIDE|NATEGLINIDE|ACARBOSE|MIGLITOL|CHLORPROPAMIDE|TOLBUTAMIDE|TOLAZAMIDE|PRAMLINTIDE|GLICLAZIDE')
LIPRX = kw(r'STATIN|EZETIMIBE|FENOFIBR|GEMFIBROZIL|NIACIN|COLESEVELAM|COLESTIPOL|CHOLESTYRAMINE|EVOLOCUMAB|ALIROCUMAB')

# ---------------- A. person-level sample (all MEC examinees; outcome-specific domains later) ----------------
rows = []; avail = {}
for s, yr in CYC.items():
    demo = pick(rd('DEMO', s), ['SEQN', 'RIDAGEYR', 'RIAGENDR', 'RIDRETH1', 'SDMVSTRA', 'SDMVPSU', 'RIDEXPRG', 'RIDSTATR'])
    ab = rd('TRIGLY', s) if s == 'D' else rd('APOB', s)
    ab = pick(ab, ['SEQN', 'WTSAF2YR', 'LBXAPB'])
    tg = pick(rd('TRIGLY', s), ['SEQN', 'LBXTR', 'LBDLDL'])
    insf = rd('INS', s) if rd('INS', s) is not None else rd('GLU', s)
    ins = pick(insf, ['SEQN', 'LBXIN']) if insf is not None and 'LBXIN' in insf else pd.DataFrame({'SEQN': []})
    if s == 'I' and rd('HSCRP', s) is not None:
        crp = rd('HSCRP', s)[['SEQN', 'LBXHSCRP']].rename(columns={'LBXHSCRP': 'crp_mgL'})
    elif rd('CRP', s) is not None:
        c = rd('CRP', s); crp = c[['SEQN']].assign(crp_mgL=c.LBXCRP * 10)
    else:
        crp = pd.DataFrame({'SEQN': [], 'crp_mgL': []})
    diq = rd('DIQ', s); oral = [c for c in ['DIQ070', 'DID070'] if c in diq]
    diq = diq[['SEQN', 'DIQ010', 'DIQ050'] + oral].rename(columns={oral[0]: 'DIQ070'})
    ghb = pick(rd('GHB', s), ['SEQN', 'LBXGH']); bmx = pick(rd('BMX', s), ['SEQN', 'BMXBMI'])
    rx = rd('RXQ_RX', s); rx['RXDDRUG'] = rx.RXDDRUG.astype(str)
    rxp = rx.groupby('SEQN').RXDDRUG.agg(lambda x: ' | '.join(x)).reset_index()
    rxp['dm_med'] = rxp.RXDDRUG.str.contains(DMRX); rxp['lipid_med'] = rxp.RXDDRUG.str.contains(LIPRX)
    t1 = rd('DR1TOT', s); t2 = rd('DR2TOT', s)
    sd_cols = [c for c in t1.columns if c == 'DRQSDIET' or re.fullmatch(r'DRQSDT\d+', c)]
    avail[s] = dict(special_diet_vars=sd_cols, time_var_day1='DR1_020' in rd('DR1IFF', s).columns, ins=('LBXIN' in ins.columns), crp=len(crp) > 0)
    t1 = pick(t1, ['SEQN', 'DR1DRSTZ', 'DR1TKCAL', 'DR1TCARB', 'DR1TPROT', 'DR1TTFAT', 'DR1TSFAT', 'DR1TFIBE', 'DR1DAY', 'WTDRD1'] + sd_cols)
    t2 = pick(t2, ['SEQN', 'DR2DRSTZ', 'DR2TKCAL', 'DR2TCARB', 'DR2TPROT', 'DR2TTFAT', 'DR2TSFAT', 'DR2TFIBE', 'DR2DAY'])
    d = demo
    for o in [ab, tg, ins, crp, diq, ghb, bmx, rxp[['SEQN', 'dm_med', 'lipid_med']], t1, t2]:
        d = d.merge(o, on='SEQN', how='left')
    d['cycle'] = s; d['cycle_year'] = yr; rows.append(d)
A = pd.concat(rows, ignore_index=True)
for c in ['dm_med', 'lipid_med']: A[c] = A[c].fillna(False).astype(bool)
log('variable availability by cycle:', avail)
A['day1_ok'] = (A.DR1DRSTZ == 1) & A.DR1TKCAL.between(800, 6000)
A['day2_ok'] = (A.DR2DRSTZ == 1) & A.DR2TKCAL.between(800, 6000)
flow = []; m = pd.Series(True, index=A.index)
def step(lbl, cond):
    global m; m = m & cond; flow.append((lbl, int(m.sum())))
step('MEC-examined, 2005-2016', A.RIDSTATR == 2)
step('Age 20-79', A.RIDAGEYR.between(20, 79))
step('Not pregnant', A.RIDEXPRG.ne(1))
step('No diagnosed diabetes (DIQ010=1)', A.DIQ010.ne(1))
step('No insulin / diabetic pills / glucose-lowering drug (DIQ050, DIQ070|DID070, RXQ_RX)', ~((A.DIQ050 == 1) | (A.DIQ070 == 1) | A.dm_med))
step('HbA1c measured and <6.5%', A.LBXGH < 6.5)
step('>=1 reliable recall day with 800-6000 kcal', A.day1_ok | A.day2_ok)
A['elig'] = m

# ---------------- B-E. items, food classification, intakes, scores (from nhanes_crp_pipeline.py) ----------------
_src = open(CRP_SRC).read()
exec(_src[_src.find('# ---------------- B.'):_src.find('# ---------------- F.')])

# ---------------- W. eating occasions and window ----------------
T = []
for s in CYC:
    for day in (1, 2):
        d = rd(f'DR{day}IFF', s); tcol = f'DR{day}_020'
        if tcol not in d.columns:
            log(f'MISSING time variable {tcol} in cycle {s}'); continue
        d = d[['SEQN', tcol, f'DR{day}IKCAL']].rename(columns={tcol: 't', f'DR{day}IKCAL': 'kcal'}); d['day'] = day
        ok = A.loc[A.elig & A[f'day{day}_ok'], 'SEQN']; T.append(d[d.SEQN.isin(ok)])
T = pd.concat(T, ignore_index=True)
log('raw eating-time range:', T.t.min(), T.t.max(), 'missing:', int(T.t.isna().sum()))
T['h'] = T.t / 3600 if T.t.max() > 48 else T.t            # SAS time (seconds after midnight) -> hours
T = T.dropna(subset=['h']).sort_values(['SEQN', 'day', 'h'])
def day_metrics(h, k):
    starts, kc = [], []
    for hh, kk in zip(h, k):
        if starts and hh - starts[-1] <= 0.5: kc[-1] += kk          # same occasion: within 30 min of occasion start
        else: starts.append(hh); kc.append(kk)
    st = np.array(starts); kc = np.array(kc); keep = kc >= 50
    s_main = st[keep & (st >= 4)]                                     # 4-am boundary: 00:00-03:59 belongs to the prior day
    s_alt = np.where(st[keep] < 4, st[keep] + 24, st[keep])           # sensitivity: count 00:00-03:59 at the end of the day
    tot = k.sum()
    return (s_main.max() - s_main.min() if len(s_main) >= 2 else 0.0,
            s_alt.max() - s_alt.min() if len(s_alt) >= 2 else 0.0,
            int(keep.sum()), float(k[h >= 20].sum() / tot) if tot > 0 else np.nan,
            float(k[h < 4].sum() / tot) if tot > 0 else np.nan,
            s_main.min() if len(s_main) else np.nan, s_main.max() if len(s_main) else np.nan)
recs = []
for (sq, dy), g in T.groupby(['SEQN', 'day'], sort=False):
    recs.append((sq, dy) + day_metrics(g.h.values, g.kcal.values))
WD = pd.DataFrame(recs, columns=['SEQN', 'day', 'window_h', 'window_alt_h', 'n_occ', 'late_share', 'pre4am_share', 'first_h', 'last_h'])
log('person-days:', len(WD), '; days with any 00:00-03:59 energy:', round(float((WD.pre4am_share > 0).mean()), 4),
    '; days with <2 occasions >=50 kcal after 04:00 (window=0):', round(float((WD.window_h == 0).mean()), 4))
W = WD.groupby('SEQN').agg(window_h=('window_h', 'mean'), window_alt_h=('window_alt_h', 'mean'), n_occ=('n_occ', 'mean'),
                           late_share=('late_share', 'mean'), first_h=('first_h', 'mean'), last_h=('last_h', 'mean'), ndays_w=('day', 'size')).reset_index()

# diet composition and recall-day covariates from day totals (eligible days only)
TD = []
for day in (1, 2):
    c = {f'DR{day}TKCAL': 'kcal', f'DR{day}TCARB': 'carb', f'DR{day}TPROT': 'prot', f'DR{day}TSFAT': 'sfa', f'DR{day}TFIBE': 'fib', f'DR{day}DAY': 'dow'}
    t = A.loc[A.elig & A[f'day{day}_ok'], ['SEQN'] + list(c)].rename(columns=c); t['day'] = day; TD.append(t)
TD = pd.concat(TD)
TD['weekend'] = TD.dow.isin([1, 7]).astype(float)                    # DRxDAY: 1 = Sunday, 7 = Saturday (intake day)
CMP = TD.groupby('SEQN').agg(kcal_d=('kcal', 'mean'), carb=('carb', 'sum'), prot=('prot', 'sum'), sfa=('sfa', 'sum'), fib=('fib', 'sum'),
                             ktot=('kcal', 'sum'), weekend_share=('weekend', 'mean'), ndays=('day', 'size')).reset_index()
CMP['carb_pct'] = 400 * CMP.carb / CMP.ktot; CMP['prot_pct'] = 400 * CMP.prot / CMP.ktot
CMP['sfa_pct'] = 900 * CMP.sfa / CMP.ktot; CMP['fiber_dens'] = 1000 * CMP.fib / CMP.ktot

# ---------------- M. outcomes and survey models ----------------
D0 = (A.merge(W, on='SEQN', how='left').merge(CMP[['SEQN', 'kcal_d', 'carb_pct', 'prot_pct', 'sfa_pct', 'fiber_dens', 'weekend_share', 'ndays']], on='SEQN', how='left')
      .merge(S[['hpdi', 'lcd_animal']].reset_index(), on='SEQN', how='left'))
D0['female'] = (D0.RIAGENDR == 2).astype(float); D0['lnkcal'] = np.log(D0.kcal_d)
D0['age_c'] = (D0.RIDAGEYR - 50) / 10; D0['age2'] = D0.age_c ** 2; D0['bmi'] = D0.BMXBMI
D0['two_days'] = (D0.ndays == 2).astype(float)
D0['psu'] = D0.SDMVSTRA.astype(int).astype(str) + '_' + D0.SDMVPSU.astype(int).astype(str)
sdc = [c for c in ['DRQSDT1', 'DRQSDT9'] if c in D0]
D0['wl_lowcarb_diet'] = (D0[sdc] == 1).any(axis=1) if sdc else False
D0['any_special_diet'] = D0.get('DRQSDIET', pd.Series(np.nan, index=D0.index)) == 1
OUT = {'apob': ('LBXAPB', 'fasting'), 'tg': ('LBXTR', 'fasting'), 'insulin': ('LBXIN', 'fasting'), 'ldl': ('LBDLDL', 'fasting'), 'crp': ('crp_mgL', 'crp')}
M1 = []; M2 = ['carb_pct', 'prot_pct', 'sfa_pct', 'fiber_dens', 'hpdi', 'lcd_animal', 'n_occ', 'weekend_share', 'two_days']; M3 = M2 + ['bmi']
MODELS = {'M1': M1, 'M2': M2, 'M3': M3}
CATS = [('le8', lambda w: w <= 8), ('8to10', lambda w: (w > 8) & (w <= 10)), ('gt12', lambda w: w > 12)]   # ref: >10 to 12 h
def domain(o):
    y, kind = OUT[o]
    base = D0.elig & D0.window_h.notna() & D0[y].notna() & (D0[y] > 0) & D0.bmi.notna() & D0[M2].notna().all(1)
    if kind == 'fasting':
        return base & (D0.WTSAF2YR > 0), D0.WTSAF2YR / 6, list(CYC)
    cy = [c for c in CYC if avail[c]['crp']]
    return base & D0.cycle.isin(cy) & (D0.crp_mgL <= 10) & (D0.WTDRD1 > 0) & D0.day1_ok, D0.WTDRD1 / len(cy), cy
def design(df, extra):
    cols = [pd.Series(1.0, index=df.index, name='const'), df.age_c, df.age2, df.female, df.lnkcal,
            pd.get_dummies(df.RIDRETH1.astype(int), prefix='race', drop_first=True, dtype=float),
            pd.get_dummies(df.cycle, prefix='cyc', drop_first=True, dtype=float)]
    return pd.concat(cols + [df[e] for e in extra], axis=1)
def svyfit(df, y, terms, adj, allp):
    Xm = design(df, list(adj) + list(terms)); names = list(Xm.columns); Xm = Xm.values; w = df.w.values
    XtW = Xm.T * w; Ainv = np.linalg.pinv(XtW @ Xm); b = Ainv @ (XtW @ y); e = y - Xm @ b
    U = pd.DataFrame(Xm * (w * e)[:, None]); U['psu'] = df.psu.values; U['SDMVSTRA'] = df.SDMVSTRA.values
    Up = allp.merge(U.groupby(['SDMVSTRA', 'psu']).sum().reset_index(), on=['psu', 'SDMVSTRA'], how='left').fillna(0)
    k = Xm.shape[1]; V = np.zeros((k, k))
    for _, g in Up.groupby('SDMVSTRA'):
        nh = len(g)
        if nh < 2: continue
        Z = g[list(range(k))].values; Z = Z - Z.mean(0); V += nh / (nh - 1) * Z.T @ Z
    Vb = Ainv @ V @ Ainv; se = np.sqrt(np.diag(Vb)); DF = allp.psu.nunique() - allp.SDMVSTRA.nunique(); t = stats.t.ppf(.975, DF)
    return {nm: dict(b=b[i], se=se[i], lo=b[i] - t * se[i], hi=b[i] + t * se[i], p=2 * stats.t.sf(abs(b[i] / se[i]), DF), df=DF) for i, nm in enumerate(names) if nm in terms}
LEVELS_SD_H = 1.4
res, cat_res, ncyc = [], [], []
SENS = {'main': None, 'excl_weightloss_lowcarb_diet': '~wl_lowcarb_diet', 'excl_any_special_diet': '~any_special_diet',
        'excl_lipid_lowering_meds': '~lipid_med', 'window_after_midnight_as_late': 'alt'}
for o, (ycol, kind) in OUT.items():
    dom, wt, cy = domain(o)
    allp = D0[D0.cycle.isin(cy) & D0.SDMVSTRA.notna()][['psu', 'SDMVSTRA']].drop_duplicates()
    for sens, rule in SENS.items():
        dm = dom.copy()
        if rule and rule.startswith('~'): dm = dm & ~D0[rule[1:]].astype(bool)
        wcol = 'window_alt_h' if rule == 'alt' else 'window_h'
        for strat, sm in [('all', pd.Series(True, index=D0.index)), ('BMI<25', D0.bmi < 25), ('BMI>=25', D0.bmi >= 25)]:
            if sens != 'main' and strat != 'all': continue
            df = D0[dm & sm].copy(); df['w'] = wt[dm & sm]; y = np.log(df[ycol].values)
            if sens == 'main' and strat == 'all':
                ncyc.append(df.groupby('cycle_year').size().rename(o))
            mu = np.average(df[wcol], weights=df.w); sdw = np.sqrt(np.average((df[wcol] - mu) ** 2, weights=df.w))
            df['wz'] = (df[wcol] - mu) / sdw; df['wh'] = df[wcol]
            for c_, f_ in CATS: df['c_' + c_] = f_(df[wcol]).astype(float)
            for mn, adj in MODELS.items():
                r = svyfit(df, y, ['wz'], adj, allp)['wz']; rh = svyfit(df, y, ['wh'], adj, allp)['wh']
                res.append(dict(outcome=o, model=mn, stratum=strat, sensitivity=sens, n=len(df), n_2days=int((df.ndays == 2).sum()),
                                window_wmean_h=mu, window_wsd_h=sdw, pct_per_sd=100 * (np.exp(r['b']) - 1), lo=100 * (np.exp(r['lo']) - 1), hi=100 * (np.exp(r['hi']) - 1), p=r['p'],
                                pct_per_hour=100 * (np.exp(rh['b']) - 1), pct_per_1p4h=100 * (np.exp(LEVELS_SD_H * rh['b']) - 1),
                                lo_1p4h=100 * (np.exp(LEVELS_SD_H * rh['lo']) - 1), hi_1p4h=100 * (np.exp(LEVELS_SD_H * rh['hi']) - 1), design_df=r['df']))
                rc = svyfit(df, y, ['c_' + c for c, _ in CATS], adj, allp)
                for c_, _ in CATS:
                    q = rc['c_' + c_]
                    cat_res.append(dict(outcome=o, model=mn, stratum=strat, sensitivity=sens, category=c_, ref='>10-12 h', n=len(df),
                                        n_in_cat=int(df['c_' + c_].sum()), n_ref=int(((df[wcol] > 10) & (df[wcol] <= 12)).sum()),
                                        pct_vs_ref=100 * (np.exp(q['b']) - 1), lo=100 * (np.exp(q['lo']) - 1), hi=100 * (np.exp(q['hi']) - 1), p=q['p']))
RES = pd.DataFrame(res); CAT = pd.DataFrame(cat_res); NCYC = pd.concat(ncyc, axis=1).fillna(0).astype(int)
# sign agreement with Levels (M3 = diet composition + occasions + BMI; Levels also adjusted activity)
LV = [('apob', 'per SD window', -2.4), ('apob', '<=8 vs 10-12 h', 6.5), ('tg', '<=8 vs 10-12 h', 5.9), ('insulin', '<=8 vs 10-12 h', 9.0)]
sg = []
for o, what, lv in LV:
    for mdl in ['M1', 'M2', 'M3']:
        if what.startswith('per SD'):
            r = RES[(RES.outcome == o) & (RES.model == mdl) & (RES.stratum == 'all') & (RES.sensitivity == 'main')].iloc[0]; est, lo_, hi_ = r.pct_per_sd, r.lo, r.hi
        else:
            r = CAT[(CAT.outcome == o) & (CAT.model == mdl) & (CAT.stratum == 'all') & (CAT.sensitivity == 'main') & (CAT.category == 'le8')].iloc[0]; est, lo_, hi_ = r.pct_vs_ref, r.lo, r.hi
        sg.append(dict(outcome=o, contrast=what, nhanes_model=mdl, nhanes_pct=est, lo=lo_, hi=hi_, levels_pct=lv, sign_agree=bool(np.sign(est) == np.sign(lv)),
                       ci_excludes_0=bool(lo_ > 0 or hi_ < 0)))
SIGN = pd.DataFrame(sg)
RES.to_csv('nhanes_window_results.csv', index=False); CAT.to_csv('nhanes_window_categories.csv', index=False)
SIGN.to_csv('nhanes_window_sign_agreement.csv', index=False); NCYC.to_csv('nhanes_window_n_per_cycle.csv')
pd.DataFrame(flow, columns=['step', 'n_remaining']).to_csv('nhanes_window_flow.csv', index=False)
