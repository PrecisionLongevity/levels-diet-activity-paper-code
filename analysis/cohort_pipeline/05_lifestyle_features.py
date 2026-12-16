"""Build lifestyle_features.parquet: Paper 2 lifestyle window summaries, lifestyle PCA axes and k-means profiles (SAP 3.2),
one row per cohort participant.

Cross-sectional window = anchor_date - 90 ... anchor_date + 90 local calendar days (181 days).
  * steps: DuckDB `steps`; valid day 500-50,000 steps.
  * sleep: longest 60-900 min sleep event per local wake date (event TZ_OFFSET_HR), nights of 180-900 min kept;
    a fixed participant-offset copy (users.TZ_OFFSET_HOURS) gives sleep_mid_mean_h_fixedoffset.
  * exercise: exact de-duplication, non-exercise exclusion, overlap merge into sessions, duration cleaning and
    imputation, 6 type groups (ordered keyword rules on SUBTYPE, EX_CATEGORY fallback).
  * alcohol: exact de-duplication; rates use observed weeks (n_observed_days / 7) as denominator.
  * *_cgmpanel columns: secondary summaries over the Paper 1 CGM-day panel (daily_exposures_unique).
Profiles (profile_sample = cohort steps_ok & sleep_ok): 15 transformed features -> winsorise 0.5/99.5 pct ->
median-impute -> standardise -> PCA (first 5 PCs kept as lifestyle_PC1..5) -> k-means k=3 (lifestyle_profile) and
k=4 (lifestyle_profile_k4), n_init=50, random_state=0. Split-half labels: features recomputed on odd / even days
(parity of DAY - anchor_date; 14-day regularity window) and assigned with the full-data k=3 model.

Inputs
  DuckDB (P.connect()): steps (USER_ID, DAY, TOTAL_STEPS); lifestyle_events (USER_ID, TYPE, SUBTYPE, EX_CATEGORY,
    START_TS, END_TS, DURATION_MIN, TZ_OFFSET_HR, METS, SOURCE_APP); users (USER_ID, TZ_OFFSET_HOURS)
  Paper 1 output (P.paper1_output()): temporal_glycemia/_cache/daily_exposures_unique.parquet
    (USER_ID, DAY, TOTAL_STEPS, SLEEP_DURATION_MIN, EX_ANY), produced by levels-cgm-paper-code
    scripts/temporal_glycemia/00_build_local_day_panel.py (via scripts/temporal_glycemia/_publication.py
    build_exposure_cache)
  Upstream Paper 2 tables (P.inp): paper2_cohort.parquet (USER_ID, anchor_date, age_bucket, sex, bmi, diet_ok,
    steps_ok, sleep_ok, multimodal_ok)

Output (P.out)
  lifestyle_features.parquet   participant-level, 7930 rows x 119 columns, USER_ID unique
  (profile sample 4007 rows with lifestyle_PC*/lifestyle_profile*; others missing, see lifestyle_profile_status)


"""
import re, sys
from pathlib import Path

import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P  # noqa: E402

DE = P.paper1_output() / 'temporal_glycemia' / '_cache' / 'daily_exposures_unique.parquet'

# =================================== lifestyle_build.py (session cell 29, run at cell 30) ===================================
W = 181; WEEKS_FULL = W/7
GROUPS = ['walking','cardio','strength','hiit','mindbody','sports_other']
coh = pd.read_parquet(P.inp('paper2_cohort.parquet'))
con = P.connect(); con.register('coh', coh[['USER_ID','anchor_date']])
q = lambda s: con.sql(s).df()
WIN = lambda d: f"{d} between cast(c.anchor_date as date) - interval 90 day and cast(c.anchor_date as date) + interval 90 day"
audit = {}
# ---------------- steps (DuckDB steps == daily_exposures values on overlapping days; full window) -------------
stp = q(f"select s.USER_ID, s.DAY, s.TOTAL_STEPS from steps s join coh c using(USER_ID) where {WIN('s.DAY')}")
stp['DAY'] = pd.to_datetime(stp.DAY)
audit['steps_days_window'] = len(stp); audit['steps_days_gt0'] = int((stp.TOTAL_STEPS>0).sum())
audit['steps_days_lt500_excl'] = int(((stp.TOTAL_STEPS>0)&(stp.TOTAL_STEPS<500)).sum()); audit['steps_days_gt50k_excl'] = int((stp.TOTAL_STEPS>50000).sum())
stp['valid'] = stp.TOTAL_STEPS.between(500, 50000)
# ---------------- sleep (repo rule: longest 60-900 min event per local wake date; event-level offset) ---------
def sleep_nights(offset_expr, join_users):
    jn = "join users uu using(USER_ID)" if join_users else ""
    m = f"(e.START_TS+(e.END_TS-e.START_TS)/2+({offset_expr})*interval 1 hour)"
    return q(f"""
    with ev as (select e.USER_ID, e.DURATION_MIN, coalesce(e.SOURCE_APP,'NONE') SRC,
        cast(e.END_TS + ({offset_expr})*interval 1 hour as date) as WDAY,
        case when e.START_TS is not null and e.END_TS is not null and e.END_TS>=e.START_TS then
          date_part('hour',{m}) + date_part('minute',{m})/60.0 + date_part('second',{m})/3600.0 end as mid
      from lifestyle_events e join coh c using(USER_ID) {jn}
      where e.TYPE='sleep' and e.END_TS is not null and e.DURATION_MIN between 60 and 900
        and {WIN(f"cast(e.END_TS + ({offset_expr})*interval 1 hour as date)")}),
    l as (select *, max(DURATION_MIN) over (partition by USER_ID, WDAY) longest from ev)
    select USER_ID, WDAY, max(longest) SLEEP_DURATION_MIN,
      case when count(*) filter (where DURATION_MIN=longest) = count(mid) filter (where DURATION_MIN=longest)
            and min(mid) filter (where DURATION_MIN=longest) = max(mid) filter (where DURATION_MIN=longest)
           then max(mid) filter (where DURATION_MIN=longest) end SLEEP_MIDPOINT_HR,
      arg_max(SRC, DURATION_MIN) SLEEP_SOURCE
    from l group by 1,2""").rename(columns={'WDAY':'DAY'}).assign(DAY=lambda t: pd.to_datetime(t.DAY))
sn = sleep_nights('e.TZ_OFFSET_HR', False)
snf = sleep_nights('uu.TZ_OFFSET_HOURS', True)   # fixed participant offset: reproduces daily_exposures exactly
audit['sleep_nights_60_900'] = len(sn)
sn = sn[sn.SLEEP_DURATION_MIN.between(180, 900)].copy(); snf = snf[snf.SLEEP_DURATION_MIN.between(180, 900)].copy()
audit['sleep_nights_180_900'] = len(sn)
for t in (sn, snf):
    t['mid_unw'] = np.where(t.SLEEP_MIDPOINT_HR > 12, t.SLEEP_MIDPOINT_HR - 24, t.SLEEP_MIDPOINT_HR)
sn['weekend_wake'] = sn.DAY.dt.dayofweek >= 5   # wake Sat/Sun = Fri/Sat nights (free days)
sn = sn.sort_values(['USER_ID','DAY'])
def roll_sd(g):
    return pd.Series(g.set_index('DAY').mid_unw.rolling('7D', min_periods=4).std().values, index=g.index)
sn['reg7'] = sn.dropna(subset=['mid_unw']).groupby('USER_ID', group_keys=False)[['DAY','mid_unw']].apply(roll_sd)
def src_family(s):
    s = s.lower()
    for k, v in [('apple','apple_health'),('oura','oura'),('whoop','whoop'),('garmin','garmin'),('fitbit','fitbit'),('eight','eightsleep'),('autosleep','autosleep'),('withings','withings'),('polar','polar'),('samsung','samsung'),('none','unspecified')]:
        if k in s: return v
    return 'other_app'
fam = {s: src_family(s) for s in sn.SLEEP_SOURCE.unique()}; sn['src_fam'] = sn.SLEEP_SOURCE.map(fam)
# ---------------- exercise sessions -------------------------------------------------------------------------
ex = q(f"""select e.USER_ID, lower(trim(e.SUBTYPE)) SUBTYPE, e.EX_CATEGORY, e.START_TS, e.END_TS, e.DURATION_MIN, e.METS,
       coalesce(e.SOURCE_APP,'NONE') SOURCE_APP, cast(e.START_TS + e.TZ_OFFSET_HR*interval 1 hour as date) LDAY
  from lifestyle_events e join coh c using(USER_ID)
  where e.TYPE='exercise' and {WIN("cast(e.START_TS + e.TZ_OFFSET_HR*interval 1 hour as date)")}
  order by e.rowid""")  # ORDER BY added (not in the session): row order decides drop_duplicates / overlap-merge tie-breaks
ex['src'] = ex.SOURCE_APP.str.replace(r'com\.apple\.health\..*', 'apple_health', regex=True)
audit['ex_events_window'] = len(ex)
ex = ex.drop_duplicates(['USER_ID','START_TS','SUBTYPE','EX_CATEGORY','src']).copy(); audit['ex_after_exact_dedup'] = len(ex)
RULES = [  # ordered; first match wins
 ('EXCLUDE', r'sauna|bath|shower|hot tub|jacuzzi|plunge|cryo|in_vehicle|in vehicle|driving|meditat|breath|massage|\bsex\b|\bnap\b|sleep|new sensor|red light|float|steam'),
 ('hiit', r'hiit|high intensity|\bhit\b|crossfit|cross ?training|circuit|boot ?camp|orangetheory|\botf\b|tabata|f45|metabolic|interval|functional fitness|p90x|insanity|burpee'),
 ('mindbody', r'yoga|pilates|mind and body|flexib|barre|tai chi|qigong|qi gong|stretch|preparation and recovery|cooldown|cool down|mobility|foam roll'),
 ('strength', r'strength|weight|lift|resistance|core training|squat|push ?-?up|lunge|plank|kettlebell|dumbbell|tonal|deadlift|bench press|\babs\b|sit ?-?ups?|calisthenic|fitbod'),
 ('cardio', r'\brun|running|\bjog|stair'),
 ('walking', r'walk|hike|hiking|stroll|rucking|\bruck'),
 ('sports_other', r'danc|zumba|tennis|golf|pickle|ball|ski|snow|surf|paddle|kayak|soccer|hockey|boxing|martial|jiu|karate|judo|climb|equestrian|horse|skat|volley|racquet|squash|badminton|fencing|wrestl|lacrosse|rugby|cricket|frisbee|sport|gaming|garden|yard|clean|house|chores|mow|shovel'),
 ('cardio', r'cycl|bike|biking|spin|peloton|elliptical|swim|\brow|rowing|stair|step|treadmill|cardio|jump rope|rebound|aerobic|water fitness|erg\b|arc trainer|cross ?trainer'),
]
GENERIC = {'other','<none>','unknown','workout','exercise','other workout','gym','exercise class','morning exercise','morning exercises','training'}
CAT_FALLBACK = {'walking':'walking','vigorous_cardio':'cardio','strength':'strength','flexibility':'mindbody','moderate_cardio':'sports_other','other':'sports_other'}
comp = [(g, re.compile(p)) for g, p in RULES]
def classify(s, cat):
    if s not in GENERIC:
        for g, rx in comp:
            if rx.search(s): return g
    return CAT_FALLBACK.get(cat, 'sports_other')
ex['SUBTYPE_K'] = ex.SUBTYPE.fillna('<none>')
pairs = ex[['SUBTYPE_K','EX_CATEGORY']].drop_duplicates()
pairs['group'] = [classify(s, c) for s, c in zip(pairs.SUBTYPE_K, pairs.EX_CATEGORY)]
ex = ex.merge(pairs, on=['SUBTYPE_K','EX_CATEGORY'], how='left')
audit['ex_excluded_nonexercise'] = int((ex.group=='EXCLUDE').sum()); ex = ex[ex.group!='EXCLUDE'].copy()
span = (ex.END_TS - ex.START_TS).dt.total_seconds()/60
ex['dur_raw'] = ex.DURATION_MIN.where(ex.DURATION_MIN.notna(), span.where(span > 0))
ex['e_ts'] = ex.START_TS + pd.to_timedelta(ex.dur_raw.fillna(0), unit='m')
ex = ex.sort_values(['USER_ID','START_TS']).reset_index(drop=True)
u = ex.USER_ID.values; s = ex.START_TS.astype('datetime64[ns]').values.astype('int64')/6e10
e = ex.e_ts.astype('datetime64[ns]').values.astype('int64')/6e10; d = ex.dur_raw.fillna(0).values
clus = np.empty(len(ex), dtype=np.int64); cid = -1; ru = None; rs = re_ = 0.0
for i in range(len(ex)):   # merge overlapping sessions (>=50% of shorter interval; point events within 2 min)
    same = False
    if u[i] == ru:
        if d[i] > 0 and re_ > rs:
            ov = min(e[i], re_) - max(s[i], rs); same = ov > 0 and ov >= 0.5*min(d[i], re_-rs)
        else:
            same = abs(s[i]-rs) <= 2
    if not same: cid += 1; ru = u[i]; rs = s[i]; re_ = e[i]
    elif e[i]-s[i] > re_-rs: rs, re_ = s[i], e[i]
    clus[i] = cid
ex['clus'] = clus; ex['has_mets'] = ex.METS.notna()
ex = ex.sort_values(['clus','dur_raw','has_mets'], ascending=[True, False, False])
sess = ex.drop_duplicates('clus').copy(); audit['ex_overlap_merged'] = len(ex)-len(sess)
audit['ex_sessions_lt5min_dropped'] = int((sess.dur_raw < 5).sum()); sess = sess[~(sess.dur_raw < 5)].copy()
audit['ex_sessions_gt360_set_missing'] = int((sess.dur_raw > 360).sum())
sess['dur'] = sess.dur_raw.where(sess.dur_raw <= 360); sess['dur_imputed'] = sess.dur.isna()
audit['ex_sessions_duration_imputed'] = int(sess.dur_imputed.sum())
sess['dur_c'] = sess.dur.fillna(sess.groupby(['USER_ID','group']).dur.transform('median')).fillna(sess.groupby('group').dur.transform('median'))
sess['DAY'] = pd.to_datetime(sess.LDAY); audit['ex_sessions_final'] = len(sess)
# ---------------- alcohol ------------------------------------------------------------------------------------
al = q(f"""select e.USER_ID, e.SUBTYPE, e.START_TS, cast(e.START_TS + e.TZ_OFFSET_HR*interval 1 hour as date) LDAY
  from lifestyle_events e join coh c using(USER_ID) where e.TYPE='alcohol' and {WIN("cast(e.START_TS + e.TZ_OFFSET_HR*interval 1 hour as date)")}
  order by e.rowid""")  # ORDER BY added (not in the session), as for exercise
audit['alc_events_window'] = len(al); al = al.drop_duplicates(['USER_ID','START_TS','SUBTYPE']).copy(); audit['alc_after_exact_dedup'] = len(al)
al['DAY'] = pd.to_datetime(al.LDAY)
ever = q("select USER_ID, count(*) filter (where TYPE='exercise') ex_ever_events, count(*) filter (where TYPE='alcohol') alc_ever_events from lifestyle_events join coh using(USER_ID) group by 1").set_index('USER_ID')
# ---------------- CGM-day panel (daily_exposures_unique) secondary summaries ----------------------------------
de = q(f"select d.USER_ID, d.DAY, d.TOTAL_STEPS, d.SLEEP_DURATION_MIN, d.EX_ANY from read_parquet('{DE}') d join coh c using(USER_ID) where {WIN('d.DAY')}")
con.close()
deg = de.groupby('USER_ID').agg(cgmpanel_days=('DAY','size'),
        step_days_cgmpanel=('TOTAL_STEPS', lambda v: (v>0).sum()),
        steps_mean_cgmpanel=('TOTAL_STEPS', lambda v: v[(v>=500)&(v<=50000)].mean()),
        sleep_nights_cgmpanel=('SLEEP_DURATION_MIN', lambda v: v.between(180,900).sum()),
        sleep_dur_mean_h_cgmpanel=('SLEEP_DURATION_MIN', lambda v: v[v.between(180,900)].mean()/60),
        ex_days_cgmpanel_raw=('EX_ANY','sum'))
# ---------------- person-level ------------------------------------------------------------------------------
obs = pd.concat([stp.loc[stp.TOTAL_STEPS>0, ['USER_ID','DAY']], sn[['USER_ID','DAY']], sess[['USER_ID','DAY']], al[['USER_ID','DAY']]]).drop_duplicates()
F = coh[['USER_ID','anchor_date','age_bucket','sex','bmi','diet_ok','steps_ok','sleep_ok','multimodal_ok']].set_index('USER_ID')
F['n_observed_days'] = obs.groupby('USER_ID').size()
F['step_days_any'] = stp[stp.TOTAL_STEPS>0].groupby('USER_ID').size()
sv = stp[stp.valid].groupby('USER_ID').TOTAL_STEPS
F['step_days_valid'] = sv.size(); F['steps_mean'] = sv.mean(); F['steps_median'] = sv.median(); F['steps_sd'] = sv.std()
F['steps_cv'] = F.steps_sd/F.steps_mean
F['steps_pct_days_ge7500'] = stp[stp.valid].assign(h=lambda t: t.TOTAL_STEPS>=7500).groupby('USER_ID').h.mean()
g = sn.groupby('USER_ID')
F['sleep_nights_valid'] = g.size(); F['sleep_dur_mean_h'] = g.SLEEP_DURATION_MIN.mean()/60; F['sleep_dur_sd_h'] = g.SLEEP_DURATION_MIN.std()/60
F['sleep_short_lt6h_share'] = g.SLEEP_DURATION_MIN.apply(lambda v: (v<360).mean()); F['sleep_long_gt9h_share'] = g.SLEEP_DURATION_MIN.apply(lambda v: (v>540).mean())
F['sleep_mid_mean_h'] = g.mid_unw.mean(); F['sleep_mid_sd_h'] = g.mid_unw.std(); F['sleep_regularity_7d_h'] = g.reg7.mean()
F['sleep_daytime_mid_share'] = g.mid_unw.apply(lambda v: ((v>=10)|(v<-6)).mean())
F['sleep_mid_mean_h_fixedoffset'] = snf.groupby('USER_ID').mid_unw.mean()
wk = sn.groupby(['USER_ID','weekend_wake']).agg(m=('mid_unw','mean'), dm=('SLEEP_DURATION_MIN','mean'), n=('mid_unw','count')).unstack()
F['sleep_weekend_nights'] = wk[('n',True)]; F['sleep_weekday_nights'] = wk[('n',False)]
okj = (wk[('n',True)] >= 2) & (wk[('n',False)] >= 4)
F['social_jetlag_signed_h'] = (wk[('m',True)] - wk[('m',False)]).where(okj); F['social_jetlag_abs_h'] = F.social_jetlag_signed_h.abs()
F['sleep_weekend_dur_shift_h'] = ((wk[('dm',True)] - wk[('dm',False)])/60).where(okj)
F['sleep_source_main'] = sn.groupby('USER_ID').src_fam.agg(lambda v: v.value_counts().index[0])
F['sleep_device_source_share'] = sn.groupby('USER_ID').src_fam.apply(lambda v: (v!='unspecified').mean())
gs = sess.groupby('USER_ID')
F['ex_sessions'] = gs.size(); F['ex_days'] = gs.DAY.nunique(); F['ex_min_total'] = gs.dur_c.sum()
F['ex_min_per_session_median'] = gs.dur_c.median(); F['ex_dur_imputed_share'] = gs.dur_imputed.mean()
F['ex_device_source_share'] = gs.src.apply(lambda v: (v!='NONE').mean())
m = sess[sess.METS.between(1, 20)]
F['ex_avg_mets'] = (m.METS*m.dur_c).groupby(m.USER_ID).sum()/m.dur_c.groupby(m.USER_ID).sum()
F['ex_mets_coverage_share'] = sess.METS.between(1, 20).groupby(sess.USER_ID).mean()
gd = sess.groupby(['USER_ID','group']).DAY.nunique().unstack().reindex(columns=GROUPS)
gm = sess.groupby(['USER_ID','group']).dur_c.sum().unstack().reindex(columns=GROUPS).fillna(0)
gn = sess.groupby(['USER_ID','group']).size().unstack().reindex(columns=GROUPS).fillna(0)
for k in GROUPS:
    F[f'ex_days_{k}'] = gd[k]; F[f'ex_min_{k}'] = gm[k]
    F[f'ex_share_min_{k}'] = gm[k]/gm.sum(axis=1); F[f'ex_share_sess_{k}'] = gn[k]/gn.sum(axis=1)
ga = al.groupby('USER_ID')
F['alc_logs'] = ga.size(); F['alc_days'] = ga.DAY.nunique()
at = al.groupby(['USER_ID','SUBTYPE']).size().unstack().fillna(0)
for t in ['wine','beer','cocktail','spirits','sparkling']: F[f'alc_share_{t}'] = at[t]/at.sum(axis=1)
F['alc_logs_per_drinking_day'] = F.alc_logs/F.alc_days
F['alc_weekend_share'] = al.assign(w=al.DAY.dt.dayofweek>=4).groupby('USER_ID').w.mean()  # Fri-Sun
F = F.join(ever).join(deg)
ints = ['n_observed_days','step_days_any','step_days_valid','sleep_nights_valid','ex_sessions','ex_days','alc_logs','alc_days','ex_ever_events','alc_ever_events','cgmpanel_days','step_days_cgmpanel','sleep_nights_cgmpanel','ex_days_cgmpanel_raw','sleep_weekend_nights','sleep_weekday_nights'] + [f'ex_days_{k}' for k in GROUPS]
for c in ints: F[c] = F[c].fillna(0).astype(int)
for c in ['ex_min_total'] + [f'ex_min_{k}' for k in GROUPS]: F[c] = F[c].fillna(0.0)
F['ex_logger_status'] = np.select([F.ex_days>0, F.ex_ever_events>0], ['logged_in_window','logged_outside_window_only'], 'never_logged')
F['alc_logger_status'] = np.select([F.alc_days>0, F.alc_ever_events>0], ['logged_in_window','logged_outside_window_only'], 'never_logged')
wko = (F.n_observed_days/7).where(F.n_observed_days > 0)
F['ex_days_per_wk'] = F.ex_days/wko; F['ex_min_per_wk'] = F.ex_min_total/wko
F['ex_days_per_wk_fullwindow'] = F.ex_days/WEEKS_FULL; F['ex_min_per_wk_fullwindow'] = F.ex_min_total/WEEKS_FULL
for k in GROUPS: F[f'ex_days_per_wk_{k}'] = F[f'ex_days_{k}']/wko
F['alc_days_per_wk'] = F.alc_days/wko; F['alc_days_per_wk_fullwindow'] = F.alc_days/WEEKS_FULL
# coverage flags (HealthKit/wearable-derived)
F['has_steps'] = F.step_days_any > 0; F['has_sleep'] = F.sleep_nights_valid > 0; F['has_exercise_window'] = F.ex_days > 0
F['steps_adequate_fullwindow'] = F.step_days_valid >= 14; F['sleep_adequate_fullwindow'] = F.sleep_nights_valid >= 14
F['rate_denominator_ok'] = F.n_observed_days >= 28
F['profile_sample'] = F.steps_ok & F.sleep_ok
print('features', F.shape, 'profile n', int(F.profile_sample.sum())); print('audit', audit)

# =================================== cell 31: profile features, winsorise/impute, standardise, PCA ===================================
def transform_features(D):
    X = pd.DataFrame(index=D.index)
    X['steps_mean_log'] = np.log(D.steps_mean)
    X['steps_cv'] = D.steps_cv
    X['ex_min_per_wk_log1p'] = np.log1p(D.ex_min_per_wk)
    for k in GROUPS: X[f'ex_days_per_wk_{k}_sqrt'] = np.sqrt(D[f'ex_days_per_wk_{k}'])
    X['sleep_dur_mean_h'] = D.sleep_dur_mean_h; X['sleep_dur_sd_h'] = D.sleep_dur_sd_h
    X['sleep_mid_mean_h'] = D.sleep_mid_mean_h; X['sleep_regularity_7d_h'] = D.sleep_regularity_7d_h
    X['social_jetlag_abs_h'] = D.social_jetlag_abs_h
    X['alc_days_per_wk_sqrt'] = np.sqrt(D.alc_days_per_wk)
    return X
Pf = F[F.profile_sample].copy()
X0 = transform_features(Pf)
LO, HI = X0.quantile(0.005), X0.quantile(0.995); MED = X0.median()
def prep(X, lo=LO, hi=HI, med=MED):
    return X.clip(lo, hi, axis=1).fillna(med)
Xw = prep(X0)
sc = StandardScaler().fit(Xw); Z = sc.transform(Xw)
pca = PCA().fit(Z)
print('PCA explained variance ratio', np.round(pca.explained_variance_ratio_, 3), 'eig>1:', int((pca.explained_variance_ > 1).sum()))

# =================================== cell 32: k-means on the first 5 PC scores (k=3 primary, k=4 alternative) ===================================
NPC = 5
S = pca.transform(Z)[:, :NPC]
fits = {}
for k in (3, 4):
    km = KMeans(k, n_init=50, random_state=0).fit(S)
    fits[('kmeans', k)] = (km, km.labels_)

# =================================== cell 36-37: split-half (odd vs even day parity) features projected into the full-data space ===================================
anc = coh.set_index('USER_ID').anchor_date
def par(D): return ((D.DAY - D.USER_ID.map(anc)).dt.days % 2)
pids = Pf.index
def half_features(parity, reg_window='14D'):
    s_ = stp[(par(stp)==parity) & stp.USER_ID.isin(pids)]; n_ = sn[(par(sn)==parity) & sn.USER_ID.isin(pids)].copy()
    x_ = sess[(par(sess)==parity) & sess.USER_ID.isin(pids)]; a_ = al[(par(al)==parity) & al.USER_ID.isin(pids)]
    obs = pd.concat([s_.loc[s_.TOTAL_STEPS>0,['USER_ID','DAY']], n_[['USER_ID','DAY']], x_[['USER_ID','DAY']], a_[['USER_ID','DAY']]]).drop_duplicates()
    D = pd.DataFrame(index=pids)
    wko = (obs.groupby('USER_ID').size()/7).reindex(pids)
    sv = s_[s_.valid].groupby('USER_ID').TOTAL_STEPS
    D['steps_mean'] = sv.mean(); D['steps_cv'] = sv.std()/sv.mean()
    D['ex_min_per_wk'] = x_.groupby('USER_ID').dur_c.sum().reindex(pids).fillna(0)/wko
    gd = x_.groupby(['USER_ID','group']).DAY.nunique().unstack().reindex(index=pids, columns=GROUPS).fillna(0)
    for k in GROUPS: D[f'ex_days_per_wk_{k}'] = gd[k]/wko
    n_ = n_.sort_values(['USER_ID','DAY'])
    n_['reg'] = n_.dropna(subset=['mid_unw']).groupby('USER_ID', group_keys=False)[['DAY','mid_unw']].apply(
        lambda g: pd.Series(g.set_index('DAY').mid_unw.rolling(reg_window, min_periods=4).std().values, index=g.index))
    g = n_.groupby('USER_ID')
    D['sleep_dur_mean_h'] = g.SLEEP_DURATION_MIN.mean()/60; D['sleep_dur_sd_h'] = g.SLEEP_DURATION_MIN.std()/60
    D['sleep_mid_mean_h'] = g.mid_unw.mean(); D['sleep_regularity_7d_h'] = g.reg.mean()
    wk = n_.groupby(['USER_ID','weekend_wake']).agg(m=('mid_unw','mean'), n=('mid_unw','count')).unstack()
    D['social_jetlag_abs_h'] = (wk[('m',True)]-wk[('m',False)]).abs().where((wk[('n',True)]>=2)&(wk[('n',False)]>=4))
    D['alc_days_per_wk'] = a_.groupby('USER_ID').DAY.nunique().reindex(pids).fillna(0)/wko
    return D
H = {p: transform_features(half_features(p)) for p in (0, 1)}
SH = {p: pca.transform(sc.transform(prep(H[p])))[:, :NPC] for p in (0, 1)}

# =================================== cell 38 + 43: profile names (k=3, k=4) and split-half labels ===================================
Zdf = pd.DataFrame(Z, index=X0.index, columns=X0.columns)
def name_k3(lab):
    zm = Zdf.groupby(lab).mean()
    act = zm.steps_mean_log.idxmax(); low = zm.ex_min_per_wk_log1p.idxmin(); irr = zm.sleep_regularity_7d_h.idxmax()
    assert len({act,low,irr})==3
    return {act:'L1 Active, regular sleep', low:'L2 Low activity, few logged workouts', irr:'L3 Irregular, later sleep timing'}
def name_k4(lab):
    zm = Zdf.groupby(lab).mean()
    irr = zm.sleep_regularity_7d_h.idxmax(); low = zm.ex_min_per_wk_log1p.idxmin()
    mix = zm.ex_days_per_wk_hiit_sqrt.idxmax(); rest = [c for c in zm.index if c not in (irr,low,mix)]
    assert len({irr,low,mix})==3 and len(rest)==1
    return {rest[0]:'L1 Active walking/cardio, regular sleep, few drinking days', low:'L2 Low activity, few logged workouts',
            irr:'L3 Irregular, later sleep timing', mix:'L4 Mixed training (HIIT/mind-body), more drinking days'}
lab3 = pd.Series(fits[('kmeans',3)][1], index=X0.index); lab4 = pd.Series(fits[('kmeans',4)][1], index=X0.index)
n3, n4 = name_k3(lab3), name_k4(lab4)
prof3 = lab3.map(n3); prof4 = lab4.map(n4)
l0 = pd.Series(fits[('kmeans',3)][0].predict(SH[0]), index=X0.index).map(n3); l1 = pd.Series(fits[('kmeans',3)][0].predict(SH[1]), index=X0.index).map(n3)
print('k=3 profiles', prof3.value_counts().to_dict()); print('k=4 profiles', prof4.value_counts().to_dict())
print('split-half same k=3 profile share', round(float((l0==l1).mean()), 3))

# =================================== cell 44: assemble the participant table ===================================
Ff = F.copy()
pcs = pd.DataFrame(pca.transform(Z)[:, :NPC], index=X0.index, columns=[f'lifestyle_PC{i+1}' for i in range(NPC)])
Ff = Ff.join(pcs)
Ff['lifestyle_profile'] = prof3; Ff['lifestyle_profile_k4'] = prof4
Ff['lifestyle_profile_oddhalf'] = l1; Ff['lifestyle_profile_evenhalf'] = l0  # parity of (DAY-anchor) days: 1=odd, 0=even
Ff['lifestyle_profile_status'] = np.where(Ff.profile_sample, 'assigned', 'not_assigned_insufficient_steps_or_sleep')
for c in X0.columns: Ff[f'feat_imputed_{c}'] = False
for c in ['steps_mean_log','steps_cv','sleep_regularity_7d_h','social_jetlag_abs_h']:
    Ff.loc[X0.index, f'feat_imputed_{c}'] = X0[c].isna()
Ff = Ff[[c for c in Ff.columns if not (c.startswith('feat_imputed_') and not Ff[c].any())]]
Ff['profile_any_feature_imputed'] = X0.isna().any(axis=1).reindex(Ff.index).fillna(False).astype(bool) & Ff.profile_sample
Ff = Ff.reset_index()
assert len(Ff)==7930 and Ff.USER_ID.is_unique

# =================================== cell 46: text columns -> pandas 'string', write ===================================
# The session ran pandas 2.3 (text columns were object); under pandas 3 they are 'str', so select both.
for c in Ff.select_dtypes(include=['object', 'str']).columns:
    if c!='USER_ID': Ff[c]=Ff[c].astype('string')
out = P.out('lifestyle_features.parquet')
Ff.to_parquet(out, index=False)
chk = pd.read_parquet(out); print('wrote', out.name, chk.shape, 'unique USER_ID', chk.USER_ID.nunique(), chk.lifestyle_profile.value_counts(dropna=False).to_dict())
