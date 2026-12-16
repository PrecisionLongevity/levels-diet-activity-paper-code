"""Build diet_scores_standard.parquet: standard diet-quality scores per diet-cohort participant
(PHDI; DASH 7-of-8 partial; EDIP; EDIH; AHEI-2010 partial; HEI-2020 partial), in two variants:
*_srv = servings/day from logged grams on complete days, *_es = per 2,000 kcal from energy shares.
The intakes behind them (int_*) and the sub-group energy shares (es_share_*) are kept in the table.

Inputs
  DuckDB (P.connect()):
    food_logs        ID, USER_ID, TIMESTAMP, TITLE, FOOD_CATEGORY
    macro_nutrients  LOG_ID, FOOD_ITEM_NAME, UNIT, QUANTITY, MASS_GRAMS, CALORIES, CARBS, FAT, FIBER,
                     PROTEIN, SUGAR, SUGAR_ADDED, BARCODE (item rows of each log)
  Paper 1 output (P.paper1_output()):
    postprandial_response/meal_events_all_food.parquet
        <- levels-cgm-paper-code scripts/postprandial_response/build_publication_meals.py
  Upstream Paper 2 tables (P.inp()):
    paper2_cohort.parquet      diet_ok, anchor_date, sex
    diet_features.parquet      alcohol_logs_per_logged_day (AHEI alcohol, es variant)
    food_group_dictionary.csv  title-keyword food groups (include_regex, exclude_mask_regex)
  Static files: none. (static/diet_scores_parameters.csv is the aggregate parameter table the session
  wrote next to this table, cell 68: EDIP/EDIH weights, serving sizes, HEI standards, cohort g/kcal
  densities. analysis/src/nhanes_crp_pipeline.py reads it; this builder does not.)


pandas note: the session ran pandas 2.3.3. There, strings are object dtype and .str.contains /
.str.replace use Python `re`. pandas 3's default str dtype sends regexes to pyarrow/RE2 instead: RE2
rejects `(?!)` in food_group_dictionary.csv and treats \\b as ASCII-only (e.g. 'rosé'). The option
below restores pandas-2 string semantics.
"""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, pyarrow.dataset as ds

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P

pd.set_option('future.infer_string', False)
warnings.filterwarnings('ignore')   # as in the session (cell 42): regex match-group UserWarnings
t00 = time.time()

# ---------------------------------------------------------------- inputs (cells 1, 2)
d = pd.read_csv(P.inp('food_group_dictionary.csv'))
f = pd.read_parquet(P.inp('diet_features.parquet'))
co = pd.read_parquet(P.inp('paper2_cohort.parquet'))
me = str(P.paper1_output() / 'postprandial_response' / 'meal_events_all_food.parquet')

# ---------------------------------------------------------------- cell 30: meal events in anchor_date +/- 90 d
dc = co[co.diet_ok == True][['USER_ID', 'anchor_date', 'sex']].copy(); dc['anchor_date'] = pd.to_datetime(dc.anchor_date)
print('diet cohort', len(dc))
ev = ds.dataset(me).to_table(columns=['USER_ID', 'LOG_ID', 'MEAL_TS', 'LAST_TS', 'N_LOGS_IN_CLUSTER', 'CALORIES', 'CARBS_G', 'PROTEIN_G', 'FAT_G', 'FIBER_G', 'tz_offset', 'MEAL_HOUR'],
    filter=ds.field('USER_ID').isin(dc.USER_ID.tolist())).to_pandas()
ev = ev.merge(dc[['USER_ID', 'anchor_date']], on='USER_ID')
ev['day'] = (ev.MEAL_TS + pd.to_timedelta(ev.tz_offset, unit='h')).dt.normalize()
ev = ev[(ev.day >= ev.anchor_date - pd.Timedelta(days=90)) & (ev.day <= ev.anchor_date + pd.Timedelta(days=90))]
ev = ev[(ev.CALORIES > 0) & (ev.CALORIES <= 3000)].copy(); print('retained window events', len(ev))

# ---------------------------------------------------------------- cell 31: food logs -> retained events
con = P.connect()
con.register('u', dc[['USER_ID']])
fl = con.execute("select f.ID, f.USER_ID, f.TIMESTAMP, f.TITLE, f.FOOD_CATEGORY from food_logs f join u using(USER_ID)").df()
fl = fl.sort_values('TIMESTAMP'); e2 = ev[['USER_ID', 'LOG_ID', 'MEAL_TS', 'LAST_TS', 'day', 'N_LOGS_IN_CLUSTER']].sort_values('MEAL_TS')
m = pd.merge_asof(fl, e2, left_on='TIMESTAMP', right_on='MEAL_TS', by='USER_ID', direction='backward')
m = m[m.LOG_ID.notna() & (m.TIMESTAMP <= m.LAST_TS)].copy()
m.rename(columns={'LOG_ID': 'EVENT_LOG_ID', 'ID': 'LID'}, inplace=True)
print('logs in retained events', len(m))

# ---------------------------------------------------------------- cell 32: item rows
con.register('lids', pd.DataFrame({'LOG_ID': m.LID.astype('int64').unique()}))
mn = con.execute("""select n.LOG_ID, n.FOOD_ITEM_NAME, n.UNIT, n.QUANTITY, n.MASS_GRAMS, n.CALORIES, n.CARBS, n.FAT, n.FIBER, n.PROTEIN, n.SUGAR, n.SUGAR_ADDED, n.BARCODE
 from macro_nutrients n join lids using(LOG_ID)""").df()
print('item rows', len(mn))

# ---------------------------------------------------------------- cells 34 + 36: item mass plausibility (first rule), log totals
mn['mg'] = pd.to_numeric(mn.MASS_GRAMS, errors='coerce')
mn['kpg'] = mn.CALORIES / mn.mg
mn['mass_ok'] = (mn.mg > 0) & (mn.kpg <= 9.5)  # >9.5 kcal/g physically implausible (pure fat ~9)
q = pd.to_numeric(mn.QUANTITY, errors='coerce')
gram_units = {'g', 'gram', 'grams', 'gm', 'gms', 'gr'}
eqq = (mn.mg == q) & (~mn.UNIT.fillna('').str.lower().str.strip().isin(gram_units)) & (mn.mg < 50)
mn['mass_ok'] = mn.mass_ok & ~eqq
g = mn.groupby('LOG_ID')
gg = mn.assign(x=mn.mg.where(mn.mass_ok, 0), y=mn.CALORIES.where(mn.mass_ok, 0)).groupby('LOG_ID')[['x', 'y']].sum()
lg = pd.DataFrame({'kcal': g.CALORIES.sum(), 'carb': g.CARBS.sum(), 'fat': g.FAT.sum(), 'prot': g.PROTEIN.sum(), 'fib': g.FIBER.sum(),
  'sugar': g.SUGAR.sum(), 'sugar_added': g.SUGAR_ADDED.sum(), 'grams': gg.x, 'kcal_massok': gg.y, 'n_items': g.size()})
lg['mass_cov'] = np.where(lg.kcal > 0, lg.kcal_massok / lg.kcal, (lg.grams > 0).astype(float))
m['LID'] = m.LID.astype('int64')
L = m.merge(lg, left_on='LID', right_index=True, how='left')

# ---------------------------------------------------------------- cell 36: title -> base food groups (v1 dictionary)
L['title'] = L.TITLE.fillna('').str.lower().str.strip()
titles = pd.Series(L.title.unique()); print('distinct titles', len(titles))
groups = d.group.tolist()
M = {}
for _, r in d.iterrows():
    tt_ = titles
    if isinstance(r.exclude_mask_regex, str) and r.exclude_mask_regex.strip():
        tt_ = titles.str.replace(r.exclude_mask_regex, ' ', regex=True)
    M[r.group] = tt_.str.contains(r.include_regex, regex=True).values
TM = pd.DataFrame(M); TM.index = titles.values

# ---------------------------------------------------------------- cell 37: per-title equal-split energy weights
real = [g_ for g_ in groups if g_ != 'generic_meal_label']
TMr = TM[real]; ng = TMr.sum(1)
W = TMr.div(ng.replace(0, np.nan), axis=0).fillna(0)   # per-title split weights
W['unmapped'] = (ng == 0).astype(float)
tidx = pd.Index(W.index)
L['tpos'] = tidx.get_indexer(L.title)

# ---------------------------------------------------------------- cells 39, 41, 42: score sub-groups and overlays
SUB = {  # name: (parent groups, include regex, exclude regex or None)
 'veg_dark_green': (['vegetables'], r'broccoli|broccolini|spinach|\bkale\b|romaine|arugula|\brocket\b|collard|bok choy|\bchard\b|mustard greens|turnip greens|watercress|spring mix|mixed greens|mesclun|microgreens|\bgreens\b|leaf lettuce|red leaf|green leaf|dandelion', None),
 'veg_leafy': (['vegetables'], r'spinach|lettuce|romaine|iceberg|arugula|\brocket\b|\bkale\b|\bchard\b|collard|mixed greens|spring mix|\bgreens\b|mesclun|watercress|(garden|side|green|house|caesar|mixed|chopped|simple|tossed|dinner|kale|spinach|arugula|wedge) salad|^salads?$', None),
 'veg_red_orange': (['vegetables'], r'tomato(es)?|carrots?|sweet potato(es)?|\byams?\b|pumpkin|butternut|acorn squash|kabocha|winter squash|(red|orange) (bell )?peppers?|roasted red pepper|salsa|pico de gallo|gazpacho|marinara|\bbeets?\b|beetroot', None),
 'veg_dark_yellow': (['vegetables'], r'carrots?|sweet potato(es)?|\byams?\b|pumpkin|butternut|acorn squash|kabocha|winter squash|yellow squash', None),
 'veg_tomatoes': (['vegetables'], r'tomato(es)?|salsa|pico de gallo|gazpacho|marinara|bruschetta', None),
 'veg_cruciferous': (['vegetables'], r'broccoli|cauliflower|brussels|cabbage|\bkale\b|bok choy|coleslaw|sauerkraut|kimchi|collard|radish|turnip|watercress', None),
 'dairy_cream': (['dairy'], r'\bcream\b|creamer|half ?(&|and) ?half|half[- ]?(&|and)[- ]?half|sour cream|cream cheese|whipped', None),
 'dairy_cheese': (['dairy'], r'\bcheese|cheddar|mozzarella|parmesan|parmigiano|reggiano|feta|\bbrie\b|gouda|provolone|ricotta|mascarpone|burrata|halloumi|queso|paneer|labneh|babybel', r'cream cheese|cottage cheese'),
 'dairy_lowfat_kw': (['dairy'], r'skim|non.?fat|fat.?free|low.?fat|lowfat|\b1 ?%|\b2 ?%|reduced.?fat|\blight\b|\blite\b|part.?skim|fairlife|cottage cheese|yogh?urts?|\bskyr\b|kefir|\bgreek\b|\bfage\b|chobani|siggi|oikos|ultra.?filtered', r'whole milk|full.?fat|\b(4|5|10) ?%|whole milk yogh?urt|triple cream'),
 'dairy_plainmilk': (['dairy'], r'\bmilk\b', r'skim|non.?fat|fat.?free|low.?fat|lowfat|\b1 ?%|\b2 ?%|reduced.?fat|whole milk|fairlife|chocolate|butter ?milk'),
 'alc_beer': (['alcohol'], r'\bbeers?\b|\bipa\b|\blager\b|\bstout\b|\bpilsner\b|\bale\b|michelob|coors|budweiser|bud light|corona|modelo|heineken|guinness|stella artois', None),
 'alc_wine': (['alcohol'], r'\bwines?\b|champagne|prosecco|cabernet|chardonnay|pinot|merlot|sauvignon|\bros[eé]\b|riesling|malbec|zinfandel|syrah|shiraz|mimosa|sangria|\bcava\b|port wine|\bsherry\b|spritz', None),
 'alc_liquor': (['alcohol'], r'vodka|tequila|whiske?y|bourbon|scotch|\bgin\b|\brum\b|margarita|cocktail|martini|mezcal|negroni|old fashioned|manhattan|mojito|paloma|bloody mary|moscow mule|daiquiri|brandy|cognac|liqueur|limoncello|\bsoju\b|\bsake\b|aperol|hard seltzer|white claw|high noon|truly', None),
 'coffee': (['coffee_tea'], r'coffee|espresso|\blatte|cappuccino|americano|cold brew|macchiato|cortado|flat white|\bmocha|nespresso|\bdecaf|cup of joe|\bcaf[eé]\b|cappucino|proffee|crio bru', r'\btea\b|matcha|\bchai\b'),
 'tea_nonherbal': (['coffee_tea'], r'\btea\b|\bteas\b|matcha|\bchai\b|green tea|black tea|earl grey|english breakfast|oolong|sencha|genmaicha', r'herbal|chamomile|peppermint|rooibos|hibiscus|mint tea|ginger tea|lemon ginger|kombucha|yerba|tulsi|turmeric tea'),
 'fish_oily': (['fish_seafood'], r'salmon|sardines?|mackerel|herring|anchov|\btrout\b|swordfish|bluefish|\blox\b|arctic char|sablefish|black cod|caviar|\broe\b|\beel\b|unagi', None),
 'potato_fries': (['potatoes'], r'\bfries\b|french fry|tater tots?|hash ?browns?|potato wedges', None),
 'butter_only': (['butter_animal_fat'], r'\bbutter\b|\bghee\b', None),
 'snacks_edip': (['salty_snacks', 'potatoes', 'refined_grains', 'whole_grains'], r'\bchips\b|\bcrisps\b|pretzels?|popcorn|crackers?|doritos|cheetos|cheez.?its?|goldfish|\bfritos\b|tostitos|\bpuffs\b|snack mix|chex mix|triscuit|wheat thins|\britz\b', r'chocolate chips?|fish and chips|fish & chips'),
 'low_energy_bev': (['diet_drinks'], r'.', r'^(sparkling water|seltzer( water)?|la ?croix.*|bubly.*|mineral water|club soda|topo chico.*|perrier.*|san pellegrino.*|carbonated water|soda water)$'),
 'soy_milk': (['plant_milk'], r'soy ?milk|silk soy', None),
}
OVER = {  # overlay groups on all titles (weight = 1/max(n_real_groups,1)); not subtracted from parents
 'organ_meat': r'\bliver\b|\blivers\b|liverwurst|\bpate\b|p[âa]t[ée]\b|foie gras|beef heart|chicken hearts?|\btripe\b|menudo|gizzards?|sweetbreads?|beef tongue|bone marrow',
 'margarine': r'margarine|i can.?t believe it.?s not butter|earth balance|country crock|smart balance|plant butter|vegan butter|benecol|buttery spread',
 'cream_soup': r'chowder|cream of (mushroom|chicken|celery|broccoli|potato|asparagus|tomato)|\bbisque\b|creamy [a-z ]*soup|cream soup|broccoli cheddar soup|potato soup|potato leek soup',
}
dw = W['dairy'].values
# cell 41 overrides (its low_energy_bev override was malformed and is replaced in cell 42)
GP = r'athletic greens|super ?greens|greens powder|greens? (blend|supplement|drink|juice)|\bag1\b|bloom greens|amazing grass'
SUB['veg_dark_green'] = (['vegetables'], SUB['veg_dark_green'][1] + r'|caesar', GP)
SUB['veg_leafy'] = (['vegetables'], SUB['veg_leafy'][1] + r'|\bsalads?\b', GP + r'|salad dressing')
SUB['alc_liquor'] = (['alcohol'], SUB['alc_liquor'][1], r'cocktail (peanuts|sauce|shrimp|weenies|sausages?|franks|onions)')
SUB['coffee'] = (['coffee_tea'], SUB['coffee'][1], r'\btea\b|matcha|\bchai\b|coffee cake')
OVER_EXC = {'organ_meat': r'cod liver|liver flush|liver detox|liver (support|cleanse|supplement)|fish oil|liver oil|pate a choux',
            'margarine': r'butternut', 'cream_soup': None}
NONLEAFY_SALAD = r'(tuna|chicken|egg|potato|pasta|fruit|macaroni|\bmac\b|quinoa|bean|crab|lobster|ham|orzo|couscous|cucumber|tomato|caprese|broccoli|coleslaw|slaw|seaweed|beet|lentil|chickpea|farro|rice|noodle|berry|melon|shrimp|salmon|seafood|grain|corn|watermelon|panzanella) salad'
LEAFY_Q = r'grilled|crispy|buffalo|caesar|cobb|garden|green|side|house|kale|spinach|arugula|romaine|lettuce|mixed greens|spring mix|chopped|wedge|southwest|taco|greek|chef|harvest|nicoise|niçoise|power|bowl'
# cell 42
SUB['low_energy_bev'] = (['diet_drinks'], r'.', r'^(sparkling water|seltzer( water)?|la ?croix.*|bubly.*|mineral water|club soda|topo chico.*|perrier.*|san pellegrino.*|carbonated water|soda water)$|tequila|vodka|hard seltzer|high noon|white claw|truly|\bgin\b|\brum\b|whiske?y|cocktail')


def build_sub():
    SW = {}
    for k, (par, inc, exc) in SUB.items():
        hit = titles.str.contains(inc, regex=True)
        if exc: hit &= ~titles.str.contains(exc, regex=True)
        if k == 'veg_leafy':
            sal = titles.str.contains(r'\bsalads?\b', regex=True); other_leafy = titles.str.contains(SUB['veg_leafy'][1].replace(r'|\bsalads?\b', ''), regex=True)
            nonleafy = titles.str.contains(NONLEAFY_SALAD, regex=True) & ~titles.str.contains(LEAFY_Q, regex=True)
            hit &= ~(sal & nonleafy & ~other_leafy)
        SW[k] = W[par].sum(1).values * hit.values
    for k, inc in OVER.items():
        hit = titles.str.contains(inc, regex=True)
        if OVER_EXC.get(k): hit &= ~titles.str.contains(OVER_EXC[k], regex=True)
        SW[k] = hit.values / np.maximum(ng.values, 1)
    SWd = pd.DataFrame(SW, index=W.index)
    lowkw = (SWd.dairy_lowfat_kw > 0).values; cream = (SWd.dairy_cream > 0).values; plain = (SWd.dairy_plainmilk > 0).values
    SWd['dairy_lowfat'] = dw * np.where(cream & ~lowkw, 0, np.where(lowkw, 1, np.where(plain, 0.5, 0)))
    SWd['dairy_highfat'] = dw * np.where(cream & ~lowkw, 1, np.where(lowkw, 0, np.where(plain, 0.5, 1)))
    vflag = (SWd[['veg_leafy', 'veg_dark_yellow', 'veg_tomatoes', 'veg_cruciferous']] > 0).any(axis=1).values
    SWd['veg_other_edip'] = W['vegetables'].values * (~vflag)
    SWd['fish_other'] = W['fish_seafood'].values * (SWd.fish_oily.values == 0)
    return SWd


SWd = build_sub()
ALLW = pd.concat([W, SWd], axis=1)

# ---------------------------------------------------------------- cell 43: greens-powder exclusion; complete days (>= 800 kcal)
gp = titles.str.contains(GP, regex=True).values
ALLW['veg_std'] = ALLW['vegetables'].values * (~gp)
for k in ['veg_other_edip', 'veg_dark_green', 'veg_leafy', 'veg_red_orange', 'veg_dark_yellow', 'veg_tomatoes', 'veg_cruciferous']: ALLW[k] = ALLW[k].values * (~gp)
dk = ev.groupby(['USER_ID', 'day']).CALORIES.sum().rename('day_kcal').reset_index()
dk['complete'] = dk.day_kcal >= 800
cd = dk.groupby('USER_ID').agg(logged_days=('day', 'size'), complete_days=('complete', 'sum'))
L = L.merge(dk[['USER_ID', 'day', 'complete']], on=['USER_ID', 'day'], how='left')

# ---------------------------------------------------------------- cell 44: person totals; all window logs (incl. zero-kcal events) for counts
base_cols = list(W.columns)
uid = L.USER_ID.values; comp = L.complete.values.astype(bool)
kc_all = L.groupby('USER_ID').kcal.sum(); kc_cd = L[comp].groupby('USER_ID').kcal.sum()
ncd = cd.complete_days
evA = ds.dataset(me).to_table(columns=['USER_ID', 'LOG_ID', 'MEAL_TS', 'LAST_TS', 'CALORIES', 'tz_offset'], filter=ds.field('USER_ID').isin(dc.USER_ID.tolist())).to_pandas().merge(dc[['USER_ID', 'anchor_date']], on='USER_ID')
evA['day'] = (evA.MEAL_TS + pd.to_timedelta(evA.tz_offset, unit='h')).dt.normalize()
evA = evA[(evA.day >= evA.anchor_date - pd.Timedelta(days=90)) & (evA.day <= evA.anchor_date + pd.Timedelta(days=90))].sort_values('MEAL_TS')
mA = pd.merge_asof(fl, evA[['USER_ID', 'LOG_ID', 'MEAL_TS', 'LAST_TS', 'day']], left_on='TIMESTAMP', right_on='MEAL_TS', by='USER_ID', direction='backward')
mA = mA[mA.LOG_ID.notna() & (mA.TIMESTAMP <= mA.LAST_TS)].copy()
mA['title'] = mA.TITLE.fillna('').str.lower().str.strip(); mA = mA.merge(dk[['USER_ID', 'day', 'complete']], on=['USER_ID', 'day'], how='left')
mA['tpos'] = tidx.get_indexer(mA.title); print('window logs (all events)', len(mA), '| titles not among retained-event titles', int((mA.tpos < 0).sum()))

# ---------------------------------------------------------------- cell 45: beverage log counts per complete day
CNT = ['coffee', 'tea_nonherbal', 'low_energy_bev', 'alcohol', 'alc_beer', 'alc_wine', 'alc_liquor', 'coffee_tea', 'diet_drinks']
extra = pd.Series(mA.loc[mA.tpos < 0, 'title'].unique())


def base_hit(ts, g_):
    r = d.set_index('group').loc[g_]; t_ = ts
    if isinstance(r.exclude_mask_regex, str) and r.exclude_mask_regex.strip(): t_ = ts.str.replace(r.exclude_mask_regex, ' ', regex=True)
    return t_.str.contains(r.include_regex, regex=True)


EB = {}
for g_ in ['coffee_tea', 'alcohol', 'diet_drinks']: EB[g_] = base_hit(extra, g_)
for k in ['coffee', 'tea_nonherbal', 'low_energy_bev', 'alc_beer', 'alc_wine', 'alc_liquor']:
    par, inc, exc = SUB[k]; h = extra.str.contains(inc, regex=True)
    if exc: h &= ~extra.str.contains(exc, regex=True)
    EB[k] = h & EB[par[0]]
EBd = pd.DataFrame(EB); EBd.index = extra.values
Bk = (ALLW[CNT] > 0)
B = pd.concat([Bk, EBd[CNT]]); B = B[~B.index.duplicated()]
Bv = B.reindex(mA.title).values.astype(float)
# pandas 2.3 (session) silently downcast this object column to bool in fillna; made explicit for pandas 3
dfc = pd.DataFrame(Bv * mA.complete.fillna(False).astype(bool).values[:, None], columns=CNT); dfc['USER_ID'] = mA.USER_ID.values
C_cd = dfc.groupby('USER_ID').sum().reindex(cd.index).fillna(0)
cnt_day = C_cd.div(ncd, axis=0)

# ---------------------------------------------------------------- cells 46-47: dairy-fat / greens splits; energy aggregates; densities
lowkw = (ALLW.dairy_lowfat_kw > 0).values; cream = (ALLW.dairy_cream > 0).values; chz = (ALLW.dairy_cheese > 0).values
ALLW['hf_cream'] = dw * (cream & ~lowkw); ALLW['hf_cheese'] = dw * (chz & ~lowkw & ~cream)
ALLW['hf_other'] = ALLW.dairy_highfat.values - ALLW.hf_cream.values - ALLW.hf_cheese.values
ALLW['dg_leafy'] = ALLW.veg_dark_green.values * (ALLW.veg_leafy.values > 0); ALLW['dg_nonleafy'] = ALLW.veg_dark_green.values - ALLW.dg_leafy.values
ALLW['veg_nonleafy'] = ALLW.veg_std.values - ALLW.veg_leafy.values
ALLW['ssb_plus_juice'] = ALLW.sugary_drinks.values + ALLW.fruit_juice.values
ALLW['addsug_src'] = ALLW.sweets_desserts.values + ALLW.sugary_drinks.values
ALLW['hf_cheese'] = np.minimum(ALLW.hf_cheese.values, ALLW.dairy_highfat.values - ALLW.hf_cream.values)   # cell 47 fix
ALLW['hf_other'] = (ALLW.dairy_highfat.values - ALLW.hf_cream.values - ALLW.hf_cheese.values).clip(min=0)
assert (ALLW.hf_other > -1e-12).all() and (ALLW.veg_nonleafy > -1e-12).all()   # the cell-46 assert, after the cell-47 fix
Av = ALLW.values; cols = list(ALLW.columns)


def agg(vals, mask=None):
    Xv = Av[L.tpos.values] * vals[:, None]
    if mask is not None: Xv = Xv * mask[:, None]
    df = pd.DataFrame(Xv, columns=cols); df['USER_ID'] = uid; return df.groupby('USER_ID').sum()


K_all = agg(L.kcal.values); K_cd = agg(L.kcal.values, comp)
SUGP = agg(4 * L.sugar.fillna(0).values)['addsug_src']; SUGA = L.groupby('USER_ID').sugar_added.sum() * 4
SH = K_all.div(kc_all, axis=0); kcpd = (kc_cd / ncd)
# per-column density g/kcal from fully mass-covered logs (first mass rule) with weight > 0
fullv = ((L.mass_cov >= 0.999) & (L.kcal > 0)).values; gpk = (L.grams / L.kcal).values; Wl = Av[L.tpos.values]
dens_c = {}
for j, c_ in enumerate(cols):
    sel = fullv & (Wl[:, j] > 0); dens_c[c_] = float(np.median(gpk[sel])) if sel.sum() > 50 else np.nan

# ---------------------------------------------------------------- cell 48: densities from single-group titles
single = (ng.values == 1)[L.tpos.values]
dens_s = {}
for j, c_ in enumerate(cols):
    sel = fullv & single & (Wl[:, j] > 0.999)
    dens_s[c_] = float(np.median(gpk[sel])) if sel.sum() >= 30 else np.nan
del Wl

# ---------------------------------------------------------------- cell 49: intake helpers
dens_es = {k: (dens_s[k] if not np.isnan(dens_s[k]) else dens_c[k]) for k in cols}
U = cd.index
gpd = lambda c_: (G_cd[c_] / ncd).reindex(U)          # G_cd is defined in cell 53 below (late-bound, as in the session)
sh = lambda c_: SH[c_].reindex(U)
kpd_ = lambda c_: (K_cd[c_] / ncd).reindex(U)
def cnt_srv(c_): return cnt_day[c_].reindex(U)
def cnt_es(c_): return cnt_day[c_].reindex(U) * 2000 / kcpd.reindex(U)
alc_other = (cnt_day['alcohol'] - cnt_day[['alc_beer', 'alc_wine', 'alc_liquor']].sum(1)).clip(lower=0).reindex(U)

# ---------------------------------------------------------------- cell 50: gram-weight matrix (split mixed titles by group density)
dbase = np.array([dens_es.get(g_) if not np.isnan(dens_es.get(g_, np.nan)) else dens_es['unmapped'] for g_ in base_cols])
D = (W.values * dbase).sum(1); D[D == 0] = dens_es['unmapped']
GWb = pd.DataFrame(W.values * dbase / D[:, None], columns=base_cols, index=W.index)


def build_sub_w(Wm, Wraw):
    S = {}
    for k, (par, inc, exc) in SUB.items():
        hit = (ALLW_hits[k] > 0)
        S[k] = Wm[par].sum(1).values * hit
    for k in OVER: S[k] = (ALLW_hits[k] > 0) * (Wraw[k] * dens_es[k] / D)
    S = pd.DataFrame(S, index=Wm.index)
    dwm = Wm['dairy'].values
    S['dairy_lowfat'] = dwm * np.where(cream & ~lowkw, 0, np.where(lowkw, 1, np.where(plain, 0.5, 0)))
    S['dairy_highfat'] = dwm * np.where(cream & ~lowkw, 1, np.where(lowkw, 0, np.where(plain, 0.5, 1)))
    vflag = (ALLW_hits[['veg_leafy', 'veg_dark_yellow', 'veg_tomatoes', 'veg_cruciferous']] > 0).any(axis=1).values
    S['veg_other_edip'] = Wm['vegetables'].values * (~vflag) * (~gp)
    S['fish_other'] = Wm['fish_seafood'].values * (ALLW_hits.fish_oily.values == 0)
    for k in ['veg_dark_green', 'veg_leafy', 'veg_red_orange', 'veg_dark_yellow', 'veg_tomatoes', 'veg_cruciferous']: S[k] = S[k].values * (~gp)
    S['veg_std'] = Wm['vegetables'].values * (~gp)
    S['hf_cream'] = dwm * (cream & ~lowkw); S['hf_cheese'] = np.minimum(dwm * (chz & ~lowkw & ~cream), S['dairy_highfat'].values - S['hf_cream'].values)
    S['hf_other'] = (S['dairy_highfat'].values - S['hf_cream'].values - S['hf_cheese'].values).clip(min=0)
    S['dg_leafy'] = S['veg_dark_green'].values * (ALLW_hits.veg_leafy.values > 0); S['dg_nonleafy'] = S['veg_dark_green'].values - S['dg_leafy'].values
    S['veg_nonleafy'] = S['veg_std'].values - S['veg_leafy'].values
    S['ssb_plus_juice'] = Wm.sugary_drinks.values + Wm.fruit_juice.values; S['addsug_src'] = Wm.sweets_desserts.values + Wm.sugary_drinks.values
    return pd.concat([Wm, S], axis=1)[cols]


ALLW_hits = ALLW.copy()   # energy-weight matrix; >0 used as hit indicators
plain = (ALLW.dairy_plainmilk > 0).values
GW = build_sub_w(GWb, ALLW); GWv = GW.values

# ---------------------------------------------------------------- cell 52
def aggG(vals, mask):
    Xv = GWv[L.tpos.values] * (vals * mask)[:, None]; df = pd.DataFrame(Xv, columns=cols); df['USER_ID'] = uid; return df.groupby('USER_ID').sum()


# ---------------------------------------------------------------- cell 53: final mass rule; per-log grams estimate (capped 3,000 g); grams on complete days
mn['mass_ok'] = (mn.mg > 0) & (mn.kpg <= 9.5) & ~eqq & (mn.mg <= 2000) & ((mn.kpg >= 0.02) | (mn.CALORIES < 5))
gg = mn.assign(x=mn.mg.where(mn.mass_ok, 0), y=mn.CALORIES.where(mn.mass_ok, 0)).groupby('LOG_ID')[['x', 'y']].sum()
L = L.drop(columns=['grams', 'kcal_massok', 'mass_cov', 'grams_est', 'gpk_est'], errors='ignore').merge(gg.rename(columns={'x': 'grams', 'y': 'kcal_massok'}), left_on='LID', right_index=True, how='left')
L['mass_cov'] = np.where(L.kcal > 0, L.kcal_massok / L.kcal, (L.grams > 0).astype(float))
dt = (W.values * dbase).sum(1)  # title density from single-group densities
own = np.where((L.mass_cov >= 0.8) & (L.kcal_massok > 0), L.grams / L.kcal_massok.replace(0, np.nan), np.nan)
dl = np.where(np.isnan(own), dt[L.tpos.values], own)
L['grams_est'] = (L.grams + (L.kcal - L.kcal_massok).clip(lower=0) * dl).clip(upper=3000)
comp = L.complete.values.astype(bool); uid = L.USER_ID.values
print('energy with logged mass (complete days) %', round(100 * L.kcal_massok[comp].sum() / L.kcal[comp].sum(), 2),
      '| grams imputed %', round(100 * (1 - L.grams[comp].sum() / L.grams_est[comp].sum()), 2))
G_cd = aggG(L.grams_est.values, comp)

# ---------------------------------------------------------------- cell 54: intakes (srv and es variants)
SPEC = [  # name, kind, column(s) with grams/serving, unit label
 ('veg_serv', 'g', [('veg_nonleafy', 80), ('veg_leafy', 50)], 'servings: 1/2 cup non-leafy = 80 g; 1 cup raw leafy = 50 g'),
 ('fruit_whole_serv', 'g', [('fruit', 100)], 'servings: 1 medium fruit / 1/2 cup berries = 100 g'),
 ('fruit_juice_8oz', 'g', [('fruit_juice', 226.8)], '8 fl oz = 226.8 g'),
 ('fruit_juice_6oz', 'g', [('fruit_juice', 170.1)], 'small glass 6 fl oz = 170.1 g'),
 ('ssb_8oz', 'g', [('sugary_drinks', 226.8)], '8 fl oz = 226.8 g'),
 ('ssb_can', 'g', [('sugary_drinks', 354.9)], '12 fl oz can = 354.9 g'),
 ('nuts_serv', 'g', [('nuts_seeds', 28.35)], '1 oz = 28.35 g'),
 ('legume_serv', 'g', [('legumes', 90)], '1/2 cup cooked = 90 g'),
 ('red_meat_serv', 'g', [('red_meat', 113.4)], '4 oz = 113.4 g'),
 ('proc_meat_serv', 'g', [('processed_meat', 42.5)], '1.5 oz = 42.5 g'),
 ('organ_meat_serv', 'g', [('organ_meat', 113.4)], '4 oz = 113.4 g'),
 ('poultry_serv', 'g', [('poultry', 113.4)], '4 oz = 113.4 g'),
 ('fish_g', 'g', [('fish_seafood', 1)], 'grams'),
 ('fish_oily_g', 'g', [('fish_oily', 1)], 'grams'),
 ('fish_other_serv', 'g', [('fish_other', 113.4)], '4 oz = 113.4 g'),
 ('eggs_serv', 'g', [('eggs', 50)], '1 egg = 50 g'),
 ('lowfat_dairy_serv', 'g', [('dairy_lowfat', 240)], '8 oz milk / 1 cup yogurt = 240 g'),
 ('highfat_dairy_serv', 'g', [('hf_cheese', 28.35), ('hf_cream', 15), ('hf_other', 244)], 'cheese 1 oz; cream/sour cream 1 Tbsp = 15 g; whole milk 8 oz = 244 g'),
 ('veg_other_serv', 'g', [('veg_other_edip', 80)], '1/2 cup = 80 g'),
 ('veg_dyellow_serv', 'g', [('veg_dark_yellow', 100)], '1/2 cup = 100 g'),
 ('veg_leafy_serv', 'g', [('veg_leafy', 50)], '1 serving lettuce / 1/2 cup spinach = 50 g'),
 ('tomato_serv', 'g', [('veg_tomatoes', 120)], '1 tomato / 1/2 cup sauce = 120 g'),
 ('snacks_serv', 'g', [('snacks_edip', 28.35)], '1 oz = 28.35 g'),
 ('pizza_serv', 'g', [('pizza', 214)], '2 slices = 214 g'),
 ('fries_serv', 'g', [('potato_fries', 113.4)], '4 oz = 113.4 g'),
 ('cream_soup_serv', 'g', [('cream_soup', 245)], '1 cup = 245 g'),
 ('margarine_serv', 'g', [('margarine', 5)], '1 pat = 5 g'),
 ('butter_serv', 'g', [('butter_only', 5)], '1 pat = 5 g'),
 ('beer_serv', 'g', [('alc_beer', 340.2)], '12 fl oz = 340.2 g'),
 ('wine_serv', 'g', [('alc_wine', 113.4)], '4 fl oz = 113.4 g'),
 ('wg_kcal', 'k', [('whole_grains', 1)], 'kcal from whole-grain foods'),
 ('wg_ozeq', 'k', [('whole_grains', 100)], 'oz-eq = 100 kcal (energy-based)'),
 ('rg_ozeq', 'k', [('refined_grains', 100)], 'oz-eq = 100 kcal (energy-based)'),
 ('coffee_cups', 'n', [('coffee', 1)], 'logs (1 log = 1 cup)'),
 ('tea_cups', 'n', [('tea_nonherbal', 1)], 'logs (1 log = 1 cup)'),
 ('lowen_bev_serv', 'n', [('low_energy_bev', 1)], 'logs (1 log = 1 can/glass)'),
]


def build_intakes():
    out = {}
    for n, kind, parts, unit in SPEC:
        a = 0; b = 0
        for c_, q_ in parts:
            if kind == 'g': a = a + gpd(c_) / q_; b = b + sh(c_) * 2000 * dens_es[c_] / q_
            elif kind == 'k': a = a + kpd_(c_) / q_; b = b + sh(c_) * 2000 / q_
            else: a = a + cnt_srv(c_); b = b + cnt_es(c_)
        out[n + '_srv'] = a; out[n + '_es'] = b
    out['alcohol_drinks_srv'] = gpd('alc_beer') / 340.2 + gpd('alc_wine') / 113.4 + cnt_srv('alc_liquor') + alc_other
    out['alcohol_drinks_es'] = f.set_index('USER_ID').alcohol_logs_per_logged_day.reindex(U)
    return pd.DataFrame(out)


INT = build_intakes()

# ---------------------------------------------------------------- cell 55: AHEI-2010 partial, DASH-7 partial, EDIP, EDIH
sex = dc.set_index('USER_ID').sex.reindex(U)
male = sex.astype(str).str.lower().str.startswith('m')
def up(x, cut, pts=10): return (pts * np.clip(x / cut, 0, 1))
def down(x, cut, pts=10): return (pts * (1 - np.clip(x / cut, 0, 1)))
def rng_down(x, lo, hi, pts=10): return pts * np.clip((hi - x) / (hi - lo), 0, 1)   # pts at <=lo, 0 at >=hi
def quint(x):
    n = x.notna().sum(); r = x.rank(method='min'); return np.floor((r - 1) / n * 5) + 1
S = pd.DataFrame(index=U)
addsug_proxy = (SUGP / kc_all * 100).reindex(U); addsug_reported = (SUGA / kc_all * 100).reindex(U)
EDIP_W = {'proc_meat_serv': 165.03, 'red_meat_serv': 140.19, 'organ_meat_serv': 144.61, 'fish_other_serv': 252.45, 'veg_other_serv': 136.14, 'rg_ozeq': 81.21,
          'ssb_can': 156.85, 'lowen_bev_serv': 94.77, 'tomato_serv': 167.92, 'beer_serv': -136.99, 'wine_serv': -249.70, 'tea_cups': -42.25, 'coffee_cups': -83.18,
          'veg_dyellow_serv': -165.37, 'veg_leafy_serv': -190.29, 'snacks_serv': -45.08, 'fruit_juice_6oz': -58.95, 'pizza_serv': -1175.21}   # Tabung 2016 J Nutr Table 1 (x1000)
EDIH_W = {'red_meat_serv': 0.250, 'lowen_bev_serv': 0.053, 'cream_soup_serv': 0.787, 'proc_meat_serv': 0.199, 'margarine_serv': 0.054, 'poultry_serv': 0.183,
          'butter_serv': 0.094, 'fries_serv': 0.581, 'fish_other_serv': 0.172, 'ssb_can': 0.104, 'tomato_serv': 0.095, 'lowfat_dairy_serv': 0.025, 'eggs_serv': 0.124,
          'wine_serv': -0.165, 'coffee_cups': -0.035, 'fruit_whole_serv': -0.029, 'highfat_dairy_serv': -0.046, 'veg_leafy_serv': -0.055}   # Tabung 2016 Br J Nutr Table 1
for v in ['srv', 'es']:
    g = lambda n: INT[f'{n}_{v}']
    # ---- AHEI-2010 partial (Chiuve 2012 Table 1) ----
    S[f'ahei_veg_{v}'] = up(g('veg_serv'), 5)
    S[f'ahei_fruit_{v}'] = up(g('fruit_whole_serv'), 4)
    wg_g = g('wg_kcal') / 3.6; S[f'ahei_wg_g_{v}'] = wg_g
    S[f'ahei_wholegrain_{v}'] = np.where(male, up(wg_g, 90), up(wg_g, 75))
    S[f'ahei_ssb_juice_{v}'] = down(g('ssb_8oz') + g('fruit_juice_8oz'), 1)
    S[f'ahei_nuts_legumes_{v}'] = up(g('nuts_serv') + g('legume_serv'), 1)
    S[f'ahei_red_proc_meat_{v}'] = down(g('red_meat_serv') + g('proc_meat_serv'), 1.5)
    S[f'ahei_n3_fish_{v}'] = up(g('fish_g'), 32.4)
    S[f'ahei_n3_oilyfish_{v}'] = up(g('fish_oily_g'), 32.4)
    a = INT[f'alcohol_drinks_{v}']; hi = np.where(male, 2.0, 1.5); top = np.where(male, 3.5, 2.5)
    alc = np.where(a <= 0.125, 2.5, np.where(a < 0.5, 2.5 + 7.5 * (a - 0.125) / (0.5 - 0.125), np.where(a <= hi, 10, np.where(a >= top, 0, 10 * (top - a) / (top - hi)))))
    S[f'ahei_alcohol_{v}'] = alc
    comps = ['veg', 'fruit', 'wholegrain', 'ssb_juice', 'nuts_legumes', 'red_proc_meat', 'n3_fish', 'alcohol']
    S[f'ahei2010_partial_{v}'] = S[[f'ahei_{c}_{v}' for c in comps]].sum(1)
    S[f'ahei2010_partial_pct_{v}'] = S[f'ahei2010_partial_{v}'] / 80 * 100
    # ---- DASH (Fung 2008) 7 of 8 components, quintiles ----
    dcomp = {'fruit': g('fruit_whole_serv') + g('fruit_juice_8oz'), 'veg': g('veg_serv'), 'nuts_legumes': g('nuts_serv') + g('legume_serv'),
             'wholegrain': g('wg_ozeq'), 'lowfat_dairy': g('lowfat_dairy_serv'), 'red_proc_meat': g('red_meat_serv') + g('proc_meat_serv'), 'sweet_bev': g('ssb_8oz')}
    for k, x in dcomp.items():
        S[f'dash_{k}_intake_{v}'] = x
        q = quint(x); S[f'dash_{k}_{v}'] = (6 - q) if k in ('red_proc_meat', 'sweet_bev') else q
    S[f'dash7_partial_{v}'] = S[[f'dash_{k}_{v}' for k in dcomp]].sum(1)
    S[f'dash7_partial_rescaled8_{v}'] = S[f'dash7_partial_{v}'] * 8 / 7
    # ---- EDIP (Tabung 2016 J Nutr Table 1; weights x1000, score/1000) ----
    S[f'edip_{v}'] = sum(w * g(k) for k, w in EDIP_W.items()) / 1000
    # ---- EDIH (Tabung 2016 Br J Nutr Table 1) ----
    S[f'edih_{v}'] = sum(w * g(k) for k, w in EDIH_W.items())
    # (the session also added ed_int_* copies of the EDIP/EDIH intakes here; cell 64 drops them again)

# ---------------------------------------------------------------- cell 56: PHDI (energy shares) and HEI-2020 partial
def optimum(x, mid, upper, pts=10):  # 0 at 0 -> pts at mid -> 0 at upper and above
    return np.where(x <= mid, pts * np.clip(x / mid, 0, 1), pts * np.clip((upper - x) / (upper - mid), 0, 1))
Pc = lambda c_: sh(c_) * 100
ph = {}
ph['nuts'] = up(Pc('nuts_seeds'), 11.6); ph['legumes'] = up(Pc('legumes'), 11.4); ph['fruits'] = up(Pc('fruit') + Pc('fruit_juice'), 5.0)
ph['vegetables'] = up(Pc('veg_std'), 3.1); ph['whole_cereals'] = up(Pc('whole_grains'), 32.4)
ph['eggs'] = optimum(Pc('eggs'), 0.8, 1.5); ph['fish'] = optimum(Pc('fish_seafood'), 1.6, 5.7); ph['tubers'] = optimum(Pc('potatoes'), 1.6, 3.1)
ph['dairy'] = optimum(Pc('dairy') - Pc('dairy_cream'), 6.1, 12.2); ph['veg_oils'] = optimum(Pc('plant_oils_avocado'), 16.5, 30.7)
vt = Pc('veg_std'); dgv = np.where(vt > 0, Pc('veg_dark_green') / vt.replace(0, np.nan) * 100, np.nan); rov = np.where(vt > 0, Pc('veg_red_orange') / vt.replace(0, np.nan) * 100, np.nan)
ph['dgv_ratio'] = np.nan_to_num(optimum(dgv, 29.5, 100, 5)); ph['rov_ratio'] = np.nan_to_num(optimum(rov, 38.5, 100, 5))
ph['red_meat'] = down(Pc('red_meat') + Pc('processed_meat'), 2.4)
chick = Pc('poultry') + (Pc('eggs') - 1.5).clip(lower=0) + (Pc('fish_seafood') - 5.7).clip(lower=0); ph['chicken_subs'] = down(chick, 5.0)
ph['animal_fats'] = down(Pc('butter_animal_fat') + Pc('dairy_cream'), 1.4)
ph['added_sugars'] = down(addsug_proxy, 4.8)
for k, v_ in ph.items(): S[f'phdi_{k}_es'] = v_
S['phdi_dgv_ratio_pct'] = dgv; S['phdi_rov_ratio_pct'] = rov
S['phdi_es'] = S[[f'phdi_{k}_es' for k in ph]].sum(1)
S['phdi_added_sugars_reported_es'] = down(addsug_reported, 4.8)
S['phdi_alt_reported_addsugar_es'] = S['phdi_es'] - S['phdi_added_sugars_es'] + S['phdi_added_sugars_reported_es']
S['phdi_no_addsugar_es'] = S['phdi_es'] - S['phdi_added_sugars_es']
HU = {  # unit -> list of (column, grams per unit) ; 'k' = energy-based
 'total_fruit': [('fruit', 150), ('fruit_juice', 248)], 'whole_fruit': [('fruit', 150)],
 'total_veg': [('veg_nonleafy', 160), ('veg_leafy', 100), ('legumes', 172)],
 'greens_beans': [('dg_leafy', 100), ('dg_nonleafy', 160), ('legumes', 172)],
 'dairy': [('dairy_lowfat', 245), ('hf_cheese', 42.5), ('hf_other', 245), ('soy_milk', 245)],
 'total_protein': [('red_meat', 28.35), ('processed_meat', 28.35), ('poultry', 28.35), ('fish_seafood', 28.35), ('eggs', 50), ('nuts_seeds', 14.2), ('legumes', 43)],
 'seafood_plant': [('fish_seafood', 28.35), ('nuts_seeds', 14.2), ('legumes', 43)]}
HSTD = {'total_fruit': (0.8, 5), 'whole_fruit': (0.4, 5), 'total_veg': (1.1, 5), 'greens_beans': (0.2, 5), 'whole_grains': (1.5, 10), 'dairy': (1.3, 10), 'total_protein': (2.5, 5), 'seafood_plant': (0.8, 5)}
for v in ['srv', 'es']:
    for hc, parts in HU.items():
        if v == 'srv': amt = sum(gpd(c_) / q_ for c_, q_ in parts) / kcpd.reindex(U) * 1000
        else: amt = sum(sh(c_) * 1000 * dens_es[c_] / q_ for c_, q_ in parts)
        S[f'hei_{hc}_density_{v}'] = amt
    S[f'hei_whole_grains_density_{v}'] = (kpd_('whole_grains') / kcpd.reindex(U) * 1000 / 100) if v == 'srv' else sh('whole_grains') * 1000 / 100
    S[f'hei_refined_grains_density_{v}'] = (kpd_('refined_grains') / kcpd.reindex(U) * 1000 / 100) if v == 'srv' else sh('refined_grains') * 1000 / 100
    for hc, (std, pts) in HSTD.items(): S[f'hei_{hc}_{v}'] = up(S[f'hei_{hc}_density_{v}'], std, pts)
    S[f'hei_refined_grains_{v}'] = rng_down(S[f'hei_refined_grains_density_{v}'], 1.8, 4.3)
    S[f'hei_added_sugars_proxy_{v}'] = rng_down(addsug_proxy, 6.5, 26)
    core = [f'hei_{c}_{v}' for c in list(HSTD) + ['refined_grains']]
    S[f'hei2020_partial_{v}'] = S[core].sum(1)
    S[f'hei2020_partial_pct_{v}'] = S[f'hei2020_partial_{v}'] / 60 * 100
    S[f'hei2020_partial_addsug_{v}'] = S[f'hei2020_partial_{v}'] + S[f'hei_added_sugars_proxy_{v}']

# ---------------------------------------------------------------- cell 60: AHEI with oily fish only (n-3 sensitivity)
for v in ['srv', 'es']:
    S[f'ahei2010_partial_oilyfish_{v}'] = S[f'ahei2010_partial_{v}'] - S[f'ahei_n3_fish_{v}'] + S[f'ahei_n3_oilyfish_{v}']

# ---------------------------------------------------------------- cell 64: assemble and write
cmask = L.complete.values.astype(bool)
cov_person = (L[cmask].groupby('USER_ID').kcal_massok.sum() / L[cmask].groupby('USER_ID').kcal.sum()).reindex(U)
subshare = SH[[c_ for c_ in SWd.columns.tolist() + ['veg_std', 'dg_leafy', 'dg_nonleafy', 'veg_nonleafy', 'hf_cream', 'hf_cheese', 'hf_other'] if c_ in SH]].reindex(U)
subshare = subshare.loc[:, ~subshare.columns.duplicated()].add_prefix('es_share_')
OUT = pd.DataFrame(index=U)
OUT['n_complete_days'] = ncd.reindex(U); OUT['kcal_complete_day_mean'] = kcpd.reindex(U); OUT['mass_grams_energy_coverage'] = cov_person
OUT['added_sugar_pct_proxy'] = addsug_proxy; OUT['added_sugar_pct_reported'] = addsug_reported
OUT = OUT.join(S).join(INT.add_prefix('int_')).join(subshare)
OUT = OUT.loc[:, ~OUT.columns.duplicated()]
OUT = OUT.drop(columns=[c_ for c_ in OUT.columns if c_.startswith('ed_int_')])
OUT.index.name = 'USER_ID'; OUT = OUT.reset_index()
assert len(OUT) == 3973 and OUT.USER_ID.is_unique
main = ['phdi_es', 'dash7_partial_srv', 'dash7_partial_es', 'dash7_partial_rescaled8_srv', 'dash7_partial_rescaled8_es', 'edip_srv', 'edip_es', 'edih_srv', 'edih_es', 'ahei2010_partial_srv', 'ahei2010_partial_es', 'hei2020_partial_srv', 'hei2020_partial_es']
print('missing in main scores', OUT[main].isna().sum().sum(), '| n cols', OUT.shape[1])
print('mass coverage per person: median', round(cov_person.median(), 3), 'P5', round(cov_person.quantile(.05), 3))
OUT.to_parquet(P.out('diet_scores_standard.parquet'), index=False)
print('wrote', P.out('diet_scores_standard.parquet'), OUT.shape, f'{time.time() - t00:.0f}s')
