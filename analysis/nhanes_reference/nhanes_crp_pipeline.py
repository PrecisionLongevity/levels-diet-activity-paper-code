# NHANES CRP replication of Levels diet-score / food-group / profile hsCRP associations.
# Cycles with CRP and individual-food recalls: 2005-06 (CRP_D), 2007-08 (CRP_E), 2009-10 (CRP_F), 2015-16 (HSCRP_I).
import os, re, numpy as np, pandas as pd
from scipy import stats
P = 'nhanes'
CYC = {'D': 2005, 'E': 2007, 'F': 2009, 'I': 2015}
FPEDV = {'D': '0506', 'E': '0708', 'F': '0910', 'I': '1516'}
LOG = []
def log(*a):
    s = ' '.join(str(x) for x in a); LOG.append(s); print(s)
def rd(f, s):
    p = f'{P}/{f}_{s}.xpt'
    return pd.read_sas(p, format='xport', encoding='latin1') if os.path.exists(p) else None
kw = lambda p: re.compile(p, re.I)

# ---------------- A. person-level sample ----------------
DMRX = kw(r'METFORMIN|INSULIN|GLIPIZIDE|GLYBURIDE|GLIMEPIRIDE|PIOGLITAZONE|ROSIGLITAZONE|SITAGLIPTIN|SAXAGLIPTIN|LINAGLIPTIN|ALOGLIPTIN|EXENATIDE|LIRAGLUTIDE|DULAGLUTIDE|SEMAGLUTIDE|CANAGLIFLOZIN|DAPAGLIFLOZIN|EMPAGLIFLOZIN|REPAGLINIDE|NATEGLINIDE|ACARBOSE|MIGLITOL|CHLORPROPAMIDE|TOLBUTAMIDE|TOLAZAMIDE|PRAMLINTIDE|GLICLAZIDE')
rows = []
for s, yr in CYC.items():
    demo = rd('DEMO', s)[['SEQN', 'RIDAGEYR', 'RIAGENDR', 'RIDRETH1', 'SDMVSTRA', 'SDMVPSU', 'RIDEXPRG', 'RIDSTATR']]
    if s == 'I':
        crp = rd('HSCRP', s)[['SEQN', 'LBXHSCRP']].rename(columns={'LBXHSCRP': 'crp_mgL'})
    else:
        c = rd('CRP', s); crp = c[['SEQN']].assign(crp_mgL=c.LBXCRP * 10)      # mg/dL -> mg/L
    diq = rd('DIQ', s); oral = [c for c in ['DIQ070', 'DID070'] if c in diq]
    diq = diq[['SEQN', 'DIQ010', 'DIQ050'] + oral].rename(columns={oral[0]: 'DIQ070'})
    ghb = rd('GHB', s); bmx = rd('BMX', s)[['SEQN', 'BMXBMI']]
    rx = rd('RXQ_RX', s); rx['RXDDRUG'] = rx.RXDDRUG.astype(str)
    rxp = rx.groupby('SEQN').RXDDRUG.agg(lambda x: ' | '.join(x)).reset_index(); rxp['dm_med'] = rxp.RXDDRUG.str.contains(DMRX)
    t1 = rd('DR1TOT', s)[['SEQN', 'DR1DRSTZ', 'WTDRD1']]; t2 = rd('DR2TOT', s)[['SEQN', 'DR2DRSTZ', 'WTDR2D']]
    d = (demo.merge(crp, on='SEQN', how='left').merge(diq, on='SEQN', how='left').merge(ghb, on='SEQN', how='left')
         .merge(bmx, on='SEQN', how='left').merge(rxp[['SEQN', 'dm_med']], on='SEQN', how='left')
         .merge(t1, on='SEQN', how='left').merge(t2, on='SEQN', how='left'))
    d['cycle'] = s; d['cycle_year'] = yr; rows.append(d)
A = pd.concat(rows, ignore_index=True); A['dm_med'] = A.dm_med.fillna(False).astype(bool)
A['day1_ok'] = A.DR1DRSTZ == 1; A['day2_ok'] = A.DR2DRSTZ == 1
flow = []; m = pd.Series(True, index=A.index)
def step(lbl, cond):
    global m; m = m & cond; flow.append((lbl, int(m.sum())))
step('MEC-examined, 4 cycles with CRP (2005-2010, 2015-2016)', A.RIDSTATR == 2)
step('Age 20-79', A.RIDAGEYR.between(20, 79))
step('Not pregnant', A.RIDEXPRG.ne(1))
step('No diagnosed diabetes (DIQ010=1)', A.DIQ010.ne(1))
step('No insulin / diabetic pills (DIQ050, DIQ070/DID070) or glucose-lowering drug in RXQ_RX', ~((A.DIQ050 == 1) | (A.DIQ070 == 1) | A.dm_med))
step('HbA1c measured and <6.5%', A.LBXGH < 6.5)
step('CRP measured', A.crp_mgL.notna())
step('CRP <=10 mg/L', A.crp_mgL <= 10)
step('Reliable day-1 recall (DR1DRSTZ=1; day-1 dietary weight >0)', A.day1_ok & (A.WTDRD1 > 0))
A['elig'] = m

# ---------------- B. recall items ----------------
items, desc = [], []
for s in CYC:
    for day in (1, 2):
        d = rd(f'DR{day}IFF', s)
        cols = {f'DR{day}IFDCD': 'code', f'DR{day}IGRMS': 'grams', f'DR{day}IKCAL': 'kcal', f'DR{day}IPROT': 'prot',
                f'DR{day}ICARB': 'carb', f'DR{day}ITFAT': 'fat', f'DR{day}IFIBE': 'fiber', f'DR{day}ISUGR': 'sugar',
                f'DR{day}IALCO': 'alco', f'DR{day}FS': 'source'}
        d = d[['SEQN'] + list(cols)].rename(columns=cols); d['day'] = day; d['cycle'] = s
        ok = A.loc[A.elig & A[f'day{day}_ok'], 'SEQN']
        items.append(d[d.SEQN.isin(ok)])
    f = rd('DRXFCD', s); f['cycle'] = s; desc.append(f[['DRXFDCD', 'DRXFCLD', 'cycle']])
I = pd.concat(items, ignore_index=True); I['code'] = I.code.astype(int)
FD = pd.concat(desc).rename(columns={'DRXFDCD': 'code', 'DRXFCLD': 'desc'}); FD['code'] = FD.code.astype(int)
FD = FD.sort_values('cycle').drop_duplicates('code', keep='last')
I = I.merge(FD[['code', 'desc']], on='code', how='left'); I['desc'] = I.desc.fillna('')
# FPED per 100 g, version-matched
F = []
for s, y in FPEDV.items():
    raw = list(pd.read_excel(f'{P}/FPED_{y}.xls', sheet_name=None, header=None).values())[0]
    hr = raw.index[raw.apply(lambda r: r.astype(str).str.contains('FOODCODE', case=False).any(), axis=1)][0]
    df = raw.iloc[hr + 1:].copy(); df.columns = [str(c).strip().split(' (')[0] for c in raw.iloc[hr]]
    if 'MODCODE' in df: df = df[pd.to_numeric(df.MODCODE, errors='coerce').fillna(0) == 0]
    df['code'] = pd.to_numeric(df.FOODCODE, errors='coerce'); df = df.dropna(subset=['code']); df['code'] = df.code.astype(int); df['cycle'] = s
    F.append(df)
F = pd.concat(F, ignore_index=True)
FPC = ['F_TOTAL', 'F_JUICE', 'V_TOTAL', 'V_DRKGR', 'V_REDOR_TOTAL', 'V_REDOR_TOMATO', 'V_REDOR_OTHER', 'V_STARCHY_POTATO', 'V_OTHER', 'V_LEGUMES',
       'G_WHOLE', 'G_REFINED', 'PF_MEAT', 'PF_CUREDMEAT', 'PF_ORGAN', 'PF_POULT', 'PF_SEAFD_HI', 'PF_SEAFD_LOW', 'PF_MPS_TOTAL', 'PF_EGGS',
       'PF_SOY', 'PF_NUTSDS', 'PF_LEGUMES', 'D_MILK', 'D_YOGURT', 'D_CHEESE', 'D_TOTAL', 'OILS', 'SOLID_FATS', 'ADD_SUGARS']
F[FPC] = F[FPC].apply(pd.to_numeric, errors='coerce')
I = I.merge(F[['code', 'cycle'] + FPC], on=['code', 'cycle'], how='left')
log('items', len(I), 'FPED unmatched share of kcal', round((I.kcal * I.F_TOTAL.isna()).sum() / I.kcal.sum(), 5))
for c in FPC: I[c] = I[c].fillna(0) * I.grams / 100

# ---------------- C. food classification ----------------
WG = kw(r'whole wheat|whole grain|100% whole|wholegrain|\boat|brown rice|wild rice|bulgur|quinoa|barley|buckwheat|popcorn|\brye\b|multigrain|bran\b|granola|shredded wheat|wheat germ|cheerios|whole-wheat')
DIET = kw(r'\bdiet\b|low calorie|sugar free|sugar-free|unsweetened|sweetened with low calorie|zero|reduced sugar|dietetic|sugar substitute')
CHIPS = kw(r'chips?\b|pretzel|salty snack|puffs|party mix|snack mix|cracker chips|rice cake')
MIXKW = kw(r'sandwich|\bsub\b|submarine|sumarine|wrap\b|burrito|\btacos?\b|tostada|quesadilla|pizza|lasagna|casserole|curry|stir[- ]?fr|\bsoup\b|chowder|bisque|stew|chili con carne|enchilada|tamale|nachos|pot pie|burger|hot dog|frankfurter sandwich|calzone|egg roll|dumpling|ravioli|spaghetti with|macaroni or noodles with|fried rice|lo mein|chow mein|sushi|gyro|fajita|chimichanga|empanada')
STARCHY = kw(r'\bcorn\b|sweet potato|\byams?\b|plantain|cassava|\bpeas\b|green peas|parsnip|taro|dasheen|butternut|acorn squash|breadfruit|yuca|tannier|fufu')
MIX = {'red_meat': kw(r'\bbeef|steak|hamburger|cheeseburger|burger|meatball|meat loaf|meatloaf|\bpork\b|lamb|veal|goat|chili con carne|\bwith meat\b|\bmeat\b(?!less)|roast beef|brisket|ribs'),
       'processed_meat': kw(r'\bham\b|bacon|sausage|pepperoni|hot dog|frankfurter|bologna|salami|cold cut|luncheon|corned beef|pastrami|chorizo|pizza with meat'),
       'poultry': kw(r'chicken|turkey|duck'), 'fish_seafood': kw(r'fish|tuna|salmon|shrimp|crab|seafood|clam|lobster|oyster|scallop|sardine|cod\b|tilapia'),
       'eggs': kw(r'\begg'), 'dairy': kw(r'chees|quesadilla|lasagna|pizza|parmesan|enchilada|cream of|creamed|milk'),
       'legumes': kw(r'\bbeans?\b(?!.*green)|lentil|chickpea|hummus|refried|dal\b|tofu|\bsoy\b(?! sauce)'),
       'potatoes': kw(r'potato(?!.*sweet)|french fries'),
       'vegetables': kw(r'vegetable|broccoli|spinach|tomato|carrot|pepper(?!oni)|onion|lettuce|cabbage|squash|zucchini|mushroom|eggplant|salad'),
       'nuts_seeds': kw(r'peanut|almond|cashew|walnut|pecan|\bnut'),
       'grain': kw(r'pizza|spaghetti|macaroni|noodle|pasta|rice|taco|burrito|tortilla|quesadilla|sandwich|\bbun\b|roll\b|burger|pie\b|lasagna|submarine|sumarine|sub\b|bread|biscuit|crust|wrap|dumpling|enchilada|tamale|ravioli|stuffing|tostada|nachos|calzone|egg roll|wonton|couscous|bagel|croissant|sushi|lo mein|chow mein|ziti|tortellini|manicotti|pot pie|empanada|gyro|pita|flauta|chimichanga|fajita|crepe|hot pocket|corn dog|frankfurter|hot dog')}
MEATLESS = kw(r'meatless|without meat|vegetarian')

def g29(c, d):
    """Single-label 29-group taxonomy of hscrp_food_groups_90d.csv (rule order of food_group_rules.csv)."""
    p2, p3, p4 = c // 1000000, c // 100000, c // 10000
    if p2 == 95 or p4 in (4143, 4144, 1161, 1162, 1164, 1183, 1182) or kw(r'protein (powder|shake|bar)|meal replacement|nutritional (drink|shake|powder)').search(d): return 'protein supplements'
    if p2 == 93: return 'alcohol'
    if p2 == 94: return 'unmapped'   # plain water
    if p2 == 92:
        sug = (p4 in (9230, 9240, 9241, 9242, 9243, 9251, 9252, 9253, 9254, 9255, 9256, 9258, 9261, 9265, 9290, 9531, 9532)
               or (p4 in (9210, 9212, 9213, 9216) and kw(r'sweetened with sugar|pre-sweetened|presweetened|frappuccino|sweetened').search(d)))
        if sug and not DIET.search(d): return 'sugary drinks'
        if p4 in (9257,): return 'protein supplements'
        return 'coffee, tea & unsweetened drinks'
    if p4 == 1151 and kw(r'hot chocolate|cocoa').search(d): return 'sugary drinks'
    if p2 == 64 or p4 == 1155 or kw(r'\bjuice\b|nectar|smoothie').search(d) and p2 in (61, 62, 63, 64, 67, 11):
        if not kw(r'lemon juice|lime juice|vinegar').search(d): return 'fruit juice'
    if p2 in (27, 28, 58) or p4 in (4230, 4160) or (MIXKW.search(d) and p2 not in (11, 12, 13, 14, 53, 91, 54, 81, 82, 83)): return 'mixed dishes'
    if p2 in (13, 53) or p4 in (1145, 1146, 1154, 1153, 6111 if 'pie filling' in d.lower() else -1):
        return 'sweets & added sugars'
    if p2 == 91:
        if p4 in (9120, 9135, 9151, 9177, 9180) or DIET.search(d): return 'unmapped'
        if p4 == 9136: return 'condiments, sauces & seasonings'
        return 'sweets & added sugars'
    if p3 == 222 or p4 in (2230, 2231, 2232, 2242, 2243, 2250, 2260, 2261, 2262) or p3 == 252: return 'processed meat'
    if p2 == 26: return 'fish & seafood'
    if p2 == 24: return 'poultry'
    if p2 in (20, 21, 22, 23) or p3 == 251: return 'red meat'
    if p2 in (31, 32, 33, 35): return 'eggs'
    if p2 == 12:
        if kw(r'nondairy|non-dairy|whipped topping(?!, dairy)').search(d): return 'cream & butter'
        if p4 == 1235: return 'condiments, sauces & seasonings'
        return 'cream & butter'
    if p2 == 14: return 'cream & butter' if kw(r'cream cheese').search(d) else 'cheese'
    if p2 == 81 and p4 == 8110: return 'cream & butter' if kw(r'^butter').search(d) and not kw(r'margarine').search(d) else 'added fats & oils'
    if p2 == 81 and p4 == 8120: return 'cream & butter' if kw(r'ghee|animal fat|lard|drippings|butter').search(d) else 'added fats & oils'
    if p2 == 41 and (p4 in (4141, 4142, 4148) or (p4 == 4181 and kw(r'tofu|soy|vegetarian|meatless|veggie').search(d))) or p2 == 59:
        return 'condiments, sauces & seasonings' if kw(r'soy sauce').search(d) else 'soy foods'
    if p4 == 1132: return 'soy foods'
    if p4 in (1134, 1135, 1136, 1137): return 'plant milks'
    if p2 == 11: return 'milk & yogurt'
    if p2 == 41: return 'unmapped' if kw(r'bacon bits').search(d) else 'legumes'
    if p2 in (42, 43): return 'unmapped' if p4 == 4240 else 'nuts & seeds'
    if p2 == 82 or (p2 == 83 and kw(r'mayonnaise|aioli').search(d)) or (p2 == 81): return 'added fats & oils'
    if kw(r'avocado|guacamole|\bolives?\b').search(d) and p2 in (61, 62, 63, 75, 72, 74, 78): return 'avocado & olives'
    if p2 == 83 or kw(r'pickle|salsa|ketchup|catsup|mustard|relish|sauerkraut|kimchi|\bsauce\b|gravy').search(d): return 'condiments, sauces & seasonings'
    if (p2 == 54 and (CHIPS.search(d) or kw(r'cracker').search(d))) or (p2 in (71, 72, 73, 74, 75, 76, 77, 78) and CHIPS.search(d)): return 'savory snacks'
    if p2 in (51, 52, 54, 55, 56, 57): return 'whole grains' if WG.search(d) else 'refined grains'
    if p2 == 71 and p4 < 7190: return 'potatoes'
    if p2 in (71, 72, 73, 74, 75, 76, 77, 78): return 'starchy vegetables' if (p4 >= 7190 and p2 == 71) or STARCHY.search(d) else 'vegetables'
    if p2 in (61, 62, 63, 67): return 'fruit'
    return 'unmapped'

def v1(c, d, lab):
    """Multi-label v1-dictionary groups (food_group_dictionary.csv), equal energy split; used by v1 indices and profiles."""
    p2, p4 = c // 1000000, c // 10000
    if lab == 'mixed dishes':
        if kw(r'pizza').search(d):
            g = ['pizza'] + (['processed_meat'] if kw(r'pepperoni|sausage|with meat|ham\b|bacon').search(d) else [])
            return g
        g = [k for k, r in MIX.items() if r.search(d)]
        if MEATLESS.search(d): g = [x for x in g if x not in ('red_meat', 'processed_meat')]
        if 'processed_meat' in g and not kw(r'beef|hamburger|burger|steak|meatball|meat loaf').search(d): g = [x for x in g if x != 'red_meat']
        g = ['whole_grains' if (x == 'grain' and WG.search(d)) else ('refined_grains' if x == 'grain' else x) for x in g]
        return g or ['generic_meal_label']
    if lab == 'cream & butter':
        return ['butter_animal_fat'] if kw(r'butter|ghee|lard|animal fat|drippings|heavy|whipping').search(d) else ['dairy']
    if lab == 'savory snacks':
        return ['potatoes', 'salty_snacks'] if kw(r'potato').search(d) else (['refined_grains'] if kw(r'cracker').search(d) else ['salty_snacks'])
    if lab == 'added fats & oils':
        return ['plant_oils_avocado'] if p2 == 82 else ['condiments_sauces']
    if lab == 'coffee, tea & unsweetened drinks':
        return ['diet_drinks'] if (p4 in (9240, 9241, 9242, 9243) or kw(r'soft drink|cola|diet').search(d)) and not kw(r'coffee|tea\b').search(d) else ['coffee_tea']
    return [{'protein supplements': 'protein_supplements', 'alcohol': 'alcohol', 'sugary drinks': 'sugary_drinks', 'fruit juice': 'fruit_juice',
             'sweets & added sugars': 'sweets_desserts', 'processed meat': 'processed_meat', 'fish & seafood': 'fish_seafood', 'poultry': 'poultry',
             'red meat': 'red_meat', 'eggs': 'eggs', 'cheese': 'dairy', 'milk & yogurt': 'dairy', 'soy foods': 'legumes', 'plant milks': 'plant_milk',
             'legumes': 'legumes', 'nuts & seeds': 'nuts_seeds', 'avocado & olives': 'plant_oils_avocado', 'condiments, sauces & seasonings': 'condiments_sauces',
             'potatoes': 'potatoes', 'whole grains': 'whole_grains', 'refined grains': 'refined_grains', 'starchy vegetables': 'vegetables',
             'fruit': 'fruit', 'vegetables': 'vegetables', 'unmapped': 'unmapped'}[lab]]

U = I[['code', 'desc']].drop_duplicates('code').copy()
U['g29'] = [g29(c, d) for c, d in zip(U.code, U.desc)]
U['v1'] = ['|'.join(v1(c, d, l)) for c, d, l in zip(U.code, U.desc, U.g29)]
I = I.merge(U[['code', 'g29', 'v1']], on='code', how='left')
# animal / plant protein and fat per item
p2 = I.code // 1000000; p4 = I.code // 10000
ANIMAL = p2.isin([11, 12, 14, 20, 21, 22, 23, 24, 25, 26, 31, 32, 33, 35]) & ~p4.isin([1132, 1134, 1135, 1136, 1137]) | I.g29.eq('cream & butter')
MIXED = p2.isin([13, 27, 28, 58]) | I.g29.isin(['mixed dishes', 'protein supplements'])
fped_anim_prot = 7.0 * (I.PF_MPS_TOTAL + I.PF_EGGS) + 8.0 * I.D_TOTAL          # ~7 g protein per oz-eq, ~8 g per dairy cup-eq
ash = np.where(ANIMAL, 1.0, np.where(MIXED, np.clip(fped_anim_prot / I.prot.where(I.prot > 0), 0, 1), 0.0))
ash = np.nan_to_num(ash, nan=0.0)
I['prot_anim'] = I.prot * ash; I['prot_plant'] = I.prot - I.prot_anim
I['fat_anim'] = I.fat * ash; I['fat_plant'] = I.fat - I.fat_anim
log('animal share of protein (pooled items)', round(I.prot_anim.sum() / I.prot.sum(), 3))

# ---------------- D. person-level intakes ----------------
d_ = I.desc.str.lower()
I['ssb_g'] = I.grams * I.g29.eq('sugary drinks')
I['juice_g'] = I.F_JUICE * 248
I['lowen_g'] = I.grams * I.v1.eq('diet_drinks')
I['coffee_g'] = I.grams * (I.g29.eq('coffee, tea & unsweetened drinks') & d_.str.contains('coffee|espresso|cappuccino|latte'))
I['tea_g'] = I.grams * (I.g29.eq('coffee, tea & unsweetened drinks') & d_.str.contains(r'\btea\b'))
I['beer_g'] = I.grams * (I.g29.eq('alcohol') & d_.str.contains('beer|ale\\b|lager|malt'))
I['wine_g'] = I.grams * (I.g29.eq('alcohol') & d_.str.contains('wine|sangria|champagne'))
I['snack_g'] = I.grams * I.g29.eq('savory snacks')
I['pizza_g'] = I.grams * d_.str.contains('pizza')
I['creamsoup_g'] = I.grams * d_.str.contains('cream of|chowder|bisque')
I['margarine_g'] = I.grams * d_.str.contains('margarine|spread, ')
I['butter_g'] = I.grams * ((I.code // 10000 == 8110) & d_.str.startswith('butter'))
I['fries_g'] = I.grams * ((I.code // 1000000 == 71) & d_.str.contains('french fr|home fries|hash brown|fried'))
dairy_code = I.code // 1000000 == 11
LOWF = d_.str.contains('fat free|skim|low fat|lowfat|1%|2%|reduced fat|nonfat|light|yogurt|kefir|buttermilk')
I['lowfat_dairy_g'] = I.grams * ((dairy_code & LOWF & ~I.g29.isin(['plant milks', 'soy foods', 'protein supplements', 'sugary drinks'])) | d_.str.contains('cottage cheese'))
I['cheese_oz'] = I.D_CHEESE * 1.5 * (~d_.str.contains('cottage'))
I['cream_tbsp'] = I.grams * (I.code // 1000000 == 12) / 15
I['wholemilk_g'] = I.grams * (dairy_code & d_.str.contains('whole') & ~LOWF)
I['sweet_ssb_sugar'] = I.sugar * I.g29.isin(['sugary drinks', 'sweets & added sugars'])
I['is_ff'] = I.source == 3
I['n_items'] = 1.0; I['n_coffee_tea'] = I.v1.str.contains('coffee_tea').astype(float)
# v1 multi-label energy, g29 energy
EX = I[['SEQN', 'kcal', 'v1']].assign(v=I.v1.str.split('|')).explode('v'); EX['k'] = EX.kcal / EX.groupby(level=0).v.transform('size')
V1G = EX.pivot_table(index='SEQN', columns='v', values='k', aggfunc='sum', fill_value=0)
G29 = I.pivot_table(index='SEQN', columns='g29', values='kcal', aggfunc='sum', fill_value=0)
UPFS = {'pizza', 'sweets_desserts', 'sugary_drinks', 'processed_meat', 'salty_snacks'}
EX['upf'] = EX.v.isin(UPFS); upf_item = EX.groupby(level=0).apply(lambda g: (g.k * g.upf).sum())
I['upf_k'] = np.maximum(upf_item.reindex(I.index).fillna(0).values, I.kcal * I.is_ff)
SUMC = ['kcal', 'prot', 'carb', 'fat', 'fiber', 'alco', 'prot_anim', 'prot_plant', 'fat_anim', 'fat_plant', 'upf_k', 'n_items', 'n_coffee_tea'] + FPC + \
       [c for c in I.columns if c.endswith('_g') or c.endswith('_oz') or c.endswith('_tbsp') or c == 'sweet_ssb_sugar']
PS = I.groupby('SEQN')[SUMC].sum(); PS['ndays'] = I.groupby('SEQN').day.nunique()
X = PS.div(PS.ndays, axis=0); X['ndays'] = PS.ndays          # per-day means
X['kcal_mean'] = X.kcal
sh = lambda G, cols: 100 * G.reindex(X.index).fillna(0)[[c for c in cols if c in G]].sum(1) / PS.kcal
fg = lambda g: sh(V1G, [g])
mac = 4 * X.carb + 4 * X.prot + 9 * X.fat
X['carb_pct'] = 100 * 4 * X.carb / mac; X['protein_pct'] = 100 * 4 * X.prot / mac; X['fat_pct'] = 100 * 9 * X.fat / mac
X['animal_protein_pct'] = 100 * 4 * X.prot_anim / mac; X['plant_protein_pct'] = 100 * 4 * X.prot_plant / mac
X['animal_fat_pct'] = 100 * 9 * X.fat_anim / mac; X['plant_fat_pct'] = 100 * 9 * X.fat_plant / mac
X['fiber_g_per_1000kcal'] = 1000 * PS.fiber / PS.kcal
for g in ['whole_grains', 'fruit', 'vegetables', 'nuts_seeds', 'legumes', 'plant_oils_avocado', 'fruit_juice', 'sugary_drinks', 'refined_grains',
          'potatoes', 'sweets_desserts', 'butter_animal_fat', 'dairy', 'eggs', 'fish_seafood', 'red_meat', 'processed_meat', 'poultry', 'pizza',
          'salty_snacks', 'protein_supplements', 'alcohol']:
    X['fg_' + g] = fg(g)
X['coffee_tea_logshare'] = PS.n_coffee_tea / PS.n_items
for g in G29.columns: X['g29_' + g] = sh(G29, [g])

# ---------------- E. scores ----------------
def q5(x):                                   # v1 rule: ties at lowest rank; q = floor((rank-1)/n*5)+1
    r = x.rank(method='min'); return np.floor((r - 1) / len(x) * 5) + 1
def q11(x, rev=False):
    s = pd.qcut(x.rank(method='first'), 11, labels=False).astype(float); return 10 - s if rev else s
S = pd.DataFrame(index=X.index)
HP = ['fg_whole_grains', 'fg_fruit', 'fg_vegetables', 'fg_nuts_seeds', 'fg_legumes', 'fg_plant_oils_avocado', 'coffee_tea_logshare']
LP = ['fg_fruit_juice', 'fg_sugary_drinks', 'fg_refined_grains', 'fg_potatoes', 'fg_sweets_desserts']
X['fg_meat'] = X.fg_red_meat + X.fg_processed_meat + X.fg_poultry
AN = ['fg_butter_animal_fat', 'fg_dairy', 'fg_eggs', 'fg_fish_seafood', 'fg_meat', 'fg_pizza']
Q = {c: q5(X[c]) for c in HP + LP + AN}
S['pdi'] = sum(Q[c] for c in HP + LP) + sum(6 - Q[c] for c in AN)
S['hpdi'] = sum(Q[c] for c in HP) + sum(6 - Q[c] for c in LP + AN)
S['updi'] = sum(Q[c] for c in LP) + sum(6 - Q[c] for c in HP + AN)
female = A.set_index('SEQN').RIAGENDR.reindex(X.index).eq(2)
def ge_med(x):
    md = x.median(); return (x > 0).astype(float) if md == 0 else (x >= md).astype(float)
alc = X.alco
S['med_score'] = (sum(ge_med(X[c]) for c in ['fg_vegetables', 'fg_legumes', 'fg_fruit', 'fg_nuts_seeds', 'fg_whole_grains', 'fg_fish_seafood', 'fg_plant_oils_avocado'])
                  + ((X.fg_red_meat + X.fg_processed_meat) <= (X.fg_red_meat + X.fg_processed_meat).median()).astype(float)
                  + np.where(female, alc.between(5, 15), alc.between(10, 25)).astype(float))
S['lcd_overall'] = q11(X.carb_pct, True) + q11(X.protein_pct) + q11(X.fat_pct)
S['lcd_animal'] = q11(X.carb_pct, True) + q11(X.animal_protein_pct) + q11(X.animal_fat_pct)
S['lcd_plant'] = q11(X.carb_pct, True) + q11(X.plant_protein_pct) + q11(X.plant_fat_pct)
S['lcd_healthy'] = q11(X[LP].sum(1), True) + q11(X.plant_protein_pct) + q11(X.plant_fat_pct)
S['lcd_unhealthy'] = q11(X[['fg_whole_grains', 'fg_fruit', 'fg_vegetables', 'fg_legumes']].sum(1), True) + q11(X.animal_protein_pct) + q11(X.animal_fat_pct)
S['upf_energy_share'] = PS.upf_k / PS.kcal
S['fiber_g_per_1000kcal'] = X.fiber_g_per_1000kcal
S['protein_supplement_share'] = X['g29_protein supplements'] / 100 if 'g29_protein supplements' in X else 0.0
# PHDI (energy shares, %)
adq = lambda x, c: 10 * np.clip(x / c, 0, 1)
def opt(x, mid, up): return np.where(x <= mid, 10 * x / mid, np.clip(10 * (up - x) / (up - mid), 0, 10))
mod = lambda x, t: 10 * (1 - np.clip(x / t, 0, 1))
def ratio(x, c): return np.where(x <= c, 5 * x / c, 5 * (100 - x) / (100 - c))
vt = X.V_TOTAL.where(X.V_TOTAL > 0)
dgv = (100 * X.V_DRKGR / vt).fillna(-1); rov = (100 * X.V_REDOR_TOTAL / vt).fillna(-1)
dairy_nofat = X['g29_cheese'] + X['g29_milk & yogurt']
animal_fats = X['g29_cream & butter']
chick = X.fg_poultry + np.clip(X.fg_eggs - 1.5, 0, None) + np.clip(X.fg_fish_seafood - 5.7, 0, None)
addsug = 100 * 4 * X.sweet_ssb_sugar / X.kcal
S['phdi_es'] = (adq(X.fg_nuts_seeds, 11.6) + adq(X.fg_legumes, 11.4) + adq(X.fg_fruit + X.fg_fruit_juice, 5.0) + adq(X.fg_vegetables, 3.1) + adq(X.fg_whole_grains, 32.4)
                + opt(X.fg_eggs, 0.8, 1.5) + opt(X.fg_fish_seafood, 1.6, 5.7) + opt(X.fg_potatoes, 1.6, 3.1) + opt(dairy_nofat, 6.1, 12.2) + opt(X.fg_plant_oils_avocado, 16.5, 30.7)
                + np.where(dgv < 0, 0, ratio(dgv.clip(0, 100), 29.5)) + np.where(rov < 0, 0, ratio(rov.clip(0, 100), 38.5))
                + mod(X.fg_red_meat + X.fg_processed_meat, 2.4) + mod(chick, 5.0) + mod(animal_fats, 1.4) + mod(addsug, 4.8))
# servings/day (FPED-based; Levels serving sizes)
sv = pd.DataFrame(index=X.index)
sv['fruit_tot'] = X.F_TOTAL; sv['veg_nopot'] = X.V_TOTAL - X.V_STARCHY_POTATO
sv['nut_leg'] = X.PF_NUTSDS / 2 + X.PF_LEGUMES / 2; sv['wg'] = X.G_WHOLE
sv['lowfat_dairy'] = X.lowfat_dairy_g / 240; sv['redproc'] = (X.PF_MEAT + X.PF_ORGAN) / 4 + X.PF_CUREDMEAT / 1.5
sv['ssb_can'] = X.ssb_g / 355
S['dash7_partial_srv'] = q5(sv.fruit_tot) + q5(sv.veg_nopot) + q5(sv.nut_leg) + q5(sv.wg) + q5(sv.lowfat_dairy) + (6 - q5(sv.redproc)) + (6 - q5(sv.ssb_can))
E = dict(proc_meat_serv=X.PF_CUREDMEAT / 1.5, red_meat_serv=X.PF_MEAT / 4, organ_meat_serv=X.PF_ORGAN / 4, fish_other_serv=X.PF_SEAFD_LOW / 4,
         veg_other_serv=2 * X.V_OTHER, rg_ozeq=X.G_REFINED, ssb_can=X.ssb_g / 355, lowen_bev_serv=X.lowen_g / 355, tomato_serv=2 * X.V_REDOR_TOMATO,
         beer_serv=X.beer_g / 355, wine_serv=X.wine_g / 118, tea_cups=X.tea_g / 240, coffee_cups=X.coffee_g / 240, veg_dyellow_serv=2 * X.V_REDOR_OTHER,
         veg_leafy_serv=2 * X.V_DRKGR, snacks_serv=X.snack_g / 28.35, fruit_juice_6oz=X.F_JUICE * 8 / 6, pizza_serv=X.pizza_g / 214,
         cream_soup_serv=X.creamsoup_g / 245, margarine_serv=X.margarine_g / 5, poultry_serv=X.PF_POULT / 4, butter_serv=X.butter_g / 5,
         fries_serv=X.fries_g / 113, lowfat_dairy_serv=X.lowfat_dairy_g / 240, eggs_serv=X.PF_EGGS, fruit_whole_serv=1.5 * (X.F_TOTAL - X.F_JUICE),
         highfat_dairy_serv=X.cheese_oz + X.cream_tbsp + X.wholemilk_g / 240)
PARAM = pd.read_csv(PARAM_PATH)
for sc, col in [('EDIP', 'edip_srv'), ('EDIH', 'edih_srv')]:
    w = pd.to_numeric(PARAM[PARAM.score == sc].set_index('parameter').value)
    S[col] = sum(w[k] * E[k] for k in w.index) / (1000 if sc == 'EDIP' else 1)
lin = lambda x, lo, hi: 10 * np.clip((x - lo) / (hi - lo), 0, 1)
wg_g = X.fg_whole_grains / 100 * X.kcal / 3.6
dr = X.alco / 14
alc_sc = np.where(dr <= 0.125, 2.5, np.where(dr < 0.5, 2.5 + 7.5 * (dr - 0.125) / 0.375,
          np.where(dr <= np.where(female, 1.5, 2.0), 10, np.clip(10 * (np.where(female, 2.5, 3.5) - dr) / (np.where(female, 2.5, 3.5) - np.where(female, 1.5, 2.0)), 0, 10))))
S['ahei2010_partial_srv'] = (lin(2 * sv.veg_nopot, 0, 5) + lin(1.5 * (X.F_TOTAL - X.F_JUICE), 0, 4) + lin(wg_g, 0, np.where(female, 75, 90))
                             + 10 - lin((X.ssb_g + X.juice_g) / 240, 0, 1) + lin(sv.nut_leg, 0, 1) + 10 - lin(sv.redproc, 0, 1.5)
                             + lin((X.PF_SEAFD_HI + X.PF_SEAFD_LOW) * 28.35, 0, 32.4) + alc_sc)
den = lambda v: 1000 * v / X.kcal
h = lambda v, mx, pts: pts * np.clip(den(v) / mx, 0, 1)
S['hei2020_partial_srv'] = (h(X.F_TOTAL, 0.8, 5) + h(X.F_TOTAL - X.F_JUICE, 0.4, 5) + h(X.V_TOTAL + X.V_LEGUMES, 1.1, 5) + h(X.V_DRKGR + X.V_LEGUMES, 0.2, 5)
                            + h(X.G_WHOLE, 1.5, 10) + h(X.D_TOTAL, 1.3, 10) + h(X.PF_MPS_TOTAL + X.PF_EGGS + X.PF_NUTSDS + X.PF_SOY + X.PF_LEGUMES, 2.5, 5)
                            + h(X.PF_SEAFD_HI + X.PF_SEAFD_LOW + X.PF_NUTSDS + X.PF_SOY + X.PF_LEGUMES, 0.8, 5)
                            + 10 * np.clip((4.3 - den(X.G_REFINED)) / (4.3 - 1.8), 0, 1))
# profiles: nearest Levels k-means centroid in cohort z-space
ref = X[['fg_refined_grains', 'fg_sugary_drinks', 'fg_fruit_juice', 'fg_potatoes', 'fg_sweets_desserts']].sum(1)
good = X[['fg_whole_grains', 'fg_fruit', 'fg_vegetables', 'fg_legumes']].sum(1)
X['animal_share'] = 100 * X.animal_protein_pct / (X.animal_protein_pct + X.plant_protein_pct)
X['refined_share'] = 100 * ref / (ref + good)
CC = pd.read_csv(CENT_PATH); FEATS = ['carb_pct', 'animal_share', 'refined_share', 'fiber_g_per_1000kcal']
MUSD = {f: np.polyfit(CC[f + '_z'], CC[f + '_mean'], 1) for f in FEATS}        # mean_k = mu + sd * z_k
Zx = np.column_stack([(X[f] - MUSD[f][1]) / MUSD[f][0] for f in FEATS])
Cz = CC[[f + '_z' for f in FEATS]].values
dist = ((Zx[:, None, :] - Cz[None, :, :]) ** 2).sum(2)
X['profile'] = np.where(np.isnan(Zx).any(1), None, CC.cluster_name.values[np.nan_to_num(dist, nan=1e9).argmin(1)])
log('cohort standardization (mu, sd):', {f: (round(MUSD[f][1], 2), round(MUSD[f][0], 2)) for f in FEATS})

# ---------------- F. survey models ----------------
D0 = A.merge(X.reset_index(), on='SEQN', how='left').merge(S.add_prefix('sc_').reset_index(), on='SEQN', how='left')
D0['female'] = (D0.RIAGENDR == 2).astype(float)
D0['in_e'] = D0.elig & D0.kcal_mean.notna() & np.where(D0.female == 1, D0.kcal_mean.between(500, 5000), D0.kcal_mean.between(800, 8000))
D0['w'] = D0.WTDRD1 / len(CYC)
D0['lncrp'] = np.log(D0.crp_mgL.where(D0.crp_mgL > 0)); D0['lnkcal'] = np.log(D0.kcal_mean)
D0['age_c'] = (D0.RIDAGEYR - 50) / 10; D0['age2'] = D0.age_c ** 2; D0['bmi'] = D0.BMXBMI
D0['psu'] = D0.SDMVSTRA.astype(int).astype(str) + '_' + D0.SDMVPSU.astype(int).astype(str)
DOM = D0.in_e & D0.lncrp.notna() & D0.bmi.notna()
flow.append(('Plausible mean energy (W 500-5000, M 800-8000 kcal/d)', int((D0.in_e).sum())))
flow.append(('CRP >0 and BMI available (model n; same n for base and +BMI)', int(DOM.sum())))
NSTR = D0.SDMVSTRA.nunique(); NPSU = D0.psu.nunique(); DF = NPSU - NSTR
ALLP = D0[['psu', 'SDMVSTRA']].drop_duplicates()
def design(df, extra):
    cols = [pd.Series(1.0, index=df.index, name='const'), df.age_c, df.age2, df.female, df.lnkcal, (df.ndays == 2).astype(float).rename('two_days'),
            pd.get_dummies(df.RIDRETH1.astype(int), prefix='race', drop_first=True, dtype=float),
            pd.get_dummies(df.cycle, prefix='cyc', drop_first=True, dtype=float)]
    return pd.concat(cols + [df[e] for e in extra], axis=1)
def svyfit(df, terms, adj=()):
    Xm = design(df, list(adj) + list(terms)); names = list(Xm.columns); Xm = Xm.values; y = df.lncrp.values; w = df.w.values
    XtW = Xm.T * w; Ainv = np.linalg.inv(XtW @ Xm); b = Ainv @ (XtW @ y); e = y - Xm @ b
    U = pd.DataFrame(Xm * (w * e)[:, None]); U['psu'] = df.psu.values; U['SDMVSTRA'] = df.SDMVSTRA.values
    Up = ALLP.merge(U.groupby(['SDMVSTRA', 'psu']).sum().reset_index(), on=['psu', 'SDMVSTRA'], how='left').fillna(0)
    k = Xm.shape[1]; V = np.zeros((k, k))
    for _, g in Up.groupby('SDMVSTRA'):
        nh = len(g); Z = g[list(range(k))].values; Z = Z - Z.mean(0); V += nh / (nh - 1) * Z.T @ Z
    Vb = Ainv @ V @ Ainv; se = np.sqrt(np.diag(Vb)); t = stats.t.ppf(.975, DF)
    return {nm: dict(b=b[i], se=se[i], p=2 * stats.t.sf(abs(b[i] / se[i]), DF), lo=b[i] - t * se[i], hi=b[i] + t * se[i]) for i, nm in enumerate(names) if nm in terms}
def wz(x, w):
    mu = np.average(x, weights=w); return (x - mu) / np.sqrt(np.average((x - mu) ** 2, weights=w))
def wresid(x, df):
    Xc = np.column_stack([np.ones(len(df)), df.lnkcal]); W = df.w.values
    bb = np.linalg.solve((Xc.T * W) @ Xc, (Xc.T * W) @ x); return x - Xc @ bb
dd = D0[DOM].copy()
SCORES = ['hpdi', 'updi', 'pdi', 'med_score', 'lcd_overall', 'lcd_animal', 'lcd_plant', 'upf_energy_share', 'upf_proxy', 'fiber_g_per_1000kcal',
          'protein_supplement_share', 'phdi_es', 'dash7_partial_srv', 'edip_srv', 'edih_srv', 'ahei2010_partial_srv', 'hei2020_partial_srv', 'lcd_healthy', 'lcd_unhealthy']
out = []
for s_ in SCORES:
    if 'sc_' + s_ not in dd:
        out.append(dict(score=s_, model='not computed', n=0)); continue
    dd['z'] = wz(wresid(dd['sc_' + s_].values, dd), dd.w.values)
    for mdl, adj in [('base', ()), ('+BMI', ('bmi',))]:
        r = svyfit(dd, ['z'], adj)['z']
        out.append(dict(score=s_, model=mdl, n=len(dd), pct_perSD=100 * (np.exp(r['b']) - 1), lo=100 * (np.exp(r['lo']) - 1), hi=100 * (np.exp(r['hi']) - 1), p=r['p'],
                        raw_sd=np.sqrt(np.cov(dd['sc_' + s_], aweights=dd.w)), raw_mean=np.average(dd['sc_' + s_], weights=dd.w)))
SC = pd.DataFrame(out)
G29N = sorted([c[4:] for c in dd.columns if c.startswith('g29_') and c != 'g29_unmapped'])
fo = []
for g in G29N:
    for mdl, adj in [('base', ()), ('+BMI', ('bmi',))]:
        r = svyfit(dd, ['g29_' + g], adj)['g29_' + g]
        fo.append(dict(group=g, model=mdl, n=len(dd), n_eaters=int((dd['g29_' + g] > 0).sum()), mean_pctE=np.average(dd['g29_' + g], weights=dd.w),
                       pct_per5E=100 * (np.exp(5 * r['b']) - 1), lo=100 * (np.exp(5 * r['lo']) - 1), hi=100 * (np.exp(5 * r['hi']) - 1), p=r['p']))
FGR = pd.DataFrame(fo)
from statsmodels.stats.multitest import multipletests
for T, key in [(SC, 'model'), (FGR, 'model')]:
    for _, ix in T[T.p.notna()].groupby(key).groups.items(): T.loc[ix, 'q'] = multipletests(T.loc[ix, 'p'], method='fdr_bh')[1]
# profiles
REFP = 'High-fiber, plant-protein'
terms = ['pr_' + p for p in CC.cluster_name if p != REFP]
dd['profile'] = dd.profile.astype(str)
# relative-position sensitivity: standardize features within NHANES (weighted), then nearest Levels centroid
okf = dd[FEATS].notna().all(1)
Zr = np.full((len(dd), 4), np.nan)
for j, f in enumerate(FEATS):
    x = dd.loc[okf, f].values; ww = dd.loc[okf, 'w'].values; mu = np.average(x, weights=ww); sdv = np.sqrt(np.average((x - mu) ** 2, weights=ww))
    Zr[okf.values, j] = (x - mu) / sdv
dd['profile_rel'] = np.where(okf, CC.cluster_name.values[np.nan_to_num(((Zr[:, None, :] - Cz[None]) ** 2).sum(2), nan=1e9).argmin(1)], 'None')
po = []; prof_n = []
for scheme, col in [('absolute (Levels cohort z-space)', 'profile'), ('relative (NHANES-standardized features)', 'profile_rel')]:
    d2 = dd[dd[col].isin(CC.cluster_name)].copy()
    for pn in [p for p in CC.cluster_name if p != REFP]: d2['pr_' + pn] = (d2[col] == pn).astype(float)
    for mdl, adj in [('base', ()), ('+BMI', ('bmi',))]:
        rr = svyfit(d2, terms, adj)
        for t_ in terms:
            r = rr[t_]; po.append(dict(scheme=scheme, model=mdl, term='vs plant: ' + t_[3:], n=len(d2), n_in_profile=int(d2[t_].sum()), pct=100 * (np.exp(r['b']) - 1),
                                       lo=100 * (np.exp(r['lo']) - 1), hi=100 * (np.exp(r['hi']) - 1), p=r['p']))
    g_ = dd.groupby(col).agg(n=('SEQN', 'size'), w=('w', 'sum')); g_['weighted_share'] = g_.w / g_.w.sum(); g_['scheme'] = scheme
    g_ = g_.join(dd.groupby(col)[FEATS].median().add_suffix('_median')); prof_n.append(g_.reset_index().rename(columns={col: 'profile'}))
PR = pd.DataFrame(po); prof_n = pd.concat(prof_n)

# ---------------- G. concordance with Levels hsCRP estimates, outputs ----------------
LS = pd.read_csv(LEV_SCORES); LS = LS[LS.model == 'base'][['score', 'n', 'pct_perSD', 'lo', 'hi', 'q']].add_prefix('levels_').rename(columns={'levels_score': 'score'})
LF = pd.read_csv(LEV_FG)[['group', 'mean_pctE', 'pct_per5E', 'lo', 'hi', 'q']].add_prefix('levels_').rename(columns={'levels_group': 'group'})
SCo = SC.merge(LS, on='score', how='left'); FGo = FGR.merge(LF, on='group', how='left')
conc = []
for lvl, T, est, lest in [('diet scores', SCo, 'pct_perSD', 'levels_pct_perSD'), ('food groups (per 5% energy)', FGo, 'pct_per5E', 'levels_pct_per5E')]:
    for mdl in ['base', '+BMI']:
        s = T[(T.model == mdl) & T[est].notna() & T[lest].notna()]
        rho = stats.spearmanr(s[est], s[lest]); agree = np.sign(s[est]) == np.sign(s[lest])
        sigL = s[s.levels_q < 0.05]
        conc.append(dict(level=lvl, nhanes_model=mdl, levels_model='base', n_items=len(s), spearman_rho=rho.statistic, spearman_p=rho.pvalue,
                         sign_agree=int(agree.sum()), sign_agree_share=agree.mean(),
                         levels_q05_n=len(sigL), levels_q05_sign_agree=int((np.sign(sigL[est]) == np.sign(sigL[lest])).sum()),
                         levels_q05_nhanes_q05_same_sign=int(((sigL.q < 0.05) & (np.sign(sigL[est]) == np.sign(sigL[lest]))).sum()),
                         median_abs_ratio_nhanes_to_levels=float(np.nanmedian(np.abs(s[est]) / np.abs(s[lest]).where(np.abs(s[lest]) > 1)))))
CONC = pd.DataFrame(conc)
cyc_n = dd.groupby('cycle_year').agg(n=('SEQN', 'size'), two_recall_days=('ndays', lambda x: int((x == 2).sum())), crp_median=('crp_mgL', 'median'))
SCo.to_csv('nhanes_crp_scores.csv', index=False); FGo.to_csv('nhanes_crp_foodgroups.csv', index=False)
CONC.to_csv('nhanes_crp_concordance.csv', index=False); PR.to_csv('nhanes_crp_profiles.csv', index=False)
prof_n.to_csv('nhanes_crp_profile_composition.csv', index=False)
U[['code', 'desc', 'g29', 'v1']].rename(columns={'code': 'fndds_food_code', 'desc': 'fndds_description', 'g29': 'hscrp_29group', 'v1': 'v1_groups_equal_kcal_split'}).to_csv('nhanes_crp_fndds_mapping.csv', index=False)
