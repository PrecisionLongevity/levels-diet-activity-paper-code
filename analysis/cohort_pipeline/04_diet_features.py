"""Build diet_features.parquet (person-level diet exposures, indices and profiles) and food_group_dictionary.csv.

diet_features: one row per diet_ok participant, from in-window meal events and their member food logs.
  Window: local calendar day (MEAL_TS + tz_offset h) within anchor_date -90 .. +90; events with 0 < CALORIES <= 3000.
  carb/protein/fat %E, fibre density, logging counts, meal timing, FOOD_CATEGORY energy shares (cat_*),
  keyword food-group energy shares (fg_*, multi-label, kcal split equally across matched groups), log shares,
  alcohol frequency, packaged/scanned energy share, animal/plant protein and fat %E, PDI/hPDI/uPDI, aMED-style score,
  Halton low-carb scores, UPF proxy, protein-supplement share, PCA scores (PC1-PC10) and k-means profiles
  (k = 3, 4, 5; k = 4 also refit-free on odd/even and first/second-half logged days).
food_group_dictionary: one row per keyword group (29): regexes, PDI class, protein/fat weights, coverage.

Inputs
  DuckDB (P.connect()): food_logs (ID, USER_ID, TIMESTAMP, TITLE, FOOD_CATEGORY);
    macro_nutrients (LOG_ID, CALORIES, PROTEIN, FAT, BARCODE, SOURCE_TYPE).
  Paper 1 outputs (P.paper1_output()):
    postprandial_response/meal_events_all_food.parquet
      (USER_ID, MEAL_TS, LAST_TS, N_LOGS_IN_CLUSTER, CARBS_G, PROTEIN_G, FAT_G, FIBER_G, CALORIES, tz_offset,
       FOOD_CATEGORY, MEAL_HOUR, MEAL_EVENT_ID)
      <- scripts/postprandial_response/build_publication_meals.py
  Upstream Paper 2 tables (P.inp):
    paper2_cohort.parquet (USER_ID, anchor_date, diet_ok, sex)       <- analysis/build/02_paper2_cohort.py
    paper2_logging_quality.parquet (logged_days, complete_days, kcal_complete_median; consistency check only)
                                                                     <- analysis/build/03_paper2_logging_quality.py

Outputs (P.out)
  diet_features.parquet       3,973 rows x 133 columns (USER_ID + 132 features)
  food_group_dictionary.csv   29 rows x 10 columns
  Runtime ~2.5 min (laptop); applying 29 regex groups to ~459k distinct titles is most of it.


"""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths as P  # noqa: E402

# The session ran pandas 2.3.3, where strings are object dtype and .str.contains/.str.replace use Python `re`.
# pandas 3 Arrow strings route most regexes to RE2: its \b is ASCII-only (accented titles such as 'cafe'/'rose'
# with accents stop matching) and the "(?!)" in generic_meal_label raises ArrowInvalid. Keep the session's semantics.
pd.set_option('future.infer_string', False)
warnings.filterwarnings('ignore', message='This pattern is interpreted as a regular expression')
warnings.filterwarnings('ignore', category=pd.errors.PerformanceWarning)

t0 = time.time()
ME = P.paper1_output() / 'postprandial_response' / 'meal_events_all_food.parquet'
coh = pd.read_parquet(P.inp('paper2_cohort.parquet'))
lq = pd.read_parquet(P.inp('paper2_logging_quality.parquet'))
con = P.connect()

# ---------------------------------------------------------------- cell 8: in-window meal events
dc = coh[coh.diet_ok][['USER_ID', 'anchor_date']].copy()
me = pd.read_parquet(ME, columns=['USER_ID', 'MEAL_TS', 'LAST_TS', 'N_LOGS_IN_CLUSTER', 'CARBS_G', 'PROTEIN_G', 'FAT_G',
                                  'FIBER_G', 'CALORIES', 'tz_offset', 'FOOD_CATEGORY', 'MEAL_HOUR', 'MEAL_EVENT_ID'])
me = me.merge(dc, on='USER_ID', how='inner')
me['local_ts'] = me.MEAL_TS + pd.to_timedelta(me.tz_offset, unit='h')
me['day'] = me.local_ts.dt.normalize()
me['rel'] = (me.day - me.anchor_date).dt.days
w = me[me.rel.between(-90, 90)].copy()
del me
w['ok'] = (w.CALORIES > 0) & (w.CALORIES <= 3000)
e = w[w.ok]
# session check: per-day totals reproduce paper2_logging_quality / cohort food_days800 exactly
dk = e.groupby(['USER_ID', 'day']).CALORIES.sum().reset_index()
pu = dk.groupby('USER_ID').agg(logged_days=('day', 'size'), complete_days=('CALORIES', lambda x: (x >= 800).sum()),
                               kcal_med=('CALORIES', lambda x: x[x >= 800].median()))
cmp = pu.join(lq.set_index('USER_ID')[['logged_days', 'complete_days', 'kcal_complete_median']], rsuffix='_lq').join(
    coh.set_index('USER_ID')[['food_days800']])
assert (cmp.complete_days == cmp.food_days800).all() and (cmp.logged_days == cmp.logged_days_lq).all()
assert np.allclose(cmp.kcal_med, cmp.kcal_complete_median, equal_nan=True)
print('window events', len(w), 'ok events', int(w.ok.sum()), 'users', w.USER_ID.nunique(), f'{time.time()-t0:.0f}s')

# ---------------------------------------------------------------- cells 9-10: member food logs of each event
con.register('dcu', dc)
fl = con.sql("""select f.ID, f.USER_ID, f.TIMESTAMP, f.TYPE, f.TITLE, f.FOOD_CATEGORY from food_logs f join dcu d using(USER_ID)
 where f.TIMESTAMP between d.anchor_date - interval 92 day and d.anchor_date + interval 92 day""").df()
ev = w[['USER_ID', 'MEAL_EVENT_ID', 'MEAL_TS', 'LAST_TS']].sort_values('MEAL_TS')
fls = fl.sort_values('TIMESTAMP')
del fl
a = pd.merge_asof(fls, ev, left_on='TIMESTAMP', right_on='MEAL_TS', by='USER_ID', direction='backward')
del fls, ev
a = a[a.MEAL_EVENT_ID.notna() & (a.TIMESTAMP <= a.LAST_TS)]
# session check: every window event recovers exactly N_LOGS_IN_CLUSTER logs
nl = a.groupby('MEAL_EVENT_ID').size()
assert len(nl) == len(w) and (nl == w.set_index('MEAL_EVENT_ID').N_LOGS_IN_CLUSTER.reindex(nl.index)).all()

# ---------------------------------------------------------------- cells 11, 13, 15: per-log energy and macros
con.register('lids', pd.DataFrame({'LOG_ID': a.ID.values}))
mn = con.sql("""select m.LOG_ID, sum(CALORIES) kcal, sum(FAT) fat, sum(PROTEIN) protein,
 sum(case when BARCODE is not null then CALORIES else 0 end) kcal_pkg,
 sum(case when SOURCE_TYPE='barcode' then CALORIES else 0 end) kcal_scan
 from macro_nutrients m join lids using(LOG_ID) group by 1""").df()
con.close()
a = a.merge(mn, left_on='ID', right_on='LOG_ID', how='left')
a = a.merge(w[['MEAL_EVENT_ID', 'ok']], on='MEAL_EVENT_ID')

# ---------------------------------------------------------------- cell 12: retained logs and distinct titles
L = a[a.ok].copy()
del a
L['title'] = L.TITLE.fillna('').str.strip().str.lower()
L.loc[L.title.isin(['\\n', '']), 'title'] = ''
L = L.merge(w[['MEAL_EVENT_ID', 'day']], on='MEAL_EVENT_ID')
tf = L.groupby('title').agg(n=('ID', 'size'), kcal=('kcal', 'sum')).sort_values('n', ascending=False)
print('retained logs', len(L), 'distinct titles', len(tf), f'{time.time()-t0:.0f}s')

# ---------------------------------------------------------------- cell 16: keyword food-group dictionary (first pass)
# group, include regex, exclude-mask regex (phrases removed before include test), pdi_class, notes
D = [
('protein_supplements', r"protein (shake|bar|powder|drink|smoothie|coffee|cookie|chips|puffs|pudding|ice cream|water|oats|pancake|waffle|bites?|balls?|latte|yogurt|cereal)|\bwhey\b|\bcasein\b|collagen|premier protein|core power|fairlife.*(shake|protein|nutrition plan)|quest (bar|chips|cookie|protein)|\bquest\b|rx ?bar|iq ?bar|barebells|built bar|pure protein|\borgain\b|muscle milk|\bensure\b|\bsmash\b protein|\bbcaa|amino acids?|isopure|optimum nutrition|\bdavid\b.*bar|\bone bar\b|clif builders|kirkland.*protein|vega protein|pea protein|plant protein|ghost protein|\bmyprotein|huel|soylent|protein\b.*\bisolate|\bprotein\b$", None, 'misc_supplement', 'Branded/explicit protein products; overrides nothing (multi-label).'),
('dietary_supplements', r"\bag1\b|athletic greens|psyllium|metamucil|vitamin|fish oil|omega.?3 (capsule|softgel|supplement)|magnesium|electrolyte|\blmnt\b|creatine|apple cider vinegar|\bacv\b|probiotic|fiber supplement|greens powder|\bbloom\b|super ?greens|mct oil|\bmct\b|colostrum|\bnuun\b|liquid i\.?v|\bglutamine", None, 'excluded', 'Supplements/powders; not a PDI food group.'),
('coffee_tea', r"coffee|espresso|\blatte|cappuccino|americano|cold brew|macchiato|cortado|flat white|\bmocha|\btea\b|\bteas\b|matcha|\bchai\b|kombucha|yerba|green tea|black tea|herbal tea|nespresso|\bdecaf", r"teaspoons?|coffee cake|tea ?cakes?|coffee creamer only|toffee", 'healthy_plant', 'Coffee/tea drinks (energy mostly from additions).'),
('alcohol', r"\bwine\b|\bwines\b|\bbeers?\b|\bipa\b|\blager\b|\bstout\b|\bpilsner\b|\bale\b|vodka|tequila|whiske?y|bourbon|scotch|\bgin\b|\brum\b|margarita|cocktail|champagne|prosecco|cabernet|chardonnay|pinot|merlot|sauvignon|\brosé\b|\brose wine|riesling|malbec|zinfandel|syrah|shiraz|martini|mimosa|hard seltzer|white claw|high noon|truly hard|\bsake\b|mezcal|sangria|hard cider|spritz|negroni|old fashioned|manhattan|mojito|paloma|bloody mary|moscow mule|daiquiri|\bmichelob|coors|budweiser|bud light|corona|modelo|heineken|guinness|stella artois|\bcider\b|\bsoju\b|\bcava\b|\bbrandy|cognac|aperol|\bliqueur|limoncello|\bport wine|\bsherry\b", r"apple cider vinegar|cider vinegar|wine vinegar|red wine vinegar|non.?alcoholic|\bna beer|athletic brewing|cooking wine|rum raisin|ginger ale|root beer|wine sauce|wine reduction|beer.?battered|vodka sauce|bourbon chicken|whiskey glaze|rose water", 'excluded', 'Alcoholic drinks; also used for aMED alcohol component (frequency).'),
('sugary_drinks', r"\bsoda\b|\bsodas\b|\bcoke\b|coca.?cola|pepsi|sprite|dr\.? pepper|mountain dew|\bfanta|ginger ale|root beer|lemonade|sweet tea|iced tea sweetened|energy drink|red bull|monster energy|gatorade|powerade|frappuccino|\bslurpee|\bboba\b|bubble tea|hot chocolate|hot cocoa|sweetened (iced )?tea|arizona (iced )?tea|\bpunch\b|\bsnapple|vitaminwater|\bhorchata", r"diet coke|coke zero|zero sugar|sugar.?free|\bdiet\b|pepsi zero|sprite zero|\bzero\b", 'less_healthy_plant', 'Sugar-sweetened beverages (diet/zero variants masked out -> diet_drinks).'),
('diet_drinks', r"diet coke|coke zero|diet pepsi|pepsi zero|sprite zero|zero sugar (soda|cola|energy|drink)|diet soda|sugar.?free (red bull|energy|monster|soda)|\bzevia\b|\bcelsius\b|\bbubly\b|la ?croix|sparkling water|seltzer", r"hard seltzer", 'excluded', 'Artificially sweetened / zero-calorie drinks (UPF-adjacent, not PDI).'),
('fruit_juice', r"\bjuice\b|\bjuices\b", r"lemon juice|lime juice|juice of (a |half )?(lemon|lime)|squeeze of lemon|green juice|celery juice|vegetable juice|beet juice|carrot juice|pickle juice|tomato juice", 'less_healthy_plant', 'Fruit juices (lemon/lime used as flavouring masked out; vegetable juices excluded).'),
('whole_grains', r"\boat(s|meal)?\b|overnight oats|steel.?cut|rolled oats|quinoa|brown rice|wild rice|whole.?wheat|whole.?grain|multigrain|multi.?grain|\bbarley\b|\bfarro\b|buckwheat|bulgur|\bmillet\b|popcorn|\bbran\b|granola|muesli|ezekiel|sprouted (grain|bread|wheat)|\brye\b|pumpernickel|whole meal|wholemeal|shredded wheat|cheerios|kamut|spelt|teff|amaranth|sorghum", r"oat ?milk|oatmilk|oat creamer|oatly", 'healthy_plant', 'Whole grains incl. popcorn, granola/muesli (as Satija/Harvard FFQ conventions).'),
('refined_grains', r"\bbread\b|\bbreads\b|\btoast\b|\bbagels?\b|\bbuns?\b|\brolls?\b|baguette|croissant|ciabatta|focaccia|brioche|\bpita\b|\bnaan\b|sourdough|\btortillas?\b|\bwraps?\b|\brice\b|\bpasta\b|spaghetti|penne|linguine|fettuccine|macaroni|lasagna|ravioli|gnocchi|noodles?|ramen|\budon\b|\bpho\b|couscous|crackers?|pretzels?|\bcereal\b|pancakes?|waffles?|\bcrepes?\b|english muffin|\bbiscuits?\b|\bsushi\b|\bmaki\b|\bonigiri|\bdumplings?\b|\bgrits\b|cornbread|\bpolenta\b|\bflatbread|\btaco shell|\bpita chips|rice cakes?|\bbibimbap|\brisotto|fried rice|burrito|quesadilla|sandwich|\bsub\b|hoagie|panini|\bpizza", r"brown rice|wild rice|whole.?wheat (bread|toast|tortilla|pasta|wrap|bagel|crackers?)|whole.?grain (bread|toast|crackers?|pasta|wrap|tortilla)|multigrain (bread|toast)|ezekiel (bread|toast|wrap|tortilla)|sprouted (grain )?(bread|toast)|rye (bread|toast)|cauliflower rice|riced cauliflower|rice vinegar|rice wine|rice paper|lettuce wraps?|egg rolls?|spring rolls?|\bkonjac|shirataki|keto (bread|tortilla|wrap)|low carb (bread|tortilla|wrap)|almond flour|protein (bread|pancake|waffle)|zucchini noodles|zoodles|\bbun ?less|no bun|without (the )?bun|cinnamon rolls?|rice crispy|rice krispie", 'less_healthy_plant', 'Refined grains; composite dishes (sandwich, burrito, pizza) counted as grain-containing.'),
('potatoes', r"potato(es)?|\bfries\b|french fry|hash ?browns?|tater tots?|\bchips\b|potato chips|\bcrisps\b|\bmash(ed)?\b", r"sweet potato(es)?|sweet potato fries|tortilla chips|kale chips|chocolate chips?|pita chips|veggie chips|banana chips|coconut chips|protein chips|quest chips|pork rind chips|cheese chips|apple chips|chips? and salsa|chips? & salsa", 'less_healthy_plant', 'White potatoes and potato chips/fries.'),
('salty_snacks', r"\bchips\b|\bcrisps\b|tortilla chips|pretzels?|doritos|cheetos|cheez.?its?|goldfish|pork rinds?|chicharron|\bfritos\b|tostitos|\bpuffs\b|veggie straws|snack mix|chex mix", r"chocolate chips?|protein (chips|puffs)|quest chips|kale chips|coconut chips|banana chips|apple chips", 'excluded', 'Salty packaged snacks (UPF proxy; potato chips also count in potatoes).'),
('sweets_desserts', r"cookies?|\bcake\b|\bcakes\b|cupcake|cheesecake|brownies?|chocolate|\bcandy\b|candies|ice cream|gelato|sorbet|frozen yogurt|froyo|donuts?|doughnuts?|\bpie\b|pastry|pastries|danish|muffins?|scone|cinnamon rolls?|dessert|fudge|caramel|toffee|gummies|gummy|marshmallow|milkshake|\bshake shack|\bhoney\b|maple syrup|\bsyrup\b|\bjam\b|jelly|\bsugar\b|nutella|tiramisu|churros?|macarons?|\bmochi\b|truffles?|m&ms?|snickers|reese|kit ?kat|twix|skittles|licorice|lollipop|popsicle|\btart\b|cobbler|crumble|pudding|custard|\bflan\b|baklava|cannoli|banana bread|sweet roll|pop.?tarts?|rice krispie|s'?mores", r"protein (bar|shake|cookie|powder|drink|ice cream|pudding)|chocolate (protein|whey|premier|fairlife|core power|milk protein)|(rx|iq|quest|david|barebells|built|one) ?bar|cocoa nibs|cacao nibs|chia (seed )?pudding|sugar.?free|no sugar|zero sugar|sugar snap|\bhoney ?(dew|crisp)|honeycrisp|honeydew|coffee with (milk and )?sugar|sugar.?free syrup|sugar free|unsweetened|dark chocolate \d{2}%|\bjelly beans?|peanut butter (and|&) jelly|chocolate milk", 'less_healthy_plant', 'Sweets/desserts/added-sugar foods (protein-branded and cocoa nibs masked). Dark chocolate retained.'),
('fruit', r"\bapples?\b|bananas?|berr(y|ies)|blueberr|strawberr|raspberr|blackberr|cranberr|\boranges?\b|grapefruit|\bgrapes?\b|\bkiwis?\b|peach(es)?|\bpears?\b|mangos?|mangoes|pineapple|cherr(y|ies)|watermelon|\bmelon|cantaloupe|honeydew|\bdates\b|medjool|clementines?|mandarins?|tangerines?|satsuma|\bplums?\b|apricots?|\bfigs?\b|pomegranate|papaya|guava|lychee|nectarine|persimmon|passion ?fruit|dragon ?fruit|\bfruit\b|\bfruits\b|raisins?|prunes|acai|plantain|applesauce|apple slices|honeycrisp|\bjackfruit", r"apple cider|cider vinegar|apple juice|orange juice|grapefruit juice|cranberry juice|pineapple juice|grape juice|fruit juice|cherry tomato(es)?|grape tomato(es)?|grapeseed|orange chicken|fruit snacks?|fruit roll|fruit loops|froot loops|date night|up ?to ?date|cherry coke|berry (protein|flavou?r)|(blueberry|strawberry|raspberry|cherry|apple|banana|peach) (muffin|pie|cake|scone|danish|crisp|cobbler|bread|ice cream|protein|bar|yogurt|greek yogurt|cheesecake|pancake|waffle|tart|crumble|turnover|donut|croissant|fritter|syrup|jam|jelly|flavou?r(ed)?|frozen yogurt|smoothie bowl|crumb)|pineapple (pizza)|blue ?berry (muffin|pie)|banana (bread|pudding|split|chips|nut)|apple pie|apple crisp|chocolate (covered )?(strawberr|cherr|raisin)", 'healthy_plant', 'Whole fruit (juices, fruit-flavoured desserts/products masked).'),
('vegetables', r"broccoli|broccolini|spinach|\bkale\b|lettuce|romaine|arugula|\bgreens\b|mixed greens|\bsalads?\b|carrots?|celery|cucumbers?|tomato(es)?|bell peppers?|\bpeppers\b|jalapeno|\bonions?\b|zucchini|asparagus|cauliflower|cabbage|sauerkraut|kimchi|mushrooms?|green beans|string beans|brussels|\bbeets?\b|beetroot|squash|pumpkin|eggplant|aubergine|artichoke|sweet potato(es)?|\byams?\b|\bpeas\b|snap peas|snow peas|bok choy|chard|collard|radish|leeks?|okra|\bcorn\b|edamame|veggies|vegetables?|\bveg\b|salsa|guacamole|gazpacho|pico de gallo|bean sprouts|microgreens|watercress|fennel|turnip|parsnip|jicama|seaweed|nori|\bpickles?\b|olives?\b|garlic|ginger|coleslaw|ratatouille|stir.?fry|sprouts", r"carrot cake|pumpkin (pie|spice|bread|muffin|seeds?|latte|cheesecake)|pumpkin seed|corn (dog|chips|syrup|bread|tortilla|flakes|starch|muffin|beef|nuts)|popcorn|candy corn|corned beef|cornbread|corn ?flakes|tomato (sauce|ketchup)|ketchup|olive oil|onion rings|egg ?plant parm|garlic bread|ginger (ale|beer|snaps?|bread|cookies?)|gingerbread|fruit salad|egg salad|tuna salad|chicken salad|potato salad|pasta salad|macaroni salad|shrimp salad|salmon salad|seaweed snacks?|sweet potato fries|pepperoni|pepper jack|dr\.? pepper|black pepper|salt (and|&) pepper|peppermint|olive garden|squash blossom", 'healthy_plant', 'Vegetables incl. salads, sweet potato, corn, salsa/guacamole; dishes like egg/tuna salad masked (protein salads).'),
('legumes', r"\bbeans?\b|black beans|kidney beans|pinto|garbanzo|chickpeas?|lentils?|\bdal\b|\bdahl\b|hummus|houmous|edamame|\btofu\b|tempeh|\bsoy\b|soybeans?|split peas|refried|falafel|\bmiso\b|black.?eyed peas|lima beans|navy beans|cannellini|white beans|baked beans|bean soup|chili beans", r"green beans|string beans|coffee beans?|jelly beans?|vanilla beans?|cocoa beans?|cacao beans?|soy sauce|soy milk|soy latte|soy creamer|\bbeans? sprouts|espresso beans", 'healthy_plant', 'Legumes, pulses, soy foods (green beans -> vegetables; soy sauce masked).'),
('nuts_seeds', r"almonds?\b|cashews?|pistachios?|walnuts?|pecans?|macadamia|brazil nuts?|hazelnuts?|pine nuts|peanuts?|\bnuts\b|mixed nuts|nut butter|peanut butter|almond butter|cashew butter|sunflower butter|sunbutter|tahini|chia|flax|pumpkin seeds?|pepitas|sunflower seeds?|hemp (seeds?|hearts)|sesame seeds|\bseeds\b|trail mix|marcona|almond flour|nut mix", r"almond ?milk|almondmilk|almond creamer|almond breeze|peanut butter (cup|cups|m&m|cookie|cookies|ice cream|pie|cheesecake)|reese|doughnuts?|donuts?|nutella|coconut", 'healthy_plant', 'Tree nuts, peanuts, nut/seed butters, seeds.'),
('plant_oils_avocado', r"olive oil|\bevoo\b|extra virgin|avocado oil|canola oil|vegetable oil|sesame oil|sunflower oil|walnut oil|flaxseed oil|\bavocados?\b|guacamole|\bolives?\b", r"avocado toast", 'healthy_plant', 'Vegetable oils + avocado/olives (aMED MUFA substitute). Avocado toast counted under refined grains + avocado? (masked: toast only).'),
('plant_milk', r"almond ?milk|almondmilk|oat ?milk|oatmilk|oatly|soy ?milk|coconut milk|cashew milk|rice milk|pea milk|ripple milk|almond breeze|silk (almond|oat|soy)|plant.?based milk|non.?dairy (milk|creamer)", None, 'excluded', 'Plant-based milks (descriptive; not scored in PDI).'),
('red_meat', r"steak|\bbeef\b|ribeye|rib.?eye|sirloin|filet mignon|tenderloin|ground beef|brisket|prime rib|short ribs?|\bribs\b|\blamb\b|lamb chops?|mutton|\bveal\b|\bbison\b|venison|\belk\b|\bpork\b|pork chops?|pork loin|pulled pork|carnitas|meatballs?|meatloaf|burger|hamburger|cheeseburger|patty|patties|\bgyro\b|shawarma|\bbulgogi|\bkebab|\bfajitas?\b.*beef|carne asada|barbacoa|bolognese|chili con carne|beef chili|\bchili\b|\bgoat\b|liver|oxtail|bone marrow|tri.?tip|flank|skirt steak|ny strip|new york strip|t.?bone|porterhouse|chuck", r"beef (jerky|sticks?|snack sticks?|stick)|meat sticks?|jerky|corned beef|beef bacon|pork rinds?|pork belly bacon|turkey burger|chicken burger|veggie burger|impossible burger|beyond burger|black bean burger|salmon burger|tuna steak|salmon steak|cauliflower steak|chicken (fried )?steak|cod liver|chicken liver|pork sausage|beef sausage|beef hot dog|beef frank|ground turkey|turkey chili|chicken chili|white chicken chili|veggie chili|vegetarian chili|chili (oil|crisp|flakes|powder|sauce|lime|pepper)|sweet chili|chili.?lime", 'animal', 'Unprocessed red meat incl. pork; burgers counted (also fast_food). Processed forms masked.'),
('processed_meat', r"bacon|sausages?|\bham\b|salami|pepperoni|hot ?dogs?|\bfranks?\b|bratwurst|\bbrats?\b|chorizo|prosciutto|pancetta|jerky|beef sticks?|meat sticks?|snack sticks?|\bchomps\b|deli (meat|turkey|ham)|lunch ?meat|cold cuts|bologna|pastrami|corned beef|\bspam\b|kielbasa|andouille|mortadella|capicola|soppressata|charcuterie|\blox\b|smoked salmon|canadian bacon|turkey bacon|chicken sausage|biltong|summer sausage|\bslim jim|\bcountry archer|pork rinds?|chicharron", r"bacon bits? \(?imitation|veggie bacon|tempeh bacon|coconut bacon|hamburger|\bhamachi|graham|champagne|shame|gotham|hampton", 'animal', 'Processed meats (cured, smoked, sticks/jerky). Smoked salmon/lox also in fish.'),
('poultry', r"chicken|turkey|\bduck\b|\bhens?\b|cornish hen|\bquail\b|poultry|\bwings?\b|drumsticks?|\bthighs?\b|rotisserie", r"turkey bacon|chicken sausage|turkey sausage|deli turkey|turkey (deli|lunch|jerky|sticks?|pepperoni|ham|bologna)|chicken (of the sea|bouillon|stock|broth only)|chick.?fil.?a nuggets|chickpea|turkey tail mushroom", 'animal', 'Poultry (processed poultry masked -> processed_meat).'),
('fish_seafood', r"salmon|\btuna\b|shrimp|prawns?|\bfish\b|\bcod\b|tilapia|sardines?|anchov|\bcrab\b|lobster|scallops?|oysters?|mussels?|clams?|\bsushi\b|sashimi|\bpoke\b|halibut|\btrout\b|mahi|sea ?bass|branzino|snapper|mackerel|herring|swordfish|catfish|\bsole\b|flounder|haddock|pollock|calamari|squid|octopus|\blox\b|caviar|\broe\b|ceviche|\bseafood|yellowtail|hamachi|\beel\b|unagi|\bcrawfish|crayfish|langostino", r"fish oil|fish sauce|swedish fish|goldfish|tuna steak? ?sandwich ?only", 'animal', 'Fish and seafood (fish oil supplements masked).'),
('eggs', r"\beggs?\b|omelet(te)?s?|frittata|egg whites?|\bquiche|shakshuka|egg bites|deviled|scrambled|benedict|\begg salad|huevos", r"eggplant|egg ?nog|eggo|egg rolls?|egg noodles?|easter egg|cadbury|egg drop soup only", 'animal', 'Eggs and egg dishes.'),
('dairy', r"\bmilk\b|whole milk|skim milk|2% milk|\bcheese|cheddar|mozzarella|parmesan|parmigiano|reggiano|feta|\bbrie\b|gouda|swiss cheese|provolone|ricotta|mascarpone|burrata|halloumi|goat cheese|blue cheese|string cheese|babybel|cottage cheese|cream cheese|yogh?urts?|\bskyr\b|kefir|\bgreek yogurt|\bfage\b|chobani|\bsiggi|\bwhey\b|\bcream\b|half ?(&|and) ?half|creamer|sour cream|\blassi|\bmilk ?chocolate|queso|paneer|labneh|fairlife milk|\bdairy\b", r"almond ?milk|almondmilk|oat ?milk|oatmilk|soy ?milk|coconut (milk|cream|yogurt)|cashew (milk|cheese)|rice milk|non.?dairy|dairy.?free|vegan cheese|plant.?based (milk|cheese|yogurt)|milk chocolate|ice cream|cream of|cream sauce|creamed spinach|sour cream and onion|whipped cream|cream puff|creamsicle|cookies (and|&|n) cream|buttermilk pancakes?|nut cheese|cheesecake|milkshake|\bmilk thistle|almond creamer|oat creamer|coconut creamer|heavy cream|whipping cream", 'animal', 'Milk, cheese, yogurt, cream; plant milks and desserts masked.'),
('butter_animal_fat', r"\bbutter\b|\bghee\b|\blard\b|tallow|heavy cream|whipping cream|duck fat|beef fat|bacon (fat|grease)|schmaltz|bulletproof", r"peanut butter|almond butter|nut butter|cashew butter|sunflower butter|seed butter|apple butter|cocoa butter|cacao butter|shea butter|butternut|butterfinger|butter ?scotch|butter ?milk|butter lettuce|butter beans?|butter chicken|i can.?t believe it.?s not butter|plant butter|vegan butter|earth balance|cookie butter|pecan butter|macadamia butter|hazelnut butter|coconut butter|butter crackers?", 'animal', 'Animal fats (butter, ghee, lard, heavy cream; bulletproof coffee).'),
('pizza', r"\bpizza|calzone|stromboli", r"pizza sauce only|cauliflower pizza crust only", 'misc_animal', 'Pizza (Satija misc. animal-based category; also UPF proxy).'),
('fast_food', r"mcdonald|\bmcd'?s\b|big mac|mcmuffin|burger king|whopper|wendy'?s|taco bell|chick.?fil.?a|in.?n.?out|five guys|popeyes|\bkfc\b|kentucky fried|\bsubway\b|jersey mike|jimmy john|domino'?s|pizza hut|papa john|little caesar|dairy queen|sonic drive|jack in the box|carl'?s jr|hardee|arby'?s|white castle|panda express|shake shack|whataburger|culver'?s|raising cane|wingstop|del taco|el pollo loco|\bdenny'?s|\bihop\b|krispy kreme|dunkin|cheeseburger|hamburger|\bburgers?\b|french fries|\bfries\b|onion rings|chicken nuggets?|\bnuggets\b|chicken tenders?|chicken strips|fried chicken|chicken fingers|hot ?dogs?|corn ?dogs?|mozzarella sticks|\btater tots|\bfast food|\bdrive.?thru|\bcombo meal|\bhappy meal|\bslider", r"turkey burger|veggie burger|black bean burger|salmon burger|bison burger|lettuce wrap burger|bun.?less burger|protein style|sweet potato fries|air.?fried|baked (fries|chicken)|grilled chicken (tenders?|nuggets?)|homemade (burger|fries|nuggets)", 'excluded', 'Fast-food items and chains (UPF proxy); homemade/air-fried variants masked.'),
('generic_meal_label', r"^(breakfast|lunch|dinner|snack|snacks|meal|brunch|supper|morning meal|evening meal|afternoon meal|afternoon snack|morning snack|evening snack|late night snack|usual (breakfast|lunch|dinner)|my (breakfast|lunch|dinner)|leftovers?|food|dessert|appetizers?|morning drink|evening drink|drink|drinks|water|lemon water|creamy coffee delight|protein-packed breakfast bowl|doctor in the kitchen|goo)$", None, 'excluded', 'Non-informative titles (generic meal labels; reported for coverage, not used).'),
]
titles = pd.Series(tf.index)
titles = titles[titles != '']

# ---------------------------------------------------------------- cell 18: dictionary refinements (verbatim)
Dd = {r[0]: list(r) for r in D}
def add(g, pat): Dd[g][1] = Dd[g][1] + '|' + pat
add('dietary_supplements', r"\bfiber\b|fibre|amino|supplements?|pre.?workout|berberine|pectasol|\bpills?\b|prebiotic|optifiber|fiberwise|meta ?mucil|advocare|beachbody|herbalife|isagenix|ka.?chava|\bd2\b|glycerol|cough drop|\bspark\b|pgx|moringa|pureboost|equi\.?life|unicity|detox|\bthorne\b|\bnuun\b|ashwagandha|turmeric (capsule|supplement)")
add('protein_supplements', r"post.?workout shake|protein supplement|^shake$|\bisolate\b|unjury|immunocal|oikos pro|vital proteins|\brule 1\b|optimal health shake|herbalife formula|isagenix.*shake|jocko molk|proffee|metabolic drive|pro7ein|longe?vity protein|protein (power|packed)|high.?protein")
add('sweets_desserts', r"\boreos?\b|peanut butter cups?|swedish fish|jelly beans?|biscotti|cr[eè]me br[uû]l[eé]e|eggnog|fritter|lemon bars?|\bcacao\b|\bcocoa\b|blue bunny|\bkind bar|whipped cream|magic spoon")
Dd['sweets_desserts'][2] = Dd['sweets_desserts'][2].replace(r"|\bjelly beans?", '')
Dd['fruit'][1] += r"|\bdates?\b|\bcuties?\b|cosmic crisp|granny smith|kiwifruit|sunsweet|date bites"
Dd['fruit'][2] += r"|date night|best by date|cocoa|cacao"
add('legumes', r"lupini|\bnatto\b|\bbrami\b")
add('nuts_seeds', r"nut (bars?|snack|medley|balls?|mix)|mixed nut\b|nut-rition|heart healthy mix|basil seeds?|makhana|nut & seed|\bflackers\b|coconola")
add('vegetables', r"minestrone|super veggie|\bnachos\b.*(bean|pepper)|\bsoup\b.*vegetable")
add('coffee_tea', r"cup of joe|\bcaf[eé]\b|cappucino|proffee|crio bru")
add('processed_meat', r"turkey sticks?|chomp sticks?|landjaeger")
add('red_meat', r"pot roast|\bfilet\b|\broast beef")
add('fast_food', r"\bnachos\b|chipotle")
add('refined_grains', r"\btacos?\b|enchiladas?|crispbread|whisps|\bloaf\b|\bwaffle")
Dd['dairy'][1] += r"|half[- ]?(&|and)[- ]?half"
Dd['fruit_juice'][1] += r"|coconut water"
Dd['generic_meal_label'][1] = r"^(breakfast|lunch|dinner|snack|snacks|meal|brunch|supper|morning meal|evening meal|afternoon meal|afternoon snack|morning snack|evening snack|night snack|late night snack|mid ?day meal|usual (breakfast|lunch|dinner)|normal (breakfast|lunch|dinner)|my (breakfast|lunch|dinner)|leftovers?|food|food item|dessert|appetizers?|(morning|evening|night) drink|drink|drinks|balanced meal|prepared meal|frozen meal|break fast|early|bar|goo|(breakfast|lunch|dinner|meal) ?\d|school day lunch|gloopy glop|morning routine!?|morning (kick|complete|boost)|doctor in the kitchen|green drink)$|^(tap |morning |lemon |lime cayenne )?water(,? (with lemon|drinking))?$"
# Session quirk kept on purpose: condiments_sauces did not exist yet, so this appends the never-matching "|(?!)" to
# generic_meal_label's regex (no effect on matches; the string is part of food_group_dictionary.csv).
add('condiments_sauces' if 'condiments_sauces' in Dd else 'generic_meal_label', r"(?!)")
Dd['condiments_sauces'] = ['condiments_sauces', r"mayo(nnaise)?|dressing|vinegar|ketchup|mustard|\bbbq sauce|hot sauce|soy sauce|\bsauce\b|gravy|\bcinnamon\b|\bspices?\b|seasoning|citrus salt|\bsalt\b|\bpesto\b|aioli|\bjam\b|\bsyrup\b", r"apple cider vinegar|\bacv\b", 'excluded', 'Condiments/sauces/seasonings (descriptive only).']

# ---------------------------------------------------------------- cell 19: final refinements, apply to distinct titles
Dd['sweets_desserts'][2] += r"|(crab|fish|salmon|rice|tuna|potato|corn|zucchini|tea|protein|cauliflower) ?cakes?|pancakes?|potato salad|cream of|honey ?mustard"
Dd['red_meat'][1] = Dd['red_meat'][1].replace(r"|\bchili\b", "")
Dd['vegetables'][2] += r"|(berry|berries|fruit|berry medley|melon|watermelon|citrus|mixed berry) salad"
Dd['fruit'][1] += r"|(berry|fruit|berry medley|melon|watermelon|citrus|mixed berry) salad"
D2 = [tuple(v) for v in Dd.values()]
dict_df = pd.DataFrame(D2, columns=['group', 'include_regex', 'exclude_mask_regex', 'pdi_class', 'notes'])


def apply_dict(titles):
    hits = {}
    for g, inc, exc, _, _ in D2:
        t = titles
        if exc: t = t.str.replace(exc, ' ', regex=True)
        hits[g] = t.str.contains(inc, regex=True).values
    H = pd.DataFrame(hits, index=titles.values)
    other = H.drop(columns='generic_meal_label').any(axis=1); H.loc[other, 'generic_meal_label'] = False
    return H


H = apply_dict(titles)
food_cols = [c for c in H.columns if c != 'generic_meal_label']
tf2 = tf.join(H, how='left').fillna(False)
tot_n = tf2.n.sum()
print('dictionary applied to', len(titles), 'titles', f'{time.time()-t0:.0f}s')

# ---------------------------------------------------------------- cell 20: per-log group allocation
E = w[w.ok][['USER_ID', 'MEAL_EVENT_ID', 'day', 'local_ts', 'MEAL_HOUR', 'CALORIES', 'CARBS_G', 'PROTEIN_G', 'FAT_G', 'FIBER_G']].copy()
E['hr'] = E.local_ts.dt.hour + E.local_ts.dt.minute / 60 + E.local_ts.dt.second / 3600
Hb = H.reindex(L.title.values).fillna(False).astype(bool).reset_index(drop=True)
L = L.reset_index(drop=True)
G = Hb[food_cols].values; ng = G.sum(1)
pdi_class = dict(zip(dict_df.group, dict_df.pdi_class))
ps_plant = L.title.str.contains(r"pea protein|plant.?based|plant protein|vegan|soy protein|vega\b|orgain|rice protein|hemp protein", regex=True).values
cat_animal = L.FOOD_CATEGORY.isin(['meat_protein', 'seafood', 'eggs', 'dairy', 'protein_supplement']).values
cat_plant = L.FOOD_CATEGORY.isin(['fruit', 'vegetables', 'nuts_seeds', 'grains_carbs', 'salad_greens', 'healthy_fats']).values
alloc = np.where(ng[:, None] > 0, G * (L.kcal.values / np.maximum(ng, 1))[:, None], 0.0)
A = pd.DataFrame(alloc, columns=['kg_' + g for g in food_cols])
L = pd.concat([L, A, Hb[food_cols].add_prefix('hit_')], axis=1)
L['unmapped_kcal'] = np.where(ng == 0, L.kcal, 0.0)

# ---------------------------------------------------------------- cell 22: animal/plant split of protein and fat grams
# approximate protein & fat g per 100 kcal for each source-classified group (USDA-typical values, rounded; documented)
WP = {'red_meat': 10, 'processed_meat': 7, 'poultry': 18, 'fish_seafood': 16, 'eggs': 9, 'dairy': 7, 'butter_animal_fat': 0.2, 'pizza': 4, 'protein_supplements': 20,
      'whole_grains': 3.5, 'refined_grains': 3, 'potatoes': 2.5, 'fruit': 1, 'vegetables': 5, 'legumes': 6.5, 'nuts_seeds': 3.5, 'plant_oils_avocado': 1, 'plant_milk': 2,
      'fruit_juice': 0.5, 'sugary_drinks': 0, 'sweets_desserts': 1.2, 'coffee_tea': None}
WF = {'red_meat': 6, 'processed_meat': 8, 'poultry': 4, 'fish_seafood': 4, 'eggs': 7, 'dairy': 6.5, 'butter_animal_fat': 11, 'pizza': 4, 'protein_supplements': 1.5,
      'whole_grains': 1.5, 'refined_grains': 1.2, 'potatoes': 3, 'fruit': 0.3, 'vegetables': 1.2, 'legumes': 1.5, 'nuts_seeds': 8, 'plant_oils_avocado': 10.5, 'plant_milk': 5,
      'fruit_juice': 0.1, 'sugary_drinks': 0, 'sweets_desserts': 4.5, 'coffee_tea': None}
src = {g: ('animal' if pdi_class[g] == 'animal' else 'plant') for g in WP if WP[g] is not None}
src['pizza'] = 'mixed'; src['protein_supplements'] = 'animal'


def frac(W):
    an = np.zeros(len(L)); tot = np.zeros(len(L))
    for g, wt in W.items():
        if wt is None: continue
        h = L['hit_' + g].values.astype(float)
        if g == 'pizza': an += h * wt * 0.5; tot += h * wt
        elif g == 'protein_supplements': an += h * wt * (~ps_plant); tot += h * wt
        elif src[g] == 'animal': an += h * wt; tot += h * wt
        else: tot += h * wt
    return np.where(tot > 0, an / np.where(tot > 0, tot, 1), np.where(cat_animal, 1.0, np.where(cat_plant, 0.0, np.nan)))


afp, aff = frac(WP), frac(WF)
L['prot_a'] = L.protein.fillna(0) * afp; L['prot_p'] = L.protein.fillna(0) * (1 - afp)
L['fat_a'] = L.fat.fillna(0) * aff; L['fat_p'] = L.fat.fillna(0) * (1 - aff)

# ---------------------------------------------------------------- cell 21: person-level features
CATS = sorted([c for c in e.FOOD_CATEGORY.dropna().unique()])


def person_features(E, L):
    f = pd.DataFrame(index=pd.Index(sorted(E.USER_ID.unique()), name='USER_ID'))
    ge = E.groupby('USER_ID')
    c, p, fa = ge.CARBS_G.sum() * 4, ge.PROTEIN_G.sum() * 4, ge.FAT_G.sum() * 9
    tot = c + p + fa
    f['carb_pct'] = c / tot * 100; f['protein_pct'] = p / tot * 100; f['fat_pct'] = fa / tot * 100
    f['fiber_g_per_1000kcal'] = ge.FIBER_G.sum() / ge.CALORIES.sum() * 1000
    dk = E.groupby(['USER_ID', 'day']).agg(kcal=('CALORIES', 'sum'), first=('hr', 'min'))
    f['logged_days'] = dk.groupby('USER_ID').size()
    f['complete_days'] = dk.kcal.ge(800).groupby('USER_ID').sum()
    f['kcal_complete_median'] = dk.kcal.where(dk.kcal >= 800).groupby('USER_ID').median()
    f['events_per_logged_day'] = ge.size() / f.logged_days
    f['late_eating_share'] = (E.MEAL_HOUR >= 20).groupby(E.USER_ID).mean()
    f['late_energy_share'] = (E.CALORIES * (E.MEAL_HOUR >= 20)).groupby(E.USER_ID).sum() / ge.CALORIES.sum()
    f['first_meal_hour'] = dk['first'].groupby('USER_ID').median()
    E4 = E[E.hr >= 4]; f['first_meal_hour_after4'] = E4.groupby(['USER_ID', 'day']).hr.min().groupby('USER_ID').median()
    gl = L.groupby('USER_ID'); K = gl.kcal.sum()
    ck = L.pivot_table(index='USER_ID', columns='FOOD_CATEGORY', values='kcal', aggfunc='sum').reindex(columns=CATS).fillna(0)
    for cc in CATS: f['cat_' + cc] = ck[cc] / K
    kg = gl[['kg_' + g for g in food_cols]].sum().div(K, axis=0)
    for g in food_cols: f['fg_' + g] = kg['kg_' + g]
    f['fg_unmapped'] = gl.unmapped_kcal.sum() / K
    for g in ['coffee_tea', 'alcohol', 'diet_drinks', 'dietary_supplements', 'protein_supplements', 'vegetables', 'fruit']:
        f['logshare_' + g] = gl['hit_' + g].mean()
    f['alcohol_logs_per_logged_day'] = gl.hit_alcohol.sum() / f.logged_days
    f['alcohol_days_per_week'] = L[L.hit_alcohol].groupby('USER_ID').day.nunique().reindex(f.index).fillna(0) / f.logged_days * 7
    f['packaged_share'] = gl.kcal_pkg.sum() / K
    f['scanned_share'] = gl.kcal_scan.sum() / K
    f['ps_union_share'] = (L.kcal * ((L.FOOD_CATEGORY == 'protein_supplement') | L.hit_protein_supplements)).groupby(L.USER_ID).sum() / K
    Pa, Pp, Fa, Fp = gl.prot_a.sum(), gl.prot_p.sum(), gl.fat_a.sum(), gl.fat_p.sum()
    f['animal_protein_pct'] = f.protein_pct * Pa / (Pa + Pp); f['plant_protein_pct'] = f.protein_pct * Pp / (Pa + Pp)
    f['animal_fat_pct'] = f.fat_pct * Fa / (Fa + Fp); f['plant_fat_pct'] = f.fat_pct * Fp / (Fa + Fp)
    return f


F = person_features(E, L)
print('person features', F.shape, f'{time.time()-t0:.0f}s')

# ---------------------------------------------------------------- cell 23: a priori indices
F = F.join(coh.set_index('USER_ID')[['sex', 'age_bucket']])


def qscore(x, k=5):  # 1..k, ties share the lowest rank (zeros -> 1)
    r = x.rank(method='min'); return np.minimum(k, 1 + np.floor(k * (r - 1) / len(x))).astype(int)
def strata(x, k=11): r = x.rank(method='min'); return np.minimum(k - 1, np.floor(k * (r - 1) / len(x))).astype(int)  # 0..10


F['fg_meat_total'] = F.fg_red_meat + F.fg_processed_meat + F.fg_poultry
HP = {'whole_grains': 'fg_whole_grains', 'fruit': 'fg_fruit', 'vegetables': 'fg_vegetables', 'nuts': 'fg_nuts_seeds', 'legumes': 'fg_legumes', 'veg_oils_avocado': 'fg_plant_oils_avocado', 'coffee_tea': 'logshare_coffee_tea'}
LP = {'fruit_juice': 'fg_fruit_juice', 'sugary_drinks': 'fg_sugary_drinks', 'refined_grains': 'fg_refined_grains', 'potatoes': 'fg_potatoes', 'sweets_desserts': 'fg_sweets_desserts'}
AN = {'animal_fat': 'fg_butter_animal_fat', 'dairy': 'fg_dairy', 'eggs': 'fg_eggs', 'fish_seafood': 'fg_fish_seafood', 'meat': 'fg_meat_total', 'misc_animal_pizza': 'fg_pizza'}
Q = {k: qscore(F[v]) for k, v in {**HP, **LP, **AN}.items()}
pos = lambda k: Q[k]; rev = lambda k: 6 - Q[k]
F['pdi'] = sum(pos(k) for k in HP) + sum(pos(k) for k in LP) + sum(rev(k) for k in AN)
F['hpdi'] = sum(pos(k) for k in HP) + sum(rev(k) for k in LP) + sum(rev(k) for k in AN)
F['updi'] = sum(rev(k) for k in HP) + sum(pos(k) for k in LP) + sum(rev(k) for k in AN)
# aMED-style
def above(x): m = x.median(); return ((x >= m) if m > 0 else (x > 0)).astype(int)
F['med_alcohol_moderate'] = np.where(F.sex.eq('male'), F.alcohol_logs_per_logged_day.between(0.71, 1.79), F.alcohol_logs_per_logged_day.between(0.36, 1.07)).astype(int)
medc = {'vegetables': above(F.fg_vegetables), 'legumes': above(F.fg_legumes), 'fruit': above(F.fg_fruit), 'nuts': above(F.fg_nuts_seeds),
        'whole_grains': above(F.fg_whole_grains), 'fish': above(F.fg_fish_seafood), 'plant_oils_avocado': above(F.fg_plant_oils_avocado),
        'red_processed_meat_low': (F.fg_red_meat + F.fg_processed_meat <= (F.fg_red_meat + F.fg_processed_meat).median()).astype(int),
        'alcohol_moderate': F.med_alcohol_moderate}
F['med_score'] = sum(medc.values())
# low-carb (Halton)
F['lcd_overall'] = (10 - strata(F.carb_pct)) + strata(F.protein_pct) + strata(F.fat_pct)
F['lcd_animal'] = (10 - strata(F.carb_pct)) + strata(F.animal_protein_pct) + strata(F.animal_fat_pct)
F['lcd_plant'] = (10 - strata(F.carb_pct)) + strata(F.plant_protein_pct) + strata(F.plant_fat_pct)
# UPF proxy
F['upf_energy_share'] = F[['fg_fast_food', 'fg_pizza', 'fg_sweets_desserts', 'fg_sugary_drinks', 'fg_processed_meat', 'fg_salty_snacks']].sum(axis=1)
z = lambda x: (x - x.mean()) / x.std()
F['upf_proxy'] = (z(F.upf_energy_share) + z(F.packaged_share)) / 2
F['protein_supplement_share'] = F.ps_union_share
F['heavy_protein_supplement_user'] = F.protein_supplement_share >= 0.15

# ---------------------------------------------------------------- cell 24: PCA feature pipeline
SH = ['logshare_coffee_tea'] + ['fg_' + g for g in ['protein_supplements', 'alcohol', 'sugary_drinks', 'fruit_juice', 'whole_grains', 'refined_grains', 'potatoes', 'salty_snacks', 'sweets_desserts', 'fruit', 'vegetables', 'legumes', 'nuts_seeds', 'plant_oils_avocado', 'plant_milk', 'red_meat', 'processed_meat', 'poultry', 'fish_seafood', 'eggs', 'dairy', 'butter_animal_fat', 'pizza', 'fast_food']] + ['late_eating_share']
LIN = ['carb_pct', 'protein_pct', 'fat_pct', 'fiber_g_per_1000kcal', 'events_per_logged_day', 'first_meal_hour']
FEATS = LIN + SH


class Pipe:
    def fit(self, X):
        X = self._tr(X); self.lo = X.quantile(0.005); self.hi = X.quantile(0.995)
        X = X.clip(self.lo, self.hi, axis=1); self.sc = StandardScaler().fit(X); Z = self.sc.transform(X)
        self.pca = PCA().fit(Z); return self
    def _tr(self, X): X = X[FEATS].copy(); X[SH] = np.sqrt(X[SH].clip(lower=0)); return X
    def z(self, X): return self.sc.transform(self._tr(X).clip(self.lo, self.hi, axis=1))
    def pcs(self, X): return self.pca.transform(self.z(X))


pipe = Pipe().fit(F)  # the session called this object P
m = int((pipe.pca.explained_variance_ > 1).sum())  # Kaiser
print('PCA features', len(FEATS), 'Kaiser m', m)

# ---------------------------------------------------------------- cell 25: k-means on the first m PC scores (k = 3, 4, 5 used)
S = pipe.pcs(F)[:, :m]
fits = {('kmeans', k): KMeans(k, n_init=20, random_state=0).fit(S) for k in (3, 4, 5)}

# ---------------------------------------------------------------- cells 26-27: features on odd/even and first/second-half days
dd = E[['USER_ID', 'day']].drop_duplicates().sort_values(['USER_ID', 'day'])
dd['i'] = dd.groupby('USER_ID').cumcount(); dd['nd'] = dd.groupby('USER_ID').day.transform('size')
dd['oddeven'] = np.where(dd.i % 2 == 0, 'odd', 'even')   # 1st,3rd,... logged day = 'odd'
dd['chrono'] = np.where(dd.i < np.ceil(dd.nd / 2), 'first', 'second')
halves = {}
for col, vals in [('oddeven', ['odd', 'even']), ('chrono', ['first', 'second'])]:
    for v in vals:
        keep = dd[dd[col] == v][['USER_ID', 'day']]
        Es = E.merge(keep, on=['USER_ID', 'day']); Ls = L.merge(keep, on=['USER_ID', 'day'])
        halves[v] = person_features(Es, Ls).reindex(F.index)
Sh = {v: pipe.pcs(halves[v])[:, :m] for v in halves}

# ---------------------------------------------------------------- cell 29: profiles, relabelled by size
def relabel(lab):
    order = pd.Series(lab).value_counts().index; mp = {o: i + 1 for i, o in enumerate(order)}; return np.array([mp[x] for x in lab])


labs = {k: relabel(fits[('kmeans', k)].predict(S)) for k in [3, 4, 5]}
F['profile_k4'] = labs[4]; F['profile_k3'] = labs[3]; F['profile_k5'] = labs[5]

# ---------------------------------------------------------------- cell 30: names, margins, half-day profiles, PCs, components
names = {1: 'Refined-grain & convenience mixed', 2: 'Lower-carb whole-food (veg, nuts, oils, fish)', 3: 'Plant-forward high-fibre, higher-carb', 4: 'Very-low-carb animal-based (meat, eggs, butter)'}
F['profile_label'] = F.profile_k4; F['profile_name'] = F.profile_k4.map(names)
km4 = fits[('kmeans', 4)]
dist = km4.transform(S); ds = np.sort(dist, 1); F['profile_margin_ratio'] = ds[:, 0] / ds[:, 1]
mp_raw = {}  # map raw km labels -> relabeled
for r, l in zip(km4.labels_, labs[4]): mp_raw[r] = l
for v in ['odd', 'even', 'first', 'second']: F[f'profile_{v}_days'] = pd.Series(km4.predict(Sh[v])).map(mp_raw).values
PCS = pipe.pcs(F)[:, :10]
for i in range(10): F[f'PC{i+1}'] = PCS[:, i]
for k, v in Q.items(): F[f'pdi_q_{k}'] = v
for k, v in medc.items(): F[f'med_c_{k}'] = v

# ---------------------------------------------------------------- cell 31: write diet_features + food_group_dictionary
out = F.drop(columns=['sex', 'age_bucket', 'ps_union_share']).reset_index()
assert len(out) == 3973 and out.USER_ID.is_unique and set(out.USER_ID) == set(coh[coh.diet_ok].USER_ID)
out.to_parquet(P.out('diet_features.parquet'), index=False)
dd_out = dict_df.copy()
dd_out['protein_g_per_100kcal_weight'] = dd_out.group.map(WP); dd_out['fat_g_per_100kcal_weight'] = dd_out.group.map(WF)
dd_out['source_class_for_lowcarb'] = dd_out.group.map(src)
lg = pd.Series({g: (tf2.n * tf2[g]).sum() / tot_n for g in H.columns}); kg_ = pd.Series({g: L['kg_' + g].sum() / L.kcal.sum() for g in food_cols})
dd_out['pct_logs_matched'] = dd_out.group.map(lg * 100).round(2); dd_out['pct_energy_allocated'] = dd_out.group.map(kg_ * 100).round(2)
dd_out.to_csv(P.out('food_group_dictionary.csv'), index=False)
print('wrote', P.out('diet_features.parquet'), out.shape, 'and', P.out('food_group_dictionary.csv'), dd_out.shape,
      f'{time.time()-t0:.0f}s')
