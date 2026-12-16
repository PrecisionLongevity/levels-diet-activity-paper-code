"""Historical substitution model block for the NHANES component of Figure S2.
See README.md. Source locations point at adjacent scripts. This is reference code,
outside the main workflow. Use a restricted working directory for survey inputs.
"""
import io, contextlib, warnings, numpy as np, pandas as pd, re, os, time
warnings.filterwarnings('ignore'); t0=time.time()
from pathlib import Path
here = Path(__file__).resolve().parent
CRP_SRC = str(here/'nhanes_crp_pipeline.py')
PROJ_PATH='prior/levels_diet_axis_projection.csv'; LREF_PATH='prior/levels_reference_diet_axes.csv'
src=(here/'nhanes_axes_pipeline.py').read_text()
assert '# ---------------- G.' in src
with contextlib.redirect_stdout(io.StringIO()): exec(src[:src.find('# ---------------- G.')])
WP=['vegetables','fruit','legumes','nuts & seeds','whole grains','avocado & olives','soy foods','starchy vegetables']
RF=['refined grains','sweets & added sugars','sugary drinks','fruit juice','savory snacks','potatoes','mixed dishes']
AN=['red meat','processed meat','poultry','eggs','fish & seafood','cheese','cream & butter','milk & yogurt']
assert set(WP+RF+AN)<=set(GRP), set(WP+RF+AN)-set(GRP)
K=DK.groupby('SEQN').sum(); tot=K.sum(1)
SH=pd.DataFrame({'wp5':K[WP].sum(1),'rf5':K[RF].sum(1),'an5':K[AN].sum(1)}).div(tot,axis=0)*100/5; SH['ot5']=20-SH.sum(1)
D0=D0.drop(columns=[c for c in SH.columns if c in D0.columns]).merge(SH.reset_index(),on='SEQN',how='left')
ex=[]
for s in CYC:
    b=rd('BPQ',s); bc=[c for c in ['BPQ080','BPQ090D','BPQ100D'] if c in b.columns]; d1=rd('DR1TOT',s)
    ex.append(b[['SEQN']+bc].merge(d1[['SEQN']+[c for c in ['DRQSDT2'] if c in d1.columns]],on='SEQN',how='outer'))
EX=pd.concat(ex,ignore_index=True); D0=D0.drop(columns=[c for c in EX.columns if c!='SEQN' and c in D0.columns]).merge(EX,on='SEQN',how='left')
D0['aware']=(D0.BPQ080==1)|(D0.BPQ090D==1)|(D0.BPQ100D==1)|D0.lipid_med|(D0.DRQSDT2==2)
rows=[]
def fitset(o, label, mask=None, adj=()):
    dm,wt,cy=domain(o,'mean'); df=D0[dm].copy(); df['w']=wt[dm]; df=df.dropna(subset=['rf5','an5','wp5']); allp=allp_for(cy)
    if mask is not None: df=df[mask(df)]
    y=np.log(df[OUT[o][0]].values)
    a=svyfit(df,y,['rf5','an5','ot5'],adj,allp,'kcal_mean'); b=svyfit(df,y,['wp5','an5','ot5'],adj,allp,'kcal_mean')
    for t,r in [('rf_wp',a['rf5']),('an_wp',a['an5']),('an_rf',b['an5'])]:
        rows.append(dict(outcome=o,marker=OUT[o][2],analysis=label,model='Base + BMI' if 'bmi' in adj else 'Base',term=t,n=len(df),b=r['b'],pct=100*np.exp(r['b'])-100,lo=100*np.exp(r['lo'])-100,hi=100*np.exp(r['hi'])-100,p=r['p']))
    return df
for o in OUT:
    df_=fitset(o,'All'); fitset(o,'All',adj=('bmi',))
for o in ['apob','ldl']:
    fitset(o,'No lipid-lowering drug',lambda d: ~d.lipid_med); fitset(o,'Unaware of high cholesterol (not told, no drug, no low-fat diet)',lambda d: ~d.aware)
    fitset(o,'BMI <25',lambda d: d.bmi<25); fitset(o,'BMI 25 to <30',lambda d: d.bmi.between(25,30,inclusive='left')); fitset(o,'BMI 30 or more',lambda d: d.bmi>=30)
    fitset(o,'Age <50 y',lambda d: d.RIDAGEYR<50); fitset(o,'Age 50 y or older',lambda d: d.RIDAGEYR>=50); fitset(o,'Two recall days',lambda d: d.ndays==2)
NS=pd.DataFrame(rows); os.makedirs('v8/res',exist_ok=True); NS.to_csv('v8/res/nhanes_substitution_models.csv',index=False)
dm,wt,cy=domain('apob','mean'); df=D0[dm].dropna(subset=['rf5','an5','wp5']).copy(); w=wt[dm].loc[df.index]
dist=pd.DataFrame([dict(category=k,nhanes_weighted_mean_pctE=5*np.average(df[c],weights=w),nhanes_sd_pctE=5*wsd(df[c].values,w.values)) for k,c in [('Whole plant foods','wp5'),('Refined or processed foods','rf5'),('Animal foods','an5'),('Other foods','ot5')]])
for k,c,thr in [('animal share at or above 36.9% of energy (cohort mean)','an5',36.9/5),('whole plant share at or above 25.0% of energy (cohort mean)','wp5',25.0/5),('refined share at or below 24.3% of energy (cohort mean)','rf5',24.3/5)]:
    v=(df[c]>=thr) if 'above' in k else (df[c]<=thr); dist.loc[len(dist)]=dict(category='NHANES adults with '+k+', weighted %',nhanes_weighted_mean_pctE=100*np.average(v,weights=w),nhanes_sd_pctE=np.nan)
dist.to_csv('v8/res/nhanes_share_distribution.csv',index=False)
