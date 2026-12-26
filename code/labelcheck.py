import pandas as pd, numpy as np, re, json
from statsmodels.stats.proportion import proportion_confint
df=pd.read_pickle('vcdb_tier.pkl'); df['nw']=df.summary.str.split().str.len()
d=df[df.nw>=5].copy()
NM=r"\b(potential(ly)?|may have|might have|could have|no evidence|not (been )?accessed|no indication|unauthori[sz]ed access (was )?not|encrypted|password[- ]protected|recovered|returned|lost|missing|misplaced|stolen (laptop|computer|device|vehicle|car)|at risk|possible)\b"
CR=r"\b(stole|stolen data|data (was )?stolen|exfiltrat\w*|leak(ed)?|posted|dumped|accessed|fraud(ulent)?|ransom(ware)?|encrypted (files|systems|data) (and|for)|sold|used (the|their|stolen)|identity theft|compromised)\b"
d['nm_cue']=d.summary.str.contains(NM,case=False,regex=True); d['cr_cue']=d.summary.str.contains(CR,case=False,regex=True)
out={}
for t in ['Near miss','Critical']:
    s=d[d.tier==t]
    for c in ['nm_cue','cr_cue']:
        k=int(s[c].sum()); n=len(s); lo,hi=proportion_confint(k,n,method='wilson'); out[f'{t}|{c}']=(n,k,k/n,lo,hi)
# the 309 D2-shifted records
s=d[(d.tier=='Critical')&(d.tier_d2=='Near miss')]
for c in ['nm_cue','cr_cue']:
    k=int(s[c].sum()); n=len(s); lo,hi=proportion_confint(k,n,method='wilson'); out[f'D2shift|{c}']=(n,k,k/n,lo,hi)
# near-miss with critical cue but no nm cue = suspicious
nm=d[d.tier=='Near miss']; out['NM_conflict']=int((nm.cr_cue&~nm.nm_cue).sum()); out['NM_n']=len(nm)
cr=d[d.tier=='Critical']; out['CR_conflict']=int((cr.nm_cue&~cr.cr_cue).sum()); out['CR_n']=len(cr)
for k,v in out.items(): print(k,v)
json.dump(out,open('labelcheck.json','w'),indent=1,default=str)
# stratified validation sample for two independent human coders
rng=np.random.default_rng(2026)
df['era']=pd.cut(df.year.fillna(2014),[0,2010,2015,2019,2100],labels=['<=2010','2011-15','2016-19','2020+']).astype(str)
pool=df[(df.nw>=5)&df.tier.isin(['Critical','Near miss','Marginal'])].copy()
pool['stratum']=pool.tier+'|'+pool.channel.str.replace(r' \(.*','',regex=True)+'|'+pool.era
# allocate: 160 near miss, 160 critical, all marginal up to 40, proportional within tier across strata, min 1
parts=[]
for t,n in [('Near miss',160),('Critical',160),('Marginal',40)]:
    p=pool[pool.tier==t]
    w=p.groupby('stratum').size(); alloc=np.maximum(1,np.round(w/w.sum()*n)).astype(int)
    for s,a in alloc.items():
        g=p[p.stratum==s]; parts.append(g.sample(min(a,len(g)),random_state=int(rng.integers(1e9))))
smp=pd.concat(parts).sample(frac=1,random_state=1)
sheet=pd.DataFrame({'id':smp.id,'summary':smp.summary,
  'coder_materialisation (none/exposure/compromise)':'','coder_impact (1-5 or unknown)':'',
  'coder_tech_vuln (0/1)':'','coder_human_error (0/1)':'','coder_org_condition (0/1)':'','coder_notes':''})
key=pd.DataFrame({'id':smp.id,'crosswalk_tier_D1':smp.tier,'crosswalk_tier_D2':smp.tier_d2,'channel':smp.channel,'era':smp.era,'stratum':smp.stratum})
sheet.to_csv('validation_sheet_blind.csv',index=False); key.to_csv('validation_key_hidden.csv',index=False)
print('sample',len(smp)); print(key.crosswalk_tier_D1.value_counts())
