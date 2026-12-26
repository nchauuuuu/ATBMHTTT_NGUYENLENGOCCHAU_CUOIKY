import pandas as pd, numpy as np, json, re
from scipy import stats
import statsmodels.formula.api as smf
import statsmodels.api as sm
df=pd.read_pickle('vcdb.pkl')
has=lambda col,vals: df[col].fillna('').apply(lambda s: any(v in s.split('|') for v in vals))
R={}
# ---------- Tier crosswalk (Ebert et al. Table 1) ----------
crit = (df.disclosure=='Yes') | has('avail',['Interruption','Destruction','Degradation','Obscuration']) | df.rating.isin(['Damaging','Painful','Catastrophic'])
near = (~crit) & ((df.disclosure=='Potentially') | (df.security_incident=='Near miss'))
marg = (~crit)&(~near)&((df.disclosure=='No') | df.rating.isin(['Insignificant','Distracting']))
df['tier']=np.select([crit,near,marg],['Critical','Near miss','Marginal'],'Undetermined')
R['tier']=df.tier.value_counts().to_dict()
# validity check vs independent overall_rating
v=df[df.rating.isin(['Insignificant','Distracting','Damaging','Painful','Catastrophic'])].copy()
v['sev']=v.rating.isin(['Damaging','Painful','Catastrophic'])
# tier without rating
crit2=(v.disclosure=='Yes')|v.avail.fillna('').str.contains('Interruption|Destruction|Degradation|Obscuration')
R['validity']=dict(n=len(v), tab=pd.crosstab(crit2,v.sev).to_dict())
# ---------- Entity coverage (Swiss cheese) ----------
known=lambda col: df[col].fillna('').apply(lambda s: any(x not in ('','Unknown','NA','Other') for x in s.split('|')))
df['E_actor']=known('ext_var')|known('int_var')|df.actors.str.contains('partner')
df['E_source']=known('motive')
df['E_event']=df.tier!='Undetermined'
df['E_vuln_tech']=has('hack_var',['Exploit vuln','Exploit misconfig','SQLi','XSS','Buffer overflow','Path traversal','Forced browsing'])|has('err_var',['Misconfiguration','Programming error'])
df['E_vuln_human']=df.err_var.fillna('').ne('')
df['E_predisp']=has('err_vec',['Inadequate processes','Inadequate technology','Inadequate personnel'])|has('state',['Stored unencrypted','Transmitted unencrypted'])
df['E_predisp_org']=has('err_vec',['Inadequate processes','Inadequate technology','Inadequate personnel'])
df['E_impact']=df.rating.isin(['Insignificant','Distracting','Damaging','Painful','Catastrophic'])|df.loss.notna()|df.data_total.notna()
df['E_impact_rated']=df.rating.isin(['Insignificant','Distracting','Damaging','Painful','Catastrophic'])
cov={c:round(df[c].mean()*100,1) for c in df if c.startswith('E_')}
R['coverage']=cov
# ---------- Discovery channel mapping (Ebert Fig.2) ----------
def chan(r):
    d=r.disc; dv=r.disc_var or ''
    if 'Actor disclosure' in dv: return 'Attacker disclosure'
    if any(x in dv for x in ['Security researcher']): return 'External researcher (ch.2/5)'
    if any(x in dv for x in ['Law enforcement','Emergency response team','Monitoring service']): return 'Higher-level notification (ch.6)'
    if any(x in dv for x in ['Customer','Unrelated 3rd party','Found documents']) or d.startswith('partner'): return 'Other external party (ch.2)'
    if 'Reported by employee' in dv: return 'Employee report (ch.1)'
    if d.startswith('internal'): return 'Internal security function (ch.1)'
    if d.startswith('external'): return 'Other external party (ch.2)'
    return 'Unknown'
df['channel']=df.apply(chan,axis=1)
ct=pd.crosstab(df.channel,df.tier)
R['channel_tier']=ct.to_dict()
sub=df[df.tier.isin(['Critical','Near miss'])&(df.channel!='Unknown')]
ct2=pd.crosstab(sub.channel,sub.tier)
chi2,p,dof,_=stats.chi2_contingency(ct2); n=ct2.values.sum()
R['chan_chi2']=dict(chi2=chi2,p=p,dof=dof,cramersV=np.sqrt(chi2/(n*(min(ct2.shape)-1))),n=int(n))
# share near miss by channel with Wilson CI
from statsmodels.stats.proportion import proportion_confint
rows=[]
for c,r in ct2.iterrows():
    k=r['Near miss']; m=r.sum(); lo,hi=proportion_confint(k,m,method='wilson')
    rows.append(dict(channel=c,n=int(m),nm=int(k),share=k/m,lo=lo,hi=hi))
R['chan_share']=rows
# ---------- RQ3 escalation model ----------
m=df[df.tier.isin(['Critical','Near miss'])].copy()
m['y']=(m.tier=='Critical').astype(int)
m['phish_targeted']=(m.soc_var.fillna('').str.contains('Phishing'))&(m.targeted=='Targeted')
m['phish_opport']=(m.soc_var.fillna('').str.contains('Phishing'))&(m.targeted!='Targeted')
m['ransom']=m.mal_var.fillna('').str.contains('Ransomware')
m['exploit']=m.E_vuln_tech & m.actions.str.contains('hacking')
m['stolen_creds']=m.hack_var.fillna('').str.contains('Use of stolen creds')
m['misconfig']=m.err_var.fillna('').str.contains('Misconfiguration')
m['misdeliv']=m.err_var.fillna('').str.contains('Misdelivery')
m['publish']=m.err_var.fillna('').str.contains('Publishing error')
m['loss_theft']=m.err_var.fillna('').str.contains('Loss')|m.actions.str.contains('physical')
m['misuse']=m.actions.str.contains('misuse')
m['unencrypted']=m.state.fillna('').str.contains('unencrypted')
m['ind']=m.industry.where(m.industry.isin(['62','92','61','52','51','54','44']),'other')
m['size']=np.where(m.emp.isin(['Small','1 to 10','11 to 100','101 to 1000']),'SME',np.where(m.emp.eq('Unknown')|m.emp.isna(),'unk','Large'))
m['era']=pd.cut(m.year.fillna(2014),[0,2010,2015,2019,2100],labels=['<=2010','2011-15','2016-19','2020+']).astype(str)
for b in ['phish_targeted','phish_opport','ransom','exploit','stolen_creds','misconfig','misdeliv','publish','loss_theft','misuse','unencrypted']: m[b]=m[b].astype(int)
f='y ~ phish_targeted + phish_opport + ransom + exploit + stolen_creds + misconfig + misdeliv + publish + loss_theft + misuse + unencrypted + C(ind) + C(size) + C(era)'
lr=smf.logit(f,m).fit(disp=0,cov_type='HC1')
ors=pd.DataFrame({'OR':np.exp(lr.params),'lo':np.exp(lr.conf_int()[0]),'hi':np.exp(lr.conf_int()[1]),'p':lr.pvalues})
R['logit']=ors.round(4).to_dict('index'); R['logit_n']=int(lr.nobs); R['logit_pseudoR2']=lr.prsquared
from sklearn.metrics import roc_auc_score
R['logit_auc']=roc_auc_score(m.y,lr.predict(m))
# Wald test targeted vs opportunistic phishing
R['phish_test']=str(lr.wald_test('phish_targeted - phish_opport = 0',scalar=True))
# escalation ratios per pattern (Heinrich-style)
pat=[]
for b in ['phish_targeted','phish_opport','ransom','exploit','stolen_creds','misconfig','misdeliv','publish','loss_theft','misuse']:
    s=m[m[b]==1]; k=int(s.y.sum()); n_=len(s); lo,hi=proportion_confint(k,n_,method='wilson')
    pat.append(dict(pattern=b,n=n_,crit=k,p=k/n_,lo=lo,hi=hi,nm_per_crit=(n_-k)/max(k,1)))
R['patterns']=pat
m.to_pickle('model.pkl'); df.to_pickle('vcdb_tier.pkl')
# ---------- leading indicator panel ----------
p=df[df.tier.isin(['Critical','Near miss'])&df.year.between(2005,2022)&(df.industry!='00')&(df.industry!='')]
g=p.groupby(['industry','year','tier']).size().unstack(fill_value=0).reset_index()
g.columns.name=None
full=pd.MultiIndex.from_product([g.industry.unique(),range(2005,2023)],names=['industry','year']).to_frame(index=False)
g=full.merge(g,how='left').fillna(0).sort_values(['industry','year'])
g['crit_lead']=g.groupby('industry')['Critical'].shift(-1)
g['ln_nm']=np.log1p(g['Near miss']); g['ln_cr']=np.log1p(g['Critical'])
gg=g.dropna(subset=['crit_lead'])
gg=gg[gg.groupby('industry')['Critical'].transform('sum')>=20]
nb=smf.glm('crit_lead ~ ln_nm + ln_cr + C(year) + C(industry)',gg,family=sm.families.NegativeBinomial(alpha=0.2)).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(gg.industry)[0]})
R['panel']=dict(n=int(nb.nobs),industries=int(gg.industry.nunique()),beta_nm=nb.params['ln_nm'],ci=list(nb.conf_int().loc['ln_nm']),p=nb.pvalues['ln_nm'],beta_cr=nb.params['ln_cr'],p_cr=nb.pvalues['ln_cr'])
nb0=smf.glm('crit_lead ~ ln_cr + C(year) + C(industry)',gg,family=sm.families.NegativeBinomial(alpha=0.2)).fit()
nb1=smf.glm('crit_lead ~ ln_nm + ln_cr + C(year) + C(industry)',gg,family=sm.families.NegativeBinomial(alpha=0.2)).fit()
R['panel']['LR']=2*(nb1.llf-nb0.llf); R['panel']['LR_p']=stats.chi2.sf(2*(nb1.llf-nb0.llf),1)
# era table: share of near misses over time
et=pd.crosstab(m.era,m.tier,normalize='index'); R['era']=et.round(4).to_dict()
json.dump(R,open('results.json','w'),indent=1,default=str)
print(json.dumps(R,indent=1,default=str))
# ---------- validity kappa & definition sensitivity ----------
from sklearn.metrics import cohen_kappa_score
vv=df[df.E_impact_rated].copy()
c_wo=((vv.disclosure=='Yes')|has('avail',['Interruption','Destruction','Degradation','Obscuration'])[vv.index])
sev=vv.rating.isin(['Damaging','Painful','Catastrophic'])
R2={'kappa':cohen_kappa_score(c_wo,sev),'agree':float((c_wo==sev).mean()),'n':len(vv)}
# D2: exposure seen only by a benign finder (researcher / found documents) with no malicious action => near miss
benign_find=df.disc_var.fillna('').str.contains('Security researcher|Found documents')
malicious=df.actions.str.contains('hacking|malware|social|misuse|physical')
d2=df.tier.copy(); d2[(df.tier=='Critical')&benign_find&~malicious&~has('avail',['Interruption','Destruction','Degradation','Obscuration'])]='Near miss'
# D3: strict - only explicit VERIS 'Near miss' flag counts
d3=df.tier.copy(); d3[(df.tier=='Near miss')&(df.security_incident!='Near miss')]='Undetermined'
R2['defs']={'D1 crosswalk':df.tier.value_counts().to_dict(),'D2 benign-finder':d2.value_counts().to_dict(),'D3 explicit flag only':d3.value_counts().to_dict()}
df['tier_d2']=d2
sub=df[df.tier_d2.isin(['Critical','Near miss'])]
R2['chan_share_d2']=(pd.crosstab(sub.channel,sub.tier_d2,normalize='index')['Near miss']).round(4).to_dict()
df.to_pickle('vcdb_tier.pkl')
json.dump(R2,open('results2.json','w'),indent=1,default=str); print(json.dumps(R2,indent=1,default=str))
