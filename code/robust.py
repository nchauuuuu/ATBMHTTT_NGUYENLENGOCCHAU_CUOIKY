import pandas as pd, numpy as np, json, re, matplotlib
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.dummy import DummyClassifier
matplotlib.use('Agg'); import matplotlib.pyplot as plt
import statsmodels.formula.api as smf, statsmodels.api as sm
from scipy import stats
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_curve, precision_recall_curve, f1_score, roc_auc_score, confusion_matrix, average_precision_score
exec(open('figs.py').read().split("df=pd.read_pickle")[0])  # rc + colours
src=open('nlp.py').read(); exec(src[src.index('MONTHS='):src.index("d['deid']")]); exec(src[src.index('def model'):src.index('out=[]')])
OUT={}
df=pd.read_pickle('vcdb_tier.pkl'); m=pd.read_pickle('model.pkl')
base='phish_targeted + phish_opport + ransom + exploit + stolen_creds + misconfig + misdeliv + publish + loss_theft + misuse + unencrypted + C(ind) + C(size)'
def fit(dd,f):
    r=smf.logit(f,dd).fit(disp=0,cov_type='HC1'); o={k:(float(np.exp(r.params[k])),float(np.exp(r.conf_int().loc[k,0])),float(np.exp(r.conf_int().loc[k,1]))) for k in ['phish_targeted','phish_opport','ransom','exploit','loss_theft','misuse']}
    o['n']=int(r.nobs); o['wald_p']=float(r.wald_test('phish_targeted - phish_opport = 0',scalar=True).pvalue); o['auc']=float(roc_auc_score(dd.y,r.predict(dd))); return o
OUT['logit_main']=fit(m,'y ~ '+base+' + C(era)')
mm=m.copy(); mm['yr']=mm.year.fillna(2014).clip(2005,2023).astype(int)
OUT['logit_yearFE']=fit(mm,'y ~ '+base+' + C(yr)')
d2=df.loc[m.index]; m2=m.copy(); m2['y']=(d2.tier_d2=='Critical').astype(int)
OUT['logit_D2']=fit(m2,'y ~ '+base+' + C(era)')
OUT['logit_post2010']=fit(m[m.year>2010],'y ~ '+base+' + C(era)')
# panel variants
p=df[df.tier.isin(['Critical','Near miss'])&df.year.between(2005,2022)&~df.industry.isin(['00',''])]
g=p.groupby(['industry','year','tier']).size().unstack(fill_value=0).reset_index(); g.columns.name=None
full=pd.MultiIndex.from_product([g.industry.unique(),range(2005,2023)],names=['industry','year']).to_frame(index=False)
g=full.merge(g,how='left').fillna(0).sort_values(['industry','year'])
g['crit_lead']=g.groupby('industry')['Critical'].shift(-1); g['nm_lag']=g.groupby('industry')['Near miss'].shift(1)
g['ln_nm']=np.log1p(g['Near miss']); g['ln_cr']=np.log1p(g['Critical']); g['ln_nm_lag']=np.log1p(g['nm_lag'])
gg=g.dropna(subset=['crit_lead']); gg=gg[gg.groupby('industry')['Critical'].transform('sum')>=20]
cl={'groups':pd.factorize(gg.industry)[0]}
pv={}
for name,fam,f,dat in [('NB α=0,2',sm.families.NegativeBinomial(alpha=0.2),'crit_lead ~ ln_nm + ln_cr + C(year) + C(industry)',gg),
                       ('NB α=1,0',sm.families.NegativeBinomial(alpha=1.0),'crit_lead ~ ln_nm + ln_cr + C(year) + C(industry)',gg),
                       ('Poisson FE',sm.families.Poisson(),'crit_lead ~ ln_nm + ln_cr + C(year) + C(industry)',gg),
                       ('NB α=0,2, thêm trễ 1 năm',sm.families.NegativeBinomial(alpha=0.2),'crit_lead ~ ln_nm + ln_nm_lag + ln_cr + C(year) + C(industry)',gg.dropna(subset=['ln_nm_lag']))]:
    c2={'groups':pd.factorize(dat.industry)[0]}
    r=smf.glm(f,dat,family=fam).fit(cov_type='cluster',cov_kwds=c2)
    pv[name]=dict(n=int(r.nobs),b=float(r.params['ln_nm']),lo=float(r.conf_int().loc['ln_nm',0]),hi=float(r.conf_int().loc['ln_nm',1]),p=float(r.pvalues['ln_nm']))
OUT['panel']=pv
# alpha by ML
nbml=smf.negativebinomial('crit_lead ~ ln_nm + ln_cr + C(year) + C(industry)',gg).fit(disp=0,maxiter=200)
OUT['panel_nbml']=dict(alpha=float(nbml.params['alpha']),b=float(nbml.params['ln_nm']),p=float(nbml.pvalues['ln_nm']))
# NLP curves
df['nw']=df.summary.str.split().str.len(); d=df[df.nw>=5].copy(); d['deid']=d.summary.apply(deid)
skf=StratifiedKFold(5,shuffle=True,random_state=42)
tasks={'T1':(d.tier.isin(['Critical','Near miss']),lambda s:(s.tier=='Critical').astype(int)),'T2':(d.index==d.index,lambda s:s.E_vuln_human.astype(int)),'T3':(d.index==d.index,lambda s:s.E_vuln_tech.astype(int)),'T4':(d.index==d.index,lambda s:s.E_predisp.astype(int))}
tn={'T1':'T1 Hiện thực hóa vs near miss','T2':'T2 Lỗ hổng do con người','T3':'T3 Lỗ hổng kỹ thuật','T4':'T4 Điều kiện tiền đề'}
f1,ax1=plt.subplots(1,4,figsize=(6.6,2.0),sharey=True); f2,ax2=plt.subplots(1,4,figsize=(6.6,2.0),sharey=True)
OUT['cm']={}; sweep={}
for j,(t,(mask,lab)) in enumerate(tasks.items()):
    s=d[mask]; y=lab(s).values
    for txt,col,ls in [('summary',D,'-'),('deid',A,'--')]:
        pr=cross_val_predict(model('word-LR'),s[txt],y,cv=skf,method='predict_proba')[:,1]
        fpr,tpr,_=roc_curve(y,pr); ax1[j].plot(fpr,tpr,color=col,ls=ls,lw=1.2,label='Gốc' if txt=='summary' else 'Đã ẩn danh')
        pp,rr,_=precision_recall_curve(y,pr); ax2[j].plot(rr,pp,color=col,ls=ls,lw=1.2,label='Gốc' if txt=='summary' else 'Đã ẩn danh')
        if t=='T1': OUT['cm'][txt]=confusion_matrix(y,pr>=.5).tolist()
    ax1[j].plot([0,1],[0,1],color='#bbb',lw=0.7); ax2[j].axhline(y.mean(),color='#bbb',lw=0.7)
    ax1[j].set_title(tn[t],fontsize=7.5,loc='left'); ax2[j].set_title(tn[t],fontsize=7.5,loc='left')
    ax1[j].set_xlabel('Tỷ lệ dương tính giả',fontsize=7.5); ax2[j].set_xlabel('Độ phủ (recall)',fontsize=7.5)
    for a in (ax1[j],ax2[j]): a.tick_params(labelsize=7)
ax1[0].set_ylabel('Tỷ lệ dương tính thật',fontsize=7.5); ax2[0].set_ylabel('Độ chính xác (precision)',fontsize=7.5); ax1[0].legend(fontsize=6.5,loc='lower right'); ax2[0].legend(fontsize=6.5,loc='lower left')
f1.tight_layout(); f1.savefig('fig/f13_roc.pdf'); f2.tight_layout(); f2.savefig('fig/f14_pr.pdf'); plt.close('all')
# hyper-parameter sweep T1
s=d[tasks['T1'][0]]; y=(s.tier=='Critical').astype(int).values
from sklearn.pipeline import make_pipeline; from sklearn.feature_extraction.text import TfidfVectorizer; from sklearn.linear_model import LogisticRegression
for Cv in [0.25,1,4,16]:
    for txt in ['summary','deid']:
        mdl=make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),LogisticRegression(C=Cv,max_iter=3000,class_weight='balanced'))
        pr=cross_val_predict(mdl,s[txt],y,cv=skf,method='predict_proba')[:,1]; sweep[f"{Cv}|{txt}"]=(f1_score(y,pr>=.5,average='macro'),roc_auc_score(y,pr))
OUT['sweep']=sweep
# Delta F1 figure + length quintile
o=pd.read_csv('nlp_results.csv'); ex=json.load(open('nlp_extra.json'))
f,axs=plt.subplots(1,2,figsize=(6.6,2.5),gridspec_kw={'width_ratios':[1.25,1]})
ax=axs[0]; rows=[]
for t in ['T1','T2','T3','T4']:
    for mdl,mk in [('word-LR','o'),('char-SVM','s')]:
        a=o[(o.task.str.startswith(t))&(o.model==mdl)&(o.text=='summary')].macroF1.iloc[0]; b=o[(o.task.str.startswith(t))&(o.model==mdl)&(o.text=='deid')].macroF1.iloc[0]; rows.append((t,mdl,mk,b-a))
ax.axvspan(-0.02,0.02,color=A,alpha=0.08,lw=0); ax.axvline(0,color='#333',lw=0.8)
for i,(t,mdl,mk,dlt) in enumerate(rows): ax.plot(dlt,len(rows)-1-i,mk,color=A if mdl=='word-LR' else D,ms=5)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f'{t} · {mdl}' for t,mdl,_,_ in rows][::-1],fontsize=7.5); ax.set_xlim(-0.03,0.03)
ax.set_xticks([-0.02,-0.01,0,0.01,0.02]); ax.set_xticklabels(['−0.02','−0.01','0','0.01','0.02'],fontsize=7.5); ax.set_xlabel('Δ macro-F1 (ẩn danh − gốc)',fontsize=8)
ax.text(0,len(rows)-0.3,'biên tương đương ±0.02',ha='center',fontsize=7,color=A); ax.set_title('(a) Chi phí ẩn danh hóa',loc='left',fontsize=8.5)
ax=axs[1]; lq=pd.DataFrame(ex['lengthq'])
ax.plot(range(5),lq.F1_raw,'-o',color=D,ms=4,lw=1.2,label='Gốc'); ax.plot(range(5),lq.F1_deid,'--s',color=A,ms=4,lw=1.2,label='Đã ẩn danh')
ax.set_xticks(range(5)); ax.set_xticklabels([f"{q}\n{w}" for q,w in zip(lq.q,lq.words)],fontsize=6.8); ax.set_ylim(0.65,0.85); ax.set_ylabel('macro-F1 (T1)',fontsize=8); ax.set_xlabel('Ngũ phân vị độ dài (số từ)',fontsize=8)
ax.legend(fontsize=7); ax.set_title('(b) Theo độ dài tường thuật',loc='left',fontsize=8.5); ax.tick_params(labelsize=7.5)
f.tight_layout(); f.savefig('fig/f15_deid_length.pdf'); plt.close(f)
# panel partial-residual scatter
r0=smf.ols('ln_nm ~ ln_cr + C(year) + C(industry)',gg).fit(); r1=smf.ols('np.log1p(crit_lead) ~ ln_cr + C(year) + C(industry)',gg).fit()
f,ax=plt.subplots(figsize=(4.4,2.8)); ax.scatter(r0.resid,r1.resid,s=10,color=G,edgecolor='#888',lw=0.3)
b=np.polyfit(r0.resid,r1.resid,1); xs=np.linspace(r0.resid.min(),r0.resid.max(),10); ax.plot(xs,np.polyval(b,xs),color=A,lw=1.4)
rho,pp=stats.pearsonr(r0.resid,r1.resid); OUT['partial_r']=(float(rho),float(pp))
ax.set_xlabel('ln(1 + near miss năm t), phần dư',fontsize=8); ax.set_ylabel('ln(1 + nghiêm trọng năm t+1),\nphần dư',fontsize=8)
ax.text(0.02,0.95,f'r riêng phần = {rho:.2f} (p = {pp:.2f}); n = {len(gg)} ngành-năm'.replace('.',','),transform=ax.transAxes,fontsize=7.5,va='top')
f.tight_layout(); f.savefig('fig/f12_panel_partial.pdf'); plt.close(f)
json.dump(OUT,open('robust.json','w'),indent=1,default=str); print(json.dumps(OUT,indent=1,default=str))
