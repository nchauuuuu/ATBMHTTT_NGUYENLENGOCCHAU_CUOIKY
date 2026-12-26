import pandas as pd, numpy as np, re, json
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.pipeline import make_pipeline, make_union
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import f1_score, roc_auc_score, average_precision_score
from sklearn.dummy import DummyClassifier
df=pd.read_pickle('vcdb_tier.pkl')
df['nw']=df.summary.str.split().str.len()
d=df[(df.nw>=5)].copy()
MONTHS=r'(January|February|March|April|May|June|July|August|September|October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.?'
CAPS=r"[A-Z][\w&'\.-]*"
def deid(t):
    """Rule-based de-identification applied at receipt (placeholders are lower-case so later rules cannot re-match them)."""
    t=re.sub(r'https?://\S+|www\.\S+',' zurl ',t)
    t=re.sub(r'\S+@\S+',' zemail ',t)
    t=re.sub(MONTHS+r'\s+\d{1,2}(?:,?\s*\d{4})?|'+MONTHS+r'\s+\d{4}',' zdate ',t)
    t=re.sub(r'\$?\d[\d,\.]*',' znum ',t)
    # lexicon of names: capitalised tokens seen mid-sentence, plus acronyms
    lex=set(re.findall(r"(?<=[a-z,;:\)] )("+CAPS+")",t))|set(re.findall(r'\b[A-Z]{2,}\b',t))
    t=re.sub(r"(?<=[a-z,;:\)] )"+CAPS+r"(?:\s+(?:of|the|and|&)?\s*"+CAPS+")*",' zent ',t)
    t=re.sub(r'\b[A-Z]{2,}\b',' zent ',t)
    for n in sorted(lex,key=len,reverse=True):   # propagate: same name at sentence start
        if len(n)>2: t=re.sub(r'\b'+re.escape(n)+r'\b',' zent ',t)
    return re.sub(r'\s+',' ',t).strip()
d['deid']=d.summary.apply(deid)
# fraction of tokens altered
ch=np.mean([len(re.findall(r'\bz(?:ent|num|date|url|email)\b',x))/max(1,len(x.split())) for x in d.deid])
d['va']=d.summary.str.contains(r'\bVA\b|[Vv]eteran',regex=True)
print('VA share',d.va.mean())
tasks={
 'T1 materialized vs near miss':(d.tier.isin(['Critical','Near miss']), lambda s:(s.tier=='Critical').astype(int)),
 'T2 human-error latent factor':(d.index==d.index, lambda s:s.E_vuln_human.astype(int)),
 'T3 technical vulnerability':(d.index==d.index, lambda s:s.E_vuln_tech.astype(int)),
 'T4 predisposing condition (unencrypted / inadequate process)':(d.index==d.index, lambda s:s.E_predisp.astype(int)),
}
def model(kind):
    if kind=='majority': return DummyClassifier(strategy='prior')
    if kind=='word-LR': return make_pipeline(TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True),LogisticRegression(C=4,max_iter=3000,class_weight='balanced'))
    if kind=='char-SVM': return make_pipeline(TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=3,sublinear_tf=True),LinearSVC(C=0.5,class_weight='balanced'))
out=[]; skf=StratifiedKFold(5,shuffle=True,random_state=42)
for tn,(mask,lab) in tasks.items():
    s=d[mask]; y=lab(s).values
    for txt in ['summary','deid']:
        for k in ['majority','word-LR','char-SVM']:
            if k=='majority' and txt=='deid': continue
            m=model(k)
            if k=='char-SVM':
                sc=cross_val_predict(m,s[txt],y,cv=skf,method='decision_function'); pr=(sc>0).astype(int)
            else:
                sc=cross_val_predict(m,s[txt],y,cv=skf,method='predict_proba')[:,1]; pr=(sc>=0.5).astype(int) if k!='majority' else np.zeros_like(y)
            # bootstrap CI for macro-F1
            rng=np.random.default_rng(0); bs=[]
            for _ in range(300):
                i=rng.integers(0,len(y),len(y)); bs.append(f1_score(y[i],pr[i],average='macro'))
            out.append(dict(task=tn,text=txt,model=k,n=len(y),pos=float(y.mean()),macroF1=f1_score(y,pr,average='macro'),lo=np.percentile(bs,2.5),hi=np.percentile(bs,97.5),
                AUC=roc_auc_score(y,sc) if k!='majority' else 0.5,AP=average_precision_score(y,sc)))
            if k=='word-LR': s.loc[:,'score_'+txt]=sc
    if tn.startswith('T1'):
        T1=s.copy(); T1['y']=y
o=pd.DataFrame(out); o.to_csv('nlp_results.csv',index=False)
print(o.round(3).to_string())
print('token share altered by de-id',ch)
# temporal holdout T1
s=d[d.tier.isin(['Critical','Near miss'])&d.year.notna()]; y=(s.tier=='Critical').astype(int)
tr=s.year<=2015; te=s.year>=2016
res={}
for txt in ['summary','deid']:
    m=model('word-LR').fit(s[tr][txt],y[tr]); p=m.predict_proba(s[te][txt])[:,1]
    res[txt]=dict(ntr=int(tr.sum()),nte=int(te.sum()),F1=f1_score(y[te],(p>=.5),average='macro'),AUC=roc_auc_score(y[te],p))
print('temporal',res)
# narrative length effect: macro-F1 by length quintile (T1 raw, word-LR CV preds)
T1['q']=pd.qcut(T1.nw,5,labels=['Q1','Q2','Q3','Q4','Q5'])
lq=[]
for q,g in T1.groupby('q',observed=True):
    lq.append(dict(q=q,words=f"{int(g.nw.min())}-{int(g.nw.max())}",n=len(g),F1_raw=f1_score(g.y,g.score_summary>=.5,average='macro'),F1_deid=f1_score(g.y,g.score_deid>=.5,average='macro')))
print(pd.DataFrame(lq).round(3))
# top features T1
m=model('word-LR').fit(T1.summary,T1.y); v=m[0].get_feature_names_out(); c=m[1].coef_[0]
print('critical:',list(v[np.argsort(c)[-15:]][::-1])); print('nearmiss:',list(v[np.argsort(c)[:15]]))
json.dump(dict(temporal=res,lengthq=pd.DataFrame(lq).to_dict('records'),deid_share=ch,top_crit=list(v[np.argsort(c)[-15:]][::-1]),top_nm=list(v[np.argsort(c)[:15]])),open('nlp_extra.json','w'),indent=1,default=str)
print(d.summary.sample(3,random_state=1).tolist()); print(d.deid.sample(3,random_state=1).tolist())
# sensitivity: drop Veterans Affairs internal reports (a large single-source block)
s=d[d.tier.isin(['Critical','Near miss'])&~d.va]; y=(s.tier=='Critical').astype(int).values
sens={}
for txt in ['summary','deid']:
    p=cross_val_predict(model('word-LR'),s[txt],y,cv=skf,method='predict_proba')[:,1]
    sens[txt]=dict(n=len(y),F1=f1_score(y,p>=.5,average='macro'),AUC=roc_auc_score(y,p))
print('noVA',sens)
ex=json.load(open('nlp_extra.json')); ex['noVA']=sens; json.dump(ex,open('nlp_extra.json','w'),indent=1,default=str)
