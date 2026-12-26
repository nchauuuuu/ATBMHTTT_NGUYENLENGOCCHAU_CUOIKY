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
import pandas as pd
OUT={'cm':{}}
df=pd.read_pickle('vcdb_tier.pkl')
import pandas as pd
# NLP curves
df['nw']=df.summary.str.split().str.len(); d=df[df.nw>=5].copy(); d['deid']=d.summary.apply(deid)
skf=StratifiedKFold(5,shuffle=True,random_state=42)
tasks={'T1':(d.tier.isin(['Critical','Near miss']),lambda s:(s.tier=='Critical').astype(int)),'T2':(d.index==d.index,lambda s:s.E_vuln_human.astype(int)),'T3':(d.index==d.index,lambda s:s.E_vuln_tech.astype(int)),'T4':(d.index==d.index,lambda s:s.E_predisp.astype(int))}
tn={'T1':'T1 Hiện thực hóa','T2':'T2 Lỗi con người','T3':'T3 Lỗ hổng kỹ thuật','T4':'T4 Tiền đề'}
f1,ax1=plt.subplots(1,4,figsize=(6.6,2.1),sharey=True); f2,ax2=plt.subplots(1,4,figsize=(6.6,2.1),sharey=True)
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
ax.text(0,-0.9,'vùng tô: biên tương đương ±0.02',ha='center',fontsize=7,color=A); ax.set_ylim(-1.3,len(rows)-0.5); ax.set_title('(a) Chi phí ẩn danh hóa',loc='left',fontsize=8.5)
ax=axs[1]; lq=pd.DataFrame(ex['lengthq'])
ax.plot(range(5),lq.F1_raw,'-o',color=D,ms=4,lw=1.2,label='Gốc'); ax.plot(range(5),lq.F1_deid,'--s',color=A,ms=4,lw=1.2,label='Đã ẩn danh')
ax.set_xticks(range(5)); ax.set_xticklabels([f"{q}\n{w}" for q,w in zip(lq.q,lq.words)],fontsize=6.8); ax.set_ylim(0.65,0.85); ax.set_ylabel('macro-F1 (T1)',fontsize=8); ax.set_xlabel('Ngũ phân vị độ dài (số từ)',fontsize=8)
ax.legend(fontsize=7); ax.set_title('(b) Theo độ dài tường thuật',loc='left',fontsize=8.5); ax.tick_params(labelsize=7.5)
f.tight_layout(); f.savefig('fig/f15_deid_length.pdf'); plt.close(f)
