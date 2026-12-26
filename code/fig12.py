import pandas as pd,numpy as np,statsmodels.formula.api as smf,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
exec(open('figs.py').read().split("df=pd.read_pickle")[0])
df=pd.read_pickle('vcdb_tier.pkl')
p=df[df.tier.isin(['Critical','Near miss'])&df.year.between(2005,2022)&~df.industry.isin(['00',''])]
g=p.groupby(['industry','year','tier']).size().unstack(fill_value=0).reset_index(); g.columns.name=None
full=pd.MultiIndex.from_product([g.industry.unique(),range(2005,2023)],names=['industry','year']).to_frame(index=False)
g=full.merge(g,how='left').fillna(0).sort_values(['industry','year'])
g['crit_lead']=g.groupby('industry')['Critical'].shift(-1); g['tot']=g['Near miss']+g['Critical']; g['ln_tot']=np.log1p(g.tot)
g['share']=np.where(g.tot>0,g['Near miss']/g.tot.replace(0,1),0); g['y']=np.log1p(g.crit_lead); g['ln_nm']=np.log1p(g['Near miss']); g['ln_cr']=np.log1p(g['Critical'])
gg=g.dropna(subset=['crit_lead']); gg=gg[gg.groupby('industry')['Critical'].transform('sum')>=20]
f,axs=plt.subplots(1,2,figsize=(6.6,2.8))
for ax,(xv,ctrl,lab,ttl) in zip(axs,[('ln_nm','ln_cr','ln(1 + số near miss năm t), phần dư','(a) Số lượng near miss | số nghiêm trọng'),('share','ln_tot','Tỷ lệ near miss năm t, phần dư','(b) Tỷ lệ near miss | tổng khối lượng')]):
    rx=smf.ols(f'{xv} ~ {ctrl} + C(year) + C(industry)',gg).fit().resid; ry=smf.ols(f'y ~ {ctrl} + C(year) + C(industry)',gg).fit().resid
    ax.scatter(rx,ry,s=9,color=G,edgecolor='#888',lw=0.3); b=np.polyfit(rx,ry,1); xs=np.linspace(rx.min(),rx.max(),10)
    r,pv=stats.pearsonr(rx,ry); ax.plot(xs,np.polyval(b,xs),color=A if xv=='ln_nm' else D,lw=1.4)
    ax.set_xlabel(lab,fontsize=7.5); ax.set_title(ttl,loc='left',fontsize=8.2); ax.tick_params(labelsize=7)
    ax.text(0.03,0.95,f'r riêng phần = {r:.2f}',transform=ax.transAxes,fontsize=7.5,va='top')
axs[0].set_ylabel('ln(1 + nghiêm trọng năm t+1),\nphần dư',fontsize=7.5)
f.tight_layout(); f.savefig('fig/f12_panel_partial.pdf'); plt.close(f)
