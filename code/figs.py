import pandas as pd, numpy as np, json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.stats.proportion import proportion_confint
plt.rcParams.update({'pdf.fonttype':42,'ps.fonttype':42,'font.family':'DejaVu Sans','font.size':9,
 'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#555','axes.labelcolor':'#222',
 'xtick.color':'#333','ytick.color':'#333','axes.titlesize':10,'axes.titleweight':'bold','legend.frameon':False})
G='#B8B8B0'; A='#1F5FBF'; D='#555555'; R='#C0392B'
df=pd.read_pickle('vcdb_tier.pkl'); m=pd.read_pickle('model.pkl'); R1=json.load(open('results.json')); R2=json.load(open('results2.json'))
X={}
def save(f,name): f.tight_layout(); f.savefig(f'fig/{name}.pdf'); plt.close(f)
# F-desc1: incidents per year by tier
d=df[df.year.between(2000,2024)]
ct=pd.crosstab(d.year,d.tier).reindex(columns=['Critical','Near miss','Marginal','Undetermined'],fill_value=0)
f,ax=plt.subplots(figsize=(6.3,2.8))
b=np.zeros(len(ct)); lab={'Critical':'Nghiêm trọng (đã hiện thực hóa)','Near miss':'Suýt xảy ra (near miss)','Marginal':'Biên (marginal)','Undetermined':'Không xác định'}
for c,col in zip(ct.columns,[D,A,'#8FB3E8','#DDDDD8']):
    ax.bar(ct.index,ct[c],bottom=b,color=col,width=0.8,label=lab[c]); b+=ct[c].values
ax.set_ylabel('Số sự cố'); ax.set_xlabel('Năm xảy ra sự cố'); ax.legend(fontsize=7.5,ncol=2,loc='upper left')
save(f,'f02_incidents_per_year'); X['peak_year']=int(ct.sum(1).idxmax()); X['peak_n']=int(ct.sum(1).max())
# F-desc2: industry + action
ind_names={'62':'Y tế (62)','92':'Hành chính công (92)','61':'Giáo dục (61)','52':'Tài chính (52)','51':'Thông tin (51)','54':'Dịch vụ chuyên môn (54)','44':'Bán lẻ (44)','00':'Không rõ (00)','81':'Dịch vụ khác (81)','56':'Hỗ trợ hành chính (56)','72':'Lưu trú, ăn uống (72)','33':'Sản xuất (33)'}
iv=df.industry.value_counts().head(10)
acts=df.actions.str.split('|').explode().value_counts()
act_names={'hacking':'Tấn công (hacking)','error':'Lỗi (error)','misuse':'Lạm dụng nội bộ (misuse)','physical':'Vật lý (physical)','malware':'Mã độc (malware)','social':'Kỹ nghệ xã hội (social)','Unknown':'Không rõ','unknown':'Không rõ','environmental':'Môi trường'}
f,axs=plt.subplots(1,2,figsize=(6.5,2.9))
axs[0].barh([ind_names.get(i,i) for i in iv.index][::-1],iv.values[::-1],color=G); axs[0].set_xlabel('Số sự cố'); axs[0].set_title('(a) Ngành (NAICS 2 chữ số)',loc='left')
for y,v in enumerate(iv.values[::-1]): axs[0].text(v+20,y,f'{v:,}',va='center',fontsize=7)
av=acts.drop([a for a in acts.index if a=='' ],errors='ignore')
axs[1].barh([act_names.get(i,i) for i in av.index][::-1],av.values[::-1],color=G); axs[1].set_xlabel('Số sự cố (một sự cố có\nthể thuộc nhiều loại)'); axs[1].set_title('(b) Loại hành động VERIS',loc='left')
for y,v in enumerate(av.values[::-1]): axs[1].text(v+20,y,f'{v:,}',va='center',fontsize=7)
axs[0].set_xlim(0,iv.max()*1.22); axs[1].set_xlim(0,av.max()*1.22)
save(f,'f03_industry_action'); X['acts']=av.to_dict(); X['ind']=iv.to_dict()
# F-cov: coverage bar
cov=[('Sự kiện đe dọa (xác định được tầng)','E_event'),('Nguồn đe dọa (động cơ)','E_source'),('Tác động bất lợi (mọi bằng chứng)','E_impact'),('Tác nhân đe dọa','E_actor'),('Điều kiện tiền đề (gồm dữ liệu không mã hóa)','E_predisp'),('Lỗ hổng do con người/quy trình','E_vuln_human'),('Lỗ hổng kỹ thuật','E_vuln_tech'),('Tác động được chuyên gia xếp hạng','E_impact_rated'),('Điều kiện tiền đề cấp tổ chức','E_predisp_org')]
f,ax=plt.subplots(figsize=(6.3,3.0)); N=len(df)
for i,(nm,c) in enumerate(cov):
    v=df[c].mean()*100; hot=c in('E_impact_rated','E_predisp_org')
    ax.barh(len(cov)-1-i,v,color=A if hot else G,height=0.62); ax.text(v+1,len(cov)-1-i,f'{v:.1f}%  (n = {int(df[c].sum()):,})',va='center',fontsize=7.5,fontweight='bold' if hot else 'normal')
ax.set_yticks(range(len(cov))); ax.set_yticklabels([c[0] for c in cov][::-1]); ax.set_xlim(0,135); ax.set_xticks([0,25,50,75,100]); ax.set_xlabel('Tỷ lệ trong 10.047 sự cố (%)')
save(f,'f05_coverage')
# F-cov-era: heatmap entity x era
df['era']=pd.cut(df.year.fillna(2014),[0,2010,2015,2019,2100],labels=['≤2010','2011–15','2016–19','2020+'])
hm=df.groupby('era',observed=True)[[c for _,c in cov]].mean().T*100
f,ax=plt.subplots(figsize=(6.3,3.2)); im=ax.pcolormesh(np.arange(hm.shape[1]+1)-0.5,np.arange(hm.shape[0]+1)-0.5,hm.values,cmap='Blues',vmin=0,vmax=100,edgecolors='white',linewidth=0.6); ax.invert_yaxis()
ax.set_xticks(range(hm.shape[1])); ax.set_xticklabels([f'{c}\nn = {int(v):,}' for c,v in zip(hm.columns,df.era.value_counts().reindex(hm.columns).values)],fontsize=7.5); ax.set_yticks(range(len(cov))); ax.set_yticklabels([c[0] for c in cov])
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]): v=hm.values[i,j]; ax.text(j,i,f'{v:.1f}',ha='center',va='center',fontsize=7,color='white' if v>55 else '#222')
ax.spines[:].set_visible(False)
nera=df.era.value_counts().reindex(hm.columns); ax.set_xlabel('Giai đoạn xảy ra sự cố')
save(f,'f06_coverage_era'); X['cov_era']=hm.round(1).to_dict()
# F-2axis: materialisation x impact rating
v=df[df.E_impact_rated].copy()
v['mat']=np.where((v.disclosure=='Yes')|v.avail.fillna('').str.contains('Interruption|Destruction|Degradation|Obscuration'),'Xâm phạm đã xảy ra',np.where(v.disclosure=='Potentially','Phơi nhiễm (chưa xác nhận)','Không hiện thực hóa'))
order=['Insignificant','Distracting','Damaging','Painful','Catastrophic']; rown=['Không hiện thực hóa','Phơi nhiễm (chưa xác nhận)','Xâm phạm đã xảy ra']
t=pd.crosstab(v.mat,v.rating).reindex(index=rown,columns=order,fill_value=0)
f,ax=plt.subplots(figsize=(5.8,2.6)); im=ax.pcolormesh(np.arange(6)-0.5,np.arange(4)-0.5,t.values,cmap='Blues',edgecolors='white',linewidth=0.6); ax.invert_yaxis()
ax.set_xticks(range(5)); ax.set_xticklabels(['Không\nđáng kể','Gây\nxao nhãng','Gây\nthiệt hại','Nghiêm\ntrọng','Thảm\nkhốc'],fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels(rown)
for i in range(3):
    for j in range(5): ax.text(j,i,str(t.values[i,j]),ha='center',va='center',fontsize=8,color='white' if t.values[i,j]>60 else '#222')
ax.set_xlabel('Mức tác động do chuyên gia VERIS xếp hạng (n = 237)'); ax.spines[:].set_visible(False)
save(f,'f07_two_axis'); X['twoaxis']=t.to_dict()
# F-channel D1 vs D2 dumbbell
sub=df[df.tier.isin(['Critical','Near miss'])&(df.channel!='Unknown')]; sub2=df[df.tier_d2.isin(['Critical','Near miss'])&(df.channel!='Unknown')]
chn={'Employee report (ch.1)':'Nhân viên báo cáo (kênh 1)','Internal security function (ch.1)':'Bộ phận an ninh nội bộ (kênh 1)','Other external party (ch.2)':'Khách hàng, đối tác, bên thứ ba (kênh 2)','Higher-level notification (ch.6)':'Cơ quan chức năng, CSIRT báo (kênh 6)','Attacker disclosure':'Kẻ tấn công tự công bố (ngoài IRS)','External researcher (ch.2/5)':'Nhà nghiên cứu bảo mật (kênh 2/5)'}
rows=[]
for c in chn:
    s1=sub[sub.channel==c]; k=(s1.tier=='Near miss').sum(); n=len(s1); lo,hi=proportion_confint(k,n,method='wilson')
    s2=sub2[sub2.channel==c]; k2=(s2.tier_d2=='Near miss').sum(); n2=len(s2); lo2,hi2=proportion_confint(k2,n2,method='wilson')
    rows.append((c,n,k/n,lo,hi,n2,k2/n2,lo2,hi2))
rows.sort(key=lambda r:-r[2])
f,ax=plt.subplots(figsize=(6.4,3.4))
for i,r in enumerate(rows):
    y=len(rows)-1-i; hot=r[0].startswith('Employee')
    ax.plot([r[3]*100,r[4]*100],[y+0.12,y+0.12],color=A if hot else D,lw=1.6); ax.plot(r[2]*100,y+0.12,'o',color=A if hot else D,ms=5)
    ax.plot([r[7]*100,r[8]*100],[y-0.12,y-0.12],color='#999',lw=1.2); ax.plot(r[6]*100,y-0.12,'s',mfc='white',mec='#777',ms=4.5)
    ax.text(103,y,f'D1 {r[2]*100:.0f}%  |  D2 {r[6]*100:.0f}%',va='center',fontsize=7.5)
overall=sum(r[1]*r[2] for r in rows)/sum(r[1] for r in rows)*100
ax.axvline(overall,ls='--',color='#888',lw=0.8); ax.text(overall+1,len(rows)-0.45,f'chung (D1) {overall:.1f}%',fontsize=7,color='#555')
ax.set_yticks(range(len(rows))); ax.set_yticklabels([f"{chn[r[0]]}\nn = {r[1]:,}" for r in rows][::-1],fontsize=7.5)
ax.set_xlim(0,135); ax.set_xticks([0,20,40,60,80,100]); ax.set_xlabel('Tỷ lệ near miss (%), khoảng tin cậy Wilson 95%')
ax.plot([],[],'o',color=D,label='Định nghĩa D1 (phơi nhiễm chưa xác nhận)'); ax.plot([],[],'s',mfc='white',mec='#777',label='Định nghĩa D2 (+ người phát hiện thiện chí)'); ax.legend(fontsize=7,loc='upper center',bbox_to_anchor=(0.4,-0.2),ncol=1)
save(f,'f08_channel'); X['channel_rows']=rows; X['overall_nm']=overall
# F-era line: near-miss share by year
e=df[df.tier.isin(['Critical','Near miss'])&df.year.between(2004,2024)]
g=e.groupby('year').apply(lambda s:pd.Series({'n':len(s),'k':(s.tier=='Near miss').sum()}))
g=g[g.n>=50]
lo,hi=proportion_confint(g.k,g.n,method='wilson')
f,ax=plt.subplots(figsize=(6.3,2.6))
ax.fill_between(g.index,lo*100,hi*100,color=A,alpha=0.15,lw=0); ax.plot(g.index,g.k/g.n*100,color=A,marker='o',ms=3,lw=1.4)
for yr,ev in [(2016,'GDPR được thông qua'),(2018,'GDPR có hiệu lực')]:
    ax.axvline(yr,color='#999',ls=':',lw=0.8); ax.text(yr+0.15,55,ev,fontsize=7,color='#555',rotation=90,va='top')
ax.set_ylabel('Tỷ lệ near miss (%)'); ax.set_xlabel('Năm xảy ra sự cố (chỉ các năm có ≥ 50 sự cố)'); ax.set_ylim(0,60); ax.set_xticks(list(g.index)); ax.tick_params(axis='x',rotation=60,labelsize=7.5)
ax2=ax.twinx(); ax2.bar(g.index,g.n,color=G,alpha=0.45,width=0.7,zorder=0); ax2.set_ylabel('Số sự cố (cột xám)',color='#777'); ax2.spines['right'].set_visible(True); ax.set_zorder(ax2.get_zorder()+1); ax.patch.set_visible(False)
save(f,'f09_nearmiss_year'); X['year_share']={int(k):[int(a),int(b)] for k,a,b in zip(g.index,g.n,g.k)}
# F-escalation rates per pattern
pn={'phish_targeted':'Lừa đảo có chủ đích (spear phishing)','phish_opport':'Lừa đảo đại trà','ransom':'Mã độc tống tiền','exploit':'Khai thác lỗ hổng kỹ thuật','stolen_creds':'Dùng thông tin đăng nhập bị đánh cắp','misconfig':'Cấu hình sai','misdeliv':'Gửi nhầm','publish':'Công bố nhầm','loss_theft':'Mất, trộm thiết bị','misuse':'Lạm dụng nội bộ'}
pats=sorted(R1['patterns'],key=lambda p:p['p'])
f,ax=plt.subplots(figsize=(6.3,3.0))
for i,p in enumerate(pats):
    hot=p['pattern'].startswith('phish'); c=A if hot else D
    ax.plot([p['lo']*100,p['hi']*100],[i,i],color=c,lw=1.6); ax.plot(p['p']*100,i,'o',color=c,ms=5)
    ax.text(101,i,f"{p['p']*100:.0f}%  ({p['crit']:,}/{p['n']:,})",va='center',fontsize=7.5,fontweight='bold' if hot else 'normal')
ax.set_yticks(range(len(pats))); ax.set_yticklabels([pn[p['pattern']] for p in pats]); ax.set_xlim(30,125); ax.set_xticks([40,60,80,100])
ax.set_xlabel('Tỷ lệ hiện thực hóa thành xâm phạm (%), Wilson 95%')
save(f,'f10_escalation_rates')
# F-forest
L=R1['logit']; keys=['ransom','misuse','misdeliv','phish_opport','exploit','stolen_creds','unencrypted','phish_targeted','publish','misconfig','loss_theft']
kn=dict(pn,unencrypted='Dữ liệu không mã hóa')
f,ax=plt.subplots(figsize=(6.3,3.3))
for i,k in enumerate(keys):
    y=len(keys)-1-i; o=L[k]; hot=k.startswith('phish'); c=A if hot else D
    ax.plot([o['lo'],o['hi']],[y,y],color=c,lw=1.6); ax.plot(o['OR'],y,'s',color=c,ms=5)
    ax.text(27,y,f"{o['OR']:.2f} ({o['lo']:.2f}–{o['hi']:.2f})",va='center',fontsize=7.5,fontweight='bold' if hot else 'normal')
ax.axvline(1,color='#333',lw=0.9); ax.set_xscale('log'); ax.set_xlim(0.1,20); ax.set_xticks([0.1,0.2,0.5,1,2,5,10,20]); ax.set_xticklabels(['0.1','0.2','0.5','1','2','5','10','20'])
ax.set_yticks(range(len(keys))); ax.set_yticklabels([kn[k] for k in keys][::-1]); ax.set_xlabel('Tỷ số chênh hiệu chỉnh (thang log), KTC 95%')
ax.text(0.95,-1.25,'← giữ là near miss',ha='right',fontsize=7,color='#555'); ax.text(1.05,-1.25,'dễ hiện thực hóa hơn →',fontsize=7,color='#555'); ax.set_ylim(-1.6,len(keys)-0.4)
f.subplots_adjust(right=0.75); f.savefig('fig/f11_forest.pdf',bbox_inches='tight'); plt.close(f)
json.dump(X,open('figs_extra.json','w'),default=str,indent=1)
print(json.dumps({k:X[k] for k in ['peak_year','peak_n','overall_nm']},default=str)); print(X['year_share'])
