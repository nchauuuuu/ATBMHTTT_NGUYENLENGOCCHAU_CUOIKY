import json,glob,pandas as pd
rows=[]
for f in glob.glob('/root/VCDB/data/json/validated/*.json'):
    j=json.load(open(f))
    a=j.get('action',{}); act=j.get('actor',{}); at=j.get('attribute',{})
    conf=at.get('confidentiality',{}); avail=at.get('availability',{}); integ=at.get('integrity',{})
    imp=j.get('impact',{}); tl=j.get('timeline',{}); v=j.get('victim',{})
    dm=j.get('discovery_method',{})
    r=dict(id=j['incident_id'],summary=j.get('summary','') or '',
        security_incident=j.get('security_incident'),
        disclosure=conf.get('data_disclosure'),
        data_total=conf.get('data_total'), state='|'.join(conf.get('state',[])),
        data_var='|'.join(d.get('variety','') for d in conf.get('data',[])),
        avail='|'.join(avail.get('variety',[])), avail_dur=json.dumps(avail.get('duration',{})),
        integ='|'.join(integ.get('variety',[])),
        actions='|'.join(sorted(a.keys())),
        actors='|'.join(sorted(act.keys())),
        ext_var='|'.join(act.get('external',{}).get('variety',[])),
        int_var='|'.join(act.get('internal',{}).get('variety',[])),
        motive='|'.join(sum([act[k].get('motive',[]) for k in act],[])),
        hack_var='|'.join(a.get('hacking',{}).get('variety',[])),
        hack_vec='|'.join(a.get('hacking',{}).get('vector',[])),
        mal_var='|'.join(a.get('malware',{}).get('variety',[])),
        soc_var='|'.join(a.get('social',{}).get('variety',[])),
        soc_vec='|'.join(a.get('social',{}).get('vector',[])),
        err_var='|'.join(a.get('error',{}).get('variety',[])),
        err_vec='|'.join(a.get('error',{}).get('vector',[])),
        mis_var='|'.join(a.get('misuse',{}).get('variety',[])),
        phys_var='|'.join(a.get('physical',{}).get('variety',[])),
        assets='|'.join(x.get('variety','') for x in j.get('asset',{}).get('assets',[])),
        targeted=j.get('targeted'),
        disc='|'.join(dm.keys()), disc_var='|'.join(sum([dm[k].get('variety',[]) for k in dm if isinstance(dm[k],dict)],[])),
        rating=imp.get('overall_rating'), loss=imp.get('overall_amount'),
        year=tl.get('incident',{}).get('year'),
        disc_unit=tl.get('discovery',{}).get('unit'),
        industry=str(v.get('industry',''))[:2], emp=v.get('employee_count'),
        country='|'.join(v.get('country',[])) if isinstance(v.get('country'),list) else v.get('country'),
        notes=(j.get('control_failure') or '')+' '+(j.get('notes') or ''),
        dbir_year=j.get('plus',{}).get('dbir_year'))
    rows.append(r)
df=pd.DataFrame(rows); df.to_pickle('vcdb.pkl')
print(df.shape)
for c in ['security_incident','disclosure','rating','targeted','disc','emp']: print(df[c].value_counts(dropna=False).head(12),'\n')
print(df.year.describe()); print(df.summary.str.split().str.len().describe())
