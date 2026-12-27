"""Independent, local reconstruction from outcome flags. Task means are weighted equally."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,stdev
import json,csv,math,hashlib
here=Path(__file__).resolve().parent
def read(p):
    return json.loads(p.read_bytes())
def readl(p):
    return [json.loads(line)for line in p.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
def dump(n,d):
    (here/n).write_text(json.dumps(d,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf8')
def table(n,rows):
    with (here/n).open('w',encoding='utf8',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def metrics(bits):
    assert len(bits)==200 and set(bits)<={'0','1'}
    mat={}
    i=0
    for s in range(6,10):
        for t in range(6,s+1):
            mat[s,t]=5*bits[i:i+20].count('1')
            i+=20
    col=[[mat[s,t]for s in range(t,10)]for t in range(6,10)]
    m=dict(FWT=mean(c[0]for c in col),NBT=mean(c[0]-mean(c[1:])for c in col[:-1]),
           AUC=mean(mean(c)for c in col),OldFinal=mean(c[-1]for c in col[:-1]),
           NewFinal=col[-1][-1],FinalAll=mean(c[-1]for c in col))
    return m,{f'p{s}_{t}':v for (s,t),v in mat.items()}
def compute():
    cases=readl(here/'cases.jsonl')
    stamp=cases.pop()
    assert len(cases)==stamp['cases']==33
    assert sum(len(c['bits']) for c in cases)==stamp['episodes']==6600
    assert len(set(c['eval_code']for c in cases))==1
    hist=read(here/'trace_comparison.json')
    bykey=defaultdict(list);data={};all_rows=[]
    def add(s,g,k,b):
        m,r=metrics(b)
        assert (s,g,k)not in data
        data[s,g,k]=m
        all_rows.append(dict(suite=s,group=g,seed=k,**m,**r))
        return m
    for case in cases:
        s,g,k=case['suite'],case['group'],case['seed']
        assert all(abs(x-case['metrics'][n])<1e-9 for n,x in add(s,g,k,case['bits']).items())
        bykey[s,k].append(case)
        if g=='RA_EX':
            tr=hist[f'{s}_{k}']
            assert tr['equal']['pairs'] and case['bits']==tr['repeat_bits']
            add(s,'CADL_archive',k,tr['historical_C_bits'])
    for (s,k),rows in bykey.items():
        assert len(rows)==(6 if s=='GOAL' else 5)
        for f in ['stage6','pretrain','schedule','pair']:
            assert len(set(a[f] for a in rows))==1
    summary=[];effects=[]
    groups=['Random','KCenter','RA','Random_EX','KCenter_EX','RA_EX','CADL_archive']
    for s in ['OBJECT','GOAL']:
        for g in groups:
            if (s,g,41) not in data:continue
            row=dict(suite=s,group=g)
            for metric in data[s,g,41]:
                x=[data[s,g,k][metric]for k in (41,42,43)]
                row[metric]=mean(x);row[metric+'_sd']=stdev(x)
            summary.append(row)
            print(s,g,','.join(f'{row[z]:.3f}/{row[z+"_sd"]:.3f}'for z in ('FWT','NBT','AUC','OldFinal','NewFinal','FinalAll')))
        for key,coeff in [('EX_at_Random',{'Random_EX':1,'Random':-1}),
                          ('EX_at_KCenter',{'KCenter_EX':1,'KCenter':-1}),
                          ('EX_at_RA',{'RA_EX':1,'RA':-1}),
                          ('interaction',{'RA_EX':1,'RA':-1,'Random_EX':-1,'Random':1}),
                          ('RA_EX_minus_Random',{'RA_EX':1,'Random':-1}),
                          ('repeat_minus_archive',{'RA_EX':1,'CADL_archive':-1})]:
            if any((s,z,41)not in data for z in coeff):continue
            ds=[sum(data[s,g,k]['AUC']*c for g,c in coeff.items())for k in (41,42,43)]
            effects.append(dict(suite=s,contrast=key,seed41=ds[0],seed42=ds[1],seed43=ds[2],mean=mean(ds),sd=stdev(ds)))
            print(s,key,*[round(x,4)for x in ds+[mean(ds)]])
    table('per_seed.csv',all_rows);table('summary.csv',summary);table('auc_contrasts.csv',effects)
    return cases
def verify_paper():
    manifest=read(here.parent/'20261117_stage_success_curves/SOURCE_MANIFEST.json')
    hist=read(here/'trace_comparison.json')
    runs=readl(here/'cases.jsonl')[:-1]
    for f,h in manifest.items():
        if not f.endswith('PRIMARY_C_COMPARISON.json'):continue
        src=here.parent.parent/f
        assert hashlib.sha256(src.read_bytes()).hexdigest()==h
        records=read(src)['paired_outcomes']
        suite='OBJECT' if 'object' in f else 'GOAL'
        for seed in (41,42,43):
            rr=sorted([r for r in records if int(r['seed'])==seed],key=lambda r:(r['stage'],r['task'],r['initial_index']))
            assert len(rr)==200
            bits=''.join(str(int(r['C_success']))for r in rr)
            assert hist[f'{suite}_{seed}']['historical_C_bits']==bits
            fields=['stage','task','initial_index','initial_sha256','noise_sha256','env_seed']
            sig=hashlib.sha256(json.dumps([[r[k] for k in fields] for r in rr],separators=(',',':')).encode()).hexdigest()
            assert all(c['pair']==sig for c in runs if c['suite']==suite and c['seed']==seed)
    print('Paired archive checks passed')

def verify_windows():
    rows=readl(here/'bindings.jsonl')
    assert len(rows)==24
    report=[]
    for case in sorted(set(x['case']for x in rows)):
        selected=[a for a in rows if a['case']==case]
        assert len(selected)==4
        for a in selected:
            t=a['stage']
            if case=='GOAL_41':
                p=here.parent/'20261022_align_object_extension_goal_conditional/final_GOAL_41_20261023_052225/current/ra_coreset/dataset_manifests'/f'task{t}.json'
                if t>6:
                    h=read(here.parent/'20261025_ccbp_v3_full/final_readonly_20261025_181226/light'/f'TEACHER_C_{t}.json')
                    assert h['manifest_sha256']==hashlib.sha256(p.read_bytes()).hexdigest()
                old=read(p)['rows']
            else:
                p=here.parent/'20261027_c_goal42_43_object41_42_43'/case/'PARENT_BINDING.json'
                old=read(p)['stages'][str(t)]['rows']
            def sig(x,keys):
                return hashlib.sha256(json.dumps([[r[k] for k in keys]for r in x],separators=(',',':')).encode()).hexdigest()
            assert sig(old,['task','sample','demo','u','bc_valid'])==a['stage_identity']
            current=[r for r in old if r['task']==t]
            assert sig(current,['sha256'])==a['old_files']
            assert (a['current_files']==a['old_files'])==(a['source_windows']==a['file_matches'])
        report.append(dict(case=case,identity_match_stages=4,**{k:sum(a[k] for a in selected)for k in ['source_windows','file_matches','valid_labels']}))
    table('window_check.csv',report)
    print(report)
if __name__=='__main__':
    compute()
    if (here.parent/'20261027_c_goal42_43_object41_42_43').is_dir():
        verify_windows()
        verify_paper()

