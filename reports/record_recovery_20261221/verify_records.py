"""Recheck existing records at a pinned Git revision. No environment or model required."""
from pathlib import Path
from collections import Counter
import json, hashlib, os, subprocess, statistics

ROOT=Path(__file__).resolve().parents[2]
if (ROOT/'publish_mlr_branch').is_dir():
    ROOT=ROOT/'publish_mlr_branch'
REV='a65e7dfacb9d9e8f46442308cd286b6368763d87'
def fetch(name):
    return subprocess.check_output(['git','-C',str(ROOT),'show',REV+':reports/'+name],env=dict(os.environ,GIT_NO_LAZY_FETCH='1'))
def load(name):
    return json.loads(fetch(name))
def check(rows,checkpoints):
    assert len(rows)==200
    assert {(r['stage'],r['task'],r['initial_index']) for r in rows}=={
        (s,t,i) for s in range(6,10) for t in range(6,s+1) for i in range(20)}
    assert all(r['cp_sha256']==checkpoints[str(r['stage'])]['sha256'] for r in rows)
    assert all(type(r['success'])==bool for r in rows)
    return {f'{s}_{t}':sum(5*r['success'] for r in rows if (r['stage'],r['task'])==(s,t))
            for s in range(6,10) for t in range(6,s+1)}
def verify():
    markers={}
    report={}
    ab='ablation_common_eval_20261111/'
    table=load(ab+'FINAL_RESULTS.json')['cases']
    for suite,dt,stamp in [('goal','20261029','20261030_111546'),('object','20261028','20261029_201235')]:
        prefix=f'support_gate_full_s_{suite}_{dt}/'
        manifest=load(prefix+'PUBLICATION_MANIFEST.json')
        n=0
        for key,meta in manifest.items():
            if key.startswith(('seed41/','seed42/','seed43/')):
                assert hashlib.sha256(fetch(prefix+key)).hexdigest()==meta['sha256'],key
                n+=1
        auc=[]
        for seed in [41,42,43]:
            key=f'{suite.upper()}_S_latest_{seed}'
            base=prefix+f'final_readonly_{stamp}/light/seed{seed}/'
            cp={str(t):load(base+f'STAGE_S_{t}.json') for t in range(6,10)}
            mat=check(load(base+'OUTCOMES.json'),cp)
            assert mat==table[key]['matrix_percent']
            auc.append(statistics.mean(statistics.mean(mat[f'{s}_{t}'] for s in range(t,10)) for t in range(6,10)))
            for t in range(6,10):
                mem=load(base+f'MEMORY_S_{t}.json')
                assert mem['source_sha256']==cp[str(t)]['sha256']
                assert len(load(base+f'COLLECTION_OUTCOMES_S_{t}.json'))==10
                markers[key+f'/stage{t}']=cp[str(t)]['sha256']
                markers[key+f'/cache{t}']=mem['cache_sha256']
        report[suite]={'entry_files_checked':n,'episodes':600,'collection_records':120,'auc_mean':round(statistics.mean(auc),4)}
    rev='reverse_order_main_protocol_20261110/'
    for name,data in [('reverse',load(rev+'final_readonly_20261112_155150/EVIDENCE.json')),
                      ('common',load(ab+'request_final_20261112_191710/EVIDENCE.json'))]:
        assert len(data['cpu'])==12
        for key,v in data['cpu'].items():
            rows=data['cases'][key]['OUTCOMES'] if name=='common' else json.loads(data['light'][key+'/OUTCOMES.json']['text'])
            mat=check(rows,v['checkpoints'])
            if name=='common':assert mat==table[key]['matrix_percent']
            for t,c in v['checkpoints'].items():
                markers[f'{name}/{key}/stage{t}']=c['sha256']
        report[name]={'episodes':2400,'stage_bindings':48}
    pair='matched_history_source_20261112/'
    cases=load(pair+'FINAL_READONLY_20261114_111624_727956.json')['remote']['cases']
    assert len(cases)==6 and sum(c['formal_episodes'] for c in cases.values())==960
    for key,v in cases.items():
        for method in ['E','S']:
            markers[f'matched/{key}/{method}/stage9']=v['training'][method]['checkpoint_sha256']
    results=load(pair+'object_replay_20261114/OBJECT_REPLAY_FINAL_AUDIT_20261114_121251_217247.json')['remote']['results']
    assert len(results)==3
    for key,row in results.items():
        assert cases[key]['counts']==row['counts']
        assert row['success_matches']==row['action_matches']==row['step_matches']==row['episodes']==160
    report['paired']={'summary_episodes':960,'object_repeat_summary_episodes':480}
    return report,markers

if __name__=='__main__':
    assert __debug__
    print(json.dumps(verify()[0],indent=2))