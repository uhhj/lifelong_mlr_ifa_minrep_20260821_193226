"""Reconcile saved outcome and epoch records in the original execution workspace."""
from pathlib import Path as P
import hashlib, json, statistics as st
root=P(__file__).resolve().parents[1]
a=root/'20261109_mlr_ifa_align_baseline'
b=root/'20261110_s_stripped_mlr_ifa_align'
c=root/'20261111_ablation_common_eval'
g=root/'20261022_align_object_extension_goal_conditional/gate1_20261022_223846'
files={}
def J(f):
    raw=f.read_bytes()
    files[f.relative_to(root).as_posix()]=hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode('utf-8-sig'))
A=J(next(a.glob('engineering_cached*/final_read*/EVIDENCE.json')))
B=J(next(b.glob('final_read*/EVIDENCE.json')))
C=J(next(c.glob('request_final*/EVIDENCE.json')))
la=lambda k:json.loads(A['light'][k]['text'])
lb=lambda k:json.loads(B['light'][k]['text'])
src=J(a/'BASELINE_BINDING.json')['cases']
hist=J(a/'FULL_RESULTS.json')['rows']
seeds=(41,42,43)
def scores(m):
    return [st.mean(m[f'{s}_{t}'] for s in range(t,10)) for t in range(6,10)]
def matrix(rows):
    assert len(rows)==200
    cells={}
    for r in rows:
        k=str(r['stage'])+'_'+str(r['task'])
        cells.setdefault(k,[]).append(int(r['success']))
    assert len(cells)==10 and all(len(v)==20 for v in cells.values())
    return {k:5*sum(v) for k,v in cells.items()}
def compare_epochs(x,y):
    assert len(x)==len(y)==400
    assert all(all(r[m]==s[m] for m in ('lr_first','lr_after','steps','batches','epoch')) and r['task']==s['stage'] for r,s in zip(x,y))
    d=[r['loss']-s['totals']['loss']/s['batches'] for r,s in zip(x,y)]
    return dict(equal_epochs=d.count(0.),first_epoch_delta=d[0],last_epoch_delta=d[-1])
out={}
for suite in ['OBJECT','GOAL']:
    demos={}
    data={}
    for seed in seeds:
        k=f'{suite}_{seed}'
        v=f'{suite}_ALIGN_{seed}'
        w=f'{suite}_MLR_{seed}'
        r=la(k+'/INITIALIZATION_AUDIT.json')
        f=lb(v+'/INITIAL_A.json')
        assert r['device']==f['hardware']['device'] and r['torch']==f['hardware']['torch_version'] and r['cuda']==f['hardware']['cuda_version']
        spec=J(a/'cases'/k/'INPUT.json')
        assert spec['labels']==J(b/'cases'/v/'INPUT.json')['labels']
        gate=J(g/(k+'.json'))
        assert gate['status']=='PASS'
        e=lb(v+'/EPOCHS_A.json')
        for t,x in gate['tasks'].items():
            assert all(x[q]==spec['labels'][t][q] for q in ('binding_sha256','hdf5_sha256'))
            for d,y in x['alignment'].items():
                assert y['post_observation_alignment_exact']
                demos[x['hdf5_sha256'],d]=y['length']-1
            assert len(x['labels_metadata'])==x['valid_bc_labels']
            assert all(z['next_action_index']==z['max_input_observation_index']+1 for z in x['labels_metadata'])
            p='manifests/task'+t+'.json'
            assert J(a/'cases'/k/p)['rows']==J(b/'cases'/v/p)['rows']==J(b/'cases'/w/p)['rows']
            assert la(k+'/SAMPLER_'+t+'.json')['indices_sha256']==e[(int(t)-5)*100-1]['sampler_sha256']
        old=root.parent/src[k]['parent_light_root']/'random'
        for field in ('tensors','rng'):
            assert la(k+'/random/INITIAL_STATE.json')[field]==f[field]==J(old/'INITIAL_STATE.json')[field]==lb(w+'/INITIAL_A.json')[field]
        align=compare_epochs(la(k+'/random/epochs.json'),e)
        assert align['equal_epochs']==400
        pure=compare_epochs(J(old/'epochs.json'),lb(w+'/EPOCHS_A.json'))
        ar=[json.loads(line) for s in range(6,10) for t in range(6,s+1) for line in A['light'][k+f'/random/evaluation/trials_stage{s}_task{t}.jsonl']['text'].splitlines()]
        br=lb(v+'/OUTCOMES.json')
        bp=lb(w+'/OUTCOMES.json')
        cr=C['cases'][f'{suite}_MLR_IFA_{seed}']['OUTCOMES']
        models=J(old/'TRAINING_COMPLETE.json')['checkpoints']
        assert len(ar)==len(br)==len(bp)==len(cr)==200
        for i,j,l,h in zip(ar,br,bp,cr):
            assert i['initial_state_sha256']==j['initial_sha256'] and i['initial_file_sha256']==j['initial_file_sha256']
            assert (i['stage'],i['task'],i['initial_state_index'])==(j['stage'],j['task'],j['initial_index'])
            assert all(j[z]==l[z]==h[z] for z in ('stage','task','initial_index','initial_sha256','noise_sha256','env_seed'))
            assert h['cp_sha256'] in models.values()
        mats={x['method']:x['matrix'] for x in hist if x['suite']==suite and x['seed']==seed and x['method'].startswith('MLR_IFA')}
        assert matrix(ar)==mats['MLR_IFA_ALIGN']
        mats.update(old_reeval=matrix(cr),B_MLR=matrix(bp),B_ALIGN=matrix(br))
        data[seed]=dict(legacy_gpu=r['baseline_gpu'],aligned_gpu=r['device'],align=align,pure=pure,
           old_reeval_vs_B_MLR_matches={z:sum(i[z]==j[z] for i,j in zip(cr,bp)) for z in ('action_stream_sha256','success')},
           matrices=mats,auc={name:st.mean(scores(m)) for name,m in mats.items()})
    stats={}
    for key in mats:
        vals=[data[s]['auc'][key] for s in seeds]
        stats[key]=dict(mean=st.mean(vals),sample_sd=st.stdev(vals))
    task_diff=[st.mean(scores(x['matrices']['MLR_IFA_ALIGN'])[j]-scores(x['matrices']['B_ALIGN'])[j] for x in data.values())/4 for j in range(4)]
    out[suite]=dict(distinct_demos=len(demos),adjacent_pairs=sum(demos.values()),cases=data,auc=stats,align_A_minus_B_contribution=task_diff)
out['older_OBJECT_43_check']=compare_epochs(J(root/'20261013_coreset_extension/final_evidence/remote/seed43/random/epochs.json'),lb('OBJECT_MLR_43/EPOCHS_A.json'))
out['input_sha256']=files
P(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
for suite in ['OBJECT','GOAL']:
    print(suite,out[suite]['auc'])

