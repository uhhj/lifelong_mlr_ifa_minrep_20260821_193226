"""Recompute from private caches in the experiment directory. This module has no hardware operations."""
from stream4 import *
from field_cache import RECORDS,path
def rerun():
    seed(990,False);torch.set_num_threads(1)
    locked=readj('audit');up=audit()
    assert all(up[k]==v for k,v in locked.items()if k!='splits')
    allrows=read(C/'metadata.json')['episodes']
    assert len(allrows)==len(set(e['episode_id']for e in allrows))==66
    splits={};signals={}
    for sp in ('train','val','test'):
        d,a=bank(sp);valid=a['clean']
        assert sha(D/('bank_'+sp+'.pt'))==readj('bank_'+sp)['sha']
        assert np.sum(valid)==readj('bank_'+sp)['usable']
        assert np.unique(d['ep'][valid]).size==len(items(sp))
        splits[sp]=validate_split(sp,frozen(sp,True))
        signals[sp]=dict(baseline_total=int(np.sum(valid)),exact_crossing=sum(a['offset']==0),
            gap_intervals=[[int(max(a['offset'][r][a['offset'][r]<=0])),int(min(a['offset'][r][a['offset'][r]>=0]))]for r in phase_episodes(d['ep'])])
    z=readj('locked_evidence')
    winner=z['selected']
    assert z['assessment'][winner]['score']==max(t['score']for t in z['assessment'].values())
    parent=readj('locked_resume')['selected'];assert parent==z['parent']
    m=final_model()
    # Motion and previous evidence are frozen inside JointView.
    state=load(D/(winner+'.pt'))['weights']
    old=load(D/(parent+'.pt'))['weights']
    original=load(D/'return_2100.pt')['weights']
    assert all(torch.equal(v,state[k])for k,v in old.items())
    assert all(torch.equal(v,state[k])for k,v in original.items()if not k.startswith('grasp.'))
    export_ref=readj('export4')
    assert sha(D/'pick4_jointview.pt')==export_ref['stream']and sha(D/'compression.pt')==export_ref['projection']
    assert sha(D/(winner+'.pt'))==export_ref['weights']==z['sha']
    res=readj('paired4');assert res['name']==winner
    agg=[];spans=[];early=0
    for i,d,b in samples():
        k=path(i);assert sha(k)==RECORDS[i][1]and sha(k.with_suffix('')/'inputs.jsonl')==RECORDS[i][2]
        pred=infer(m,d)
        row=res['records'][i];n=row['n']
        fixed=load(D/('fourth_%d.pt'%i))
        assert row['n']==RECORDS[i][3]
        assert np.array_equal(array(fixed['code']),pred['code'])
        assert abs(array(fixed['axes'])-pred['axes']).max()<1e-5
        before=row['prefix']
        assert np.array_equal(d['base'][:before],pred['axes'][:before])and np.array_equal(d['goal'][:before],pred['code'][:before])
        y=arm_projection(b,d,pred)[0]
        assert np.max(abs(y-array(fixed['sent'])))<1.e-5
        if i<5:
            assert np.max(abs(y[:before]-array(b['recorded'])[:before]))<1.e-6;early+=before
        if i in SPANS:
            lo,hi,vote=SPANS[i]
            g=d['x'][0,12:14]if i!=5 else pose(array(b['meas'])[:,:6])[360,:2]
            q=pose(array(b['q'])[:,:6]);origin=radius(q[:,:2]-g)
            base_step=arm_projection(b,d,dict(axes=d['base'],code=d['goal']))[0]
            for model,items0 in [('previous',[d['base'],base_step[:,:6]]),('fourth',[pred['axes'],y[:,:6]])]:
                for tag,joints in zip(['raw','step'],items0):
                    p=pose(joints)
                    for part,v in [('approach',slice(lo,hi)),('low',slice(hi,min(hi+20,vote+1)))]:
                        lo1=origin[v]-radius(p[v,:2]-g)
                        z0=p[v,2]-q[v,2]
                        expected=row['span'][part][model][tag]
                        assert (len(lo1),sum(lo1>0),sum(z0<0))==(expected['n'],expected['toward'],expected['down'])
                        spans.append([i+1,model,tag,part,int(sum(lo1>0)),int(sum(z0<0)),len(lo1)])
        agg.append([i+1,n,before,int(sum(pred['code']==1)),int(sum(d['goal']==1))])
    assert early==1775 and len(spans)==32
    for sp in ('val','test'):
        d,a=bank(sp)
        x=sweep(m,cues(d),a)
        y=readj('test_all')[sp]['models'][winner]
        for t in ['pre','far','rise','events']:assert x['natural'][t]==y['natural'][t]
    scores=readj('session4');assert sum(t['verified']for t in scores['rows'])==4074 and scores['station']==up['station_digest']
    assert audit()==up
    result=dict(title='I2 MLR+IFA Steady1440 Settle-Held Sustain1560 + Pick4 JointView900',
         selected=winner,weights=export_ref['weights'],stream_file='pick4_jointview.pt',stream=export_ref['stream'],
         projector='compression.pt',projection=export_ref['projection'],sources={p.name:sha(p)for p in sorted(D.glob('*.py'))},
         prefix=up['frozen'],settings=up['settings'],station=up['station_digest'],n_files=up['station'],
         splits=splits,signals=signals,verified=agg,spans=spans,trainable=sum(p.numel()for p in m.parameters()),
         motion_unchanged=True,original_frozen=True,draft_installed=False,hardware_commands=0)
    p=D/'candidate.json'
    if p.exists():assert read(p)==json.loads(json.dumps(result,default=js))
    else:save('candidate',result)
    log('Verified',winner,agg,sha(p))
if __name__=='__main__':rerun()
