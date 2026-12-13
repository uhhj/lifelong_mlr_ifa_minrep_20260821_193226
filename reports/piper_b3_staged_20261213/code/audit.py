"""Read-only recomputation of split, frozen weights, training budgets and reported metrics."""
from eval_staged import *
from field_staged import LOGS, INPUTS, NAMES

def verify():
    index=read(D/'index.json')
    smoke=read(D/'smoke.json')
    assert all(r['passed'] and r['ema_reload'] and r['updates']==3 and max(r['graph_errors'])<1.e-4
               and r['gradient_diff']<1.e-4 for r in smoke['probes'])
    assert smoke['index']==T.file_hash(D/'index.json')
    assert index['code']==T.file_hash(D/'stages_lab.py') and index['profile']==protocol()
    assert T.file_hash(FRONT)==HASH_J and T.file_hash(POST)==HASH_P
    assert read(D/'status.json')['updates']==32100
    ds=tr.Dataset('J')
    assert tr.protocol(ds)==read(J/'preflight.json')['protocol']
    assert read(J/'phase_marks.json')==ds.markers
    assert read(ROOT/'data_checked.json')['phase_source']==index['source']['phase_source']
    data=anchors(ds)
    assert data[-1]==index['data'] and array_hash(plan(data[1]))==index['planned']
    assert len(set(ds.owner[data[0]]))==50
    assert sum(index['sampled'])==32*16050
    source=verify_sources()
    assert all(index['source'][key]==v for key,v in source.items() if key!='at')
    station=ROOT.parents[1]/'agilex_data_tools/piper_test_console_pika_b1_full_v1'
    unchanged={k:T.file_hash(station/k)==v for k,v in index['journal'].items()}
    scores=D/'scores'
    selection=read(scores/'selection.json')
    chosen=read(scores/'locked.json')
    assert selection['lock']==chosen
    summaries={}
    def rank(v):return v['risk'],v['summary']['drift32'],v['epoch']
    for g in GROUPS:
        d=D/g
        done=read(d/'complete.json')
        assert done['train_code']==T.file_hash(D/'train_staged.py')==smoke['train_code']
        assert done['index']==smoke['index'] and done['augmentation']==smoke['augmentation']
        assert done['condition_hash']==smoke['condition_hash']
        assert done['history_hash']==T.file_hash(d/'history.json')
        hist=read(d/'history.json')
        assert len(hist)==50 and all(r['updates']==321*i and r['epoch']==i and np.isfinite(r['loss']).all()
                                        for i,r in enumerate(hist,1))
        ck=torch.load(d/'resume.pt',map_location='cpu',weights_only=True)
        assert ck['history']==hist and ck['group']==g and ck['updates']==16050
        assert all(int(v['step'])==16050 for v in ck['opt']['state'].values())
        assert len(ck['opt']['state'])>0 and len(done['hashes'])==10
        for epoch in range(5,51,5):
            name=f'ema_{epoch:03d}.pt'
            assert done['hashes'][name]==T.file_hash(d/name)
            w=torch.load(d/name,map_location='cpu',weights_only=True)
            assert w['config']==ck['config'] and w['epoch']==epoch and w['group']==g
            assert all(k.split('.')[0] in ('field','gripper') and torch.isfinite(t).all() for k,t in w['ema'].items())
        assert all(torch.equal(t,w['ema'][k]) for k,t in ck['ema'].items())
        assert min(selection['validation'][g],key=rank)==chosen['selected'][g]
        assert chosen['selected'][g]['weight']==selection['test'][g]['weight']
        summaries[g]=dict(first=hist[0],last=hist[-1],done=done)
        del ck,w
    assert chosen['pick']==min(GROUPS,key=lambda g:rank(chosen['selected'][g]))
    episodes={}
    for v in (sum(selection['validation'].values(),[])+selection['controls']+list(selection['test'].values())):
        score=read(scores/("{split}_{group}_{epoch:03d}.json".format(**v)))
        assert v=={k:p for k,p in score.items() if k!='episodes'}
        assert v['code']==T.file_hash(D/'eval_staged.py')
        if v['split']=='test':
            assert v['at']>=chosen['at']
            episodes[v['group']]=score['episodes']
        else:assert v['at']<=chosen['at']
        rows=score['episodes']
        assert len(rows)==8 and {r['rank'] for r in rows}=={m['rank'] for m in ds.markers if m['split']==v['split']}
        s=v['summary']
        for k in RATES:
            assert np.sum([z[k] for z in rows],0).tolist()==s[k]
        for k in METRICS:
            assert median([z[k] for z in rows if z[k]!=None])==s[k]
            assert sum(z[k+'_n'] for z in rows)==s[k+'_n']
        if v['group'] in GROUPS:
            assert risk(s)==v['risk']
    fields=read(scores/'field.json')
    assert fields['at']>=chosen['at'] and fields['code']==T.file_hash(D/'field_staged.py')
    for i,name in enumerate(NAMES):
        file,=(station.parent/'policy_runs').glob(f'20261213_{name}_B3-Drawer-*-20261213.jsonl')
        assert T.file_hash(file)==LOGS[i] and T.file_hash(file.with_suffix('')/'inputs.jsonl')==INPUTS[i]
    results=fields['results']
    assert results['J35'][0]['first']==93 and results['J35'][0]['reopen']==7
    for g,rows in results.items():
        assert [v['log'] for v in rows]==LOGS
        if g in GROUPS+['splice']:
            for u,v in zip(results['J35'],rows):
                assert (u['side6'],u['outward6'],u['first'])==(v['side6'],v['outward6'],v['first'])
                if u['first'] is None:assert v['post_blocks']==0
            assert rows[0]['transfer']['index']==96
        tests=rows[0]['onset']
        hits=[v['d8']>5 and v['closed'] for v in tests]
        assert len(hits)==11 and sum(hits)==rows[0]['compared']['hits']
        assert sum(a and b for a,b in zip(hits,hits[1:]))==rows[0]['compared']['pairs']
    return dict(verified=True,at=T.stamp(),journal_unchanged=unchanged,training=summaries,index=index,
                smoke=smoke,selection=selection,episodes=episodes,field=fields,
                hashes={p.name:T.file_hash(p) for p in D.glob('*.py')})

if __name__=='__main__':
    while not (D/'scores/field.json').exists():
        if not Path('/proc',(D/'score.pid').read_text()).exists():
            raise RuntimeError('evaluation did not finish')
        time.sleep(8)
    result=verify()
    T.json_write(D/'verified.json',result)
    print(json.dumps({k:result[k] for k in ['at','verified','journal_unchanged']}),flush=True)
