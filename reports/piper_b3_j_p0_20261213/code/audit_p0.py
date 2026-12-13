"""Recompute the split, update counts, validation choice, file digests and replay metrics."""
from pathlib import Path
import json,sys,time,numpy as np
import torch
from train5 import T,ROOT,OLD,read
from train_p0 import D,REF,protocol,tr
from evaluate_p0 import selection_key,ratio
from field_p0 import WORK,LOG,runs

def verify():
    stage=WORK/'piper_test_console_pika_b1_full_v1'
    before=read(D/'baseline.json')
    after=dict(orig_model=T.file_hash(REF/'weights/ema_035.pt'),profiles=T.file_hash(stage/'profiles.json'),
               runner=T.file_hash(stage/'runner.py'),adapter=T.file_hash(stage/'b3_state5_policy.py'),
               log=T.file_hash(LOG),inputs=T.file_hash(LOG.with_suffix('')/'inputs.jsonl'),
               original_history=T.file_hash(REF/'weights/history.json'))
    assert after==before
    w=D/'weights'
    e=D/'evaluation'
    ck=torch.load(w/'latest.pt',map_location='cpu',weights_only=True)
    status=read(w/'status.json')
    orders=read(REF/'preflight.json')
    pre=read(D/'preflight.json')
    assert pre['epoch_plan']==orders['epoch_plan']
    assert pre['relative_label_sha256']==orders['relative_label_sha256']
    assert ck['protocol']==pre['protocol']
    assert {k:v for k,v in ck['protocol'].items() if k!='p0'}==orders['protocol']
    assert ck['protocol']['p0']['code']==T.file_hash(D/'train_p0.py')
    assert ck['epoch']==50 and ck['steps']==16050 and status['stage']=='complete'
    assert all(int(z['step'])==16050 for z in ck['optim']['state'].values()) and len(ck['optim']['state'])>0
    hist=read(w/'history.json')
    orig=read(REF/'weights/history.json')
    assert len(hist)==50 and ck['history']==hist
    for i,(a,b) in enumerate(zip(hist,orig),1):
        for k in ['epoch','steps','rows','phase_counts','batch_counts','episode_counts']:
            assert a[k]==b[k],(i,k)
        assert np.isfinite(a['losses']).all() and sum(a['phase_counts'])==10243
    assert all(T.file_hash(w/k)==v for k,v in status['sha'].items()) and len(status['sha'])==10
    last=torch.load(w/'ema_050.pt',map_location='cpu',weights_only=True)
    assert all(torch.equal(x,last['ema'][k]) for k,x in ck['ema'].items())
    del ck,last
    summary=read(e/'summary.json')
    choice=read(e/'locked.json')
    assert summary['selected']==choice and len(summary['val'])==10
    assert min(summary['val'],key=selection_key)['weight']==choice['weight']
    assert [x['epoch'] for x in summary['val']]==list(range(5,51,5))
    for z in [*summary['val'],*summary['test'].values()]:
        a=z['epoch'];kind='original' if z['base'] else 'p0'
        f=read(e/f"{z['split']}_{kind}_{a:03d}.json")
        assert {k:v for k,v in f.items() if k!='episodes'}==z
        assert {r['rank'] for r in f['episodes']}=={x['rank'] for x in read(REF/'phase_marks.json') if x['split']==z['split']}
        assert len(f['episodes'])==8
        assert z['eval_hash']==T.file_hash(D/'evaluate_p0.py')
        assert z['weight']==T.file_hash((REF if z['base'] else D)/'weights'/f'ema_{a:03d}.pt')
        lanes=[l for r in f['episodes'] for l in r['lanes']]
        assert len(lanes)==64
        check=z['summary']
        for k in ['init','pair','close','release']:
            assert np.sum([l[k] for l in lanes],0).tolist()==check[k]
        for k in ['reopen','early','hold']:
            assert [sum(l[k] for l in lanes),64]==check[k]
        risk=sum(ratio(check[k])*v for k,v in [('reopen',2),('early',4)])
        risk+=sum((1-ratio(check[k]))*v for k,v in [('close',2),('release',2),('init',2),('pair',3)])
        risk+=check['approach_mm']/15+check['endpoint_mm']/30
        assert abs(risk-z['risk'])<1e-7
        if z['split']=='test':assert z['at']>=choice['at']
    field=read(e/'field.json')
    assert field['at']>=choice['at'] and field['script']==T.file_hash(D/'field_p0.py')
    assert field['record']['execution_steps']==185 and field['record']['log']==after['log']
    for name,row in field['results'].items():
        assert row['weight']==summary['test'][name]['weight']
        for pred in [row['primary'],row['no_history']]:
            if not pred:continue
            blocks=pred['blocks']
            assert [b['index'] for b in blocks]==list(range(0,185,8))
            flags=np.array([c in 'CH' for b in blocks for c in b['plan'][:b['used']]])
            spans=runs(flags)
            assert pred['close_runs']==[[a,b-1] for a,b in spans] and len(flags)==185
            assert pred['total_reopens']==sum(b<185 for a,b in spans)
            assert pred['stable_index']==next((a for a,b in spans if b==185 and b-a>=8),None)
            for k,cut,full in [('after_first',93,True),('late_all',145,False),('late_full',145,True)]:
                subset=[b for b in blocks if b['index']>=cut and (not full or b['used']==8)]
                good=[set(b['plan'])<=set('CH') and b['d8'][0]>5. for b in subset]
                assert sum(good)==pred[k]['hits']
                assert sum(u and v for u,v in zip(good,good[1:]))==pred[k]['pairs']
        assert len(row['offsets'])==7
    assert field['results']['J35']['primary']['reopen_indices']==[96,104,112,120,128,136,144]
    return dict(verified=True,original_unchanged=after,at=T.stamp(),code={p.name:T.file_hash(p) for p in D.glob('*.py')},
                optimizer_updates=16050,episodes=pre['splits'],matches_all_epoch_plans=True,
                weight_hashes=status['sha'],counts=np.sum([r['phase_counts'] for r in hist],0).tolist(),
                labels_sha=pre['relative_label_sha256'],stats=pre['p0_stats'],contract=pre['protocol']['p0'],
                first=hist[0]['at'],last=hist[-1]['at'],batch_count=321,
                history_hash=T.file_hash(w/'history.json'),last_hash=T.file_hash(w/'latest.pt'),
                report_hashes={k:T.file_hash(e/k) for k in ['field.json','summary.json','locked.json']})
if __name__=='__main__':
    result=verify()
    T.json_write(D/'done.json',result)
    print(json.dumps(result),flush=True)
