"""Quantify changes across learning stages, and check the frozen approach transition on committed actions."""
from analysis41 import *
from sync41 import package
from robust41 import compare
from datetime import datetime,timezone
def effect(i):
    outs={}
    a=data('lite%d'%i)
    base=data('base%d'%i)
    t=trace(i)
    pre=np.flatnonzero(a['u'][:,6]==5)
    for mode in ['candidate','final','branch','sync']:
        v=data(mode+str(i));raw=get(mode+str(i));p=v['pred']
        assert raw['pixels']==get('field%d'%i)['pixels']and raw['n']==len(p) and raw['arm']==hasharray(p)
        assert raw['inputs']==get('field%d'%i)['inputs']and raw['source']==get('field%d'%i)['log']
        assert np.array_equal(v['mm'],p[:,6])
        if mode=='sync':
            assert not np.any(v['approach']&v['parent_transfer'])
        n,ok=dispatch(t,p,True)
        assert ok['ok']
        first=first_index(v['mix']>0)
        end=t['end'];ix=(t['t']>end-1)&(t['t']<end)
        feedback=pose(t['meas'][ix])
        # A pose is relative to the logged pre-send reading. Infinite repeated contact is not assumed.
        dv=pose(n[ix])-feedback
        out=dict(n=len(p),switches=int(np.sum(np.diff((v['mix']>0).astype(int))!=0)),first=first,
            terminal_negative=int(np.sum(dv[:,2]<0)),p5=int(np.sum(p[:,6]==5)),native_4_10_deg=power(t['t'],n),
            candidate_pick=first_index(v['used']),arm=hasharray(p),bounded=hasharray(n),max_dstep=np.max(abs(np.rad2deg(np.diff(n[:,:6],axis=0)))))
        if mode=='sync':
            oc=v['reconciled']
            out.update(reconciled=int(oc.sum()),initial_reconcile=first_index(oc),
                latent_transfers_without_grasp=int(np.sum(v['approach']&v['parent_transfer'])))
        outs[mode]=out
    return outs
def records():
    cases=[]
    for i in range(1,13):
        v=get('field%d'%i)
        base=get('base%d'%i)
        c=get('sync%d'%i)
        p=priv(i);d=p.with_suffix('')
        assert v['log']==sha(p) and v['inputs']==sha(d/'inputs.jsonl') and v['motor']==sha(d/'pika_motor_history.json')
        assert v['pixels']==base['pixels']==c['pixels']
        assert base['compared']==v['n']==c['n'] and base['max_diff']==0.
        row=dict(i=i,n=v['n'],log=v['log'],inputs=v['inputs'],motor=v['motor'],rgb8=v['pixels'],base=base['arm'],
            current=c['arm'],max_diff=base['max_diff'],warm_and_cold_ms=c['latency'],repair_count=len(v['repairs']),
            fields=v['marked'],tracked=sha(D/('tracks%d.npz'%i)))
        cases.append(row)
    return cases
def verify():
    assert audit()==get('audit')
    s=package()
    assert all(get('sync_manifest')[k]==v for k,v in s.items())
    th=get('selection')
    assert not (D/'demo_test.npz').stat().st_mtime < datetime.fromisoformat(th['utc']).timestamp()
    assert sum(get('field%d'%i)['n']for i in range(1,13))==5018
    assert all((D/l).read_text().endswith('COMPLETE\n')for l in ['engine.log','pass.log','final.log','branch2.log','sync.log'])
    for k in ['train','val','test']:
        assert get('stats_'+k)['windows']==get('verified_'+k)['windows']
    assert get('sync_audit')['8']['entry']==[234,None]
    assert get('robust')==compare()
    return dict(package=s['private_bundle'],utc=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        episodes=12,windows=5018,repaired=get('field1')['repairs'],app_files=get('audit')['station_files'],
        original_profiles=get('audit')['config'],crew_digest=get('audit')['station_digest'],
        original_hashes=len(get('audit')['artifacts']),split=get('audit')['split'],index=get('audit')['index'],
        hardware_commands=0,policy_station_changes=0)
if __name__=='__main__':
    torch.set_num_threads(2)
    if sys.argv[1]=='before':
        for i in [2,5,7,8,6,9,11,12]:
            f=effect(i);emit(i,f['sync']['reconciled'],f['sync']['switches'],f['sync']['latent_transfers_without_grasp'])
    else:
        acc={str(i):effect(i)for i in range(1,13)}
        audit_log=records()
        status=verify()
        save('variants',acc)
        save('hashes',audit_log)
        save('status',status)
        emit(status['utc'],status['package'])
    emit('COMPLETE')
