"""Validation from independent intermediate data. It never writes policy, device or input files."""
from verify41 import *
from project41 import dispatch
from timing41 import sense
from panel41 import panel
from duration41 import sample
def checkcase(i):
    b=trace(i);v=data('sync%d'%i);old=data('base%d'%i)
    z=get('sync_audit')[str(i)]
    assert hasharray(v['pred'])==get('sync%d'%i)['arm']
    assert np.array_equal(v['pred'][:,6],v['mm']) and np.all(np.isin(v['mm'],[5.,30.,55.]))
    raw=b['q'][:,:6];h=data('lite%d'%i)['h'];gap=abs(raw-h[:,-1,:6]).max()
    sent,r=dispatch(b,v['pred'],True)
    assert r['ok']
    assert hasharray(sent)==get('variants')[str(i)]['sync']['bounded']
    if z.get('held'):
        km=['pred','part','mm','used','obs','hand','mode','motion','m6']
        for name in ['candidate','final','branch']:
            a=data(name+str(i))
            for k in km:assert np.array_equal(v[k],a[k]),(i,name,k)
        assert not np.any(v['reconciled'])
        goal=z['held']
        assert goal['withdraw'][1]>=goal['clear']and goal['request'][1]<=goal['request'][0]
        assert goal['unchanged_send']<1.e-6
    else:
        assert not v['parent_transfer'].any()and not v['used'].any()
    return dict(i=i,n=len(sent),max_q_gap=gap,changed_observations=int(np.sum(np.abs(b['q'][:,6]-h[:,-1,6]*1000)>1.e-4)),
        positive_width_needed=int(np.sum(b['q'][:,6]<0)),step_deg=np.abs(np.rad2deg(np.diff(sent[:,:6],axis=0))).max(),
        engine_ms=get('sync%d'%i)['latency'])
if __name__=='__main__':
    torch.set_num_threads(2)
    items=[checkcase(i)for i in range(1,13)]
    assert sum(x['n']for x in items)==5018
    assert get('candidate_timing')==get('sync_timing')
    assert all(get('tail_stress')[k]['block']['up_n']==0 for k in ['1','3','4','10'])
    assert all(get('tail_stress')[k]['block']['close']is None for k in ['1','3','4','10'])
    assert audit()==get('audit')
    info=dict(cases=items,at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        sigs={k:sha(D/(k+'.json'))for k in ['sync_audit','sync_manifest','sync_timing','variants','hashes','status','robust','eval_val','eval_test',
         'sync_rim','closing_reference','tail_stress','candidate_timing']})
    save('checks',info)
    emit(info['at'],max(v['step_deg']for v in items))
    emit('COMPLETE')
