"""Freeze the candidate and comparison protocol before test or unused demos."""
from optimize import *
def lock(s):
    src.ch.setup();audit(s)
    assert not any((ROOT/k).exists()for k in ['selection.json','reserve.pt','heldout_cache.json'])
    smoke=read(A4DIR/'smoke.json')['sampler']
    scores={}
    for i in range(5,23):
        key='A'+str(i)
        entry=read(ROOT/(key+'.json'))
        pre=read(ROOT/('smoke_'+key+'.json'))
        assert entry['smoke']==sha(ROOT/('smoke_'+key+'.json'))
        assert entry['inputs']==source_hashes(key)
        assert entry['weight']==sha(ROOT/(key+'.pt'))
        assert pre['sampler']==smoke
        assert entry['updates']==2430 and entry['samples']==622080
        assert len(entry['history'])==30 and max(entry['history'],key=rank)==entry['best']
        assert entry['configuration']['base']==PIN and entry['configuration']['targets']==[5,30,55]
        assert pre['stage_frozen']and pre['causal']and pre['split_actions_match']
        if i>=10:
            opt=entry['configuration']['extra_training']
            assert all(opt[p]==sha(ROOT/p)for p in ('augment.json','augment.py','augfit.py'))
        field_info=read(ROOT/('field_'+key+'_causal.json'))['totals']
        scores[key]=dict(epoch=entry['best']['epoch'],score=entry['best']['score'],
            weight=entry['weight'],report=sha(ROOT/(key+'.json')),field_early=field_info['early'],
            field_both=field_info['full_both'],active=sha(ROOT/('active_'+key+'.json')))
    def order(q):
        z=scores[q]
        return z['score'],z['field_both'],-z['field_early']
    pick=max(scores,key=order)
    assert pick=='A22' and scores[pick]['epoch']==21
    val,d=split('val');ctx=init_stage(s)
    m=model(ctx,pick)
    assert DemoEval(val,d).run(Runner(m),record=True)==read(ROOT/(pick+'.json'))['validation']
    lock=dict(name=pick,epoch=21,base=PIN,head=scores[pick]['weight'],parent=A4HASH,
        branch=sha(ROOT/'A10.pt'),candidates=scores,source=sha(Path(__file__)),
        rule='original validation score, then full paired chains on the known logs, then fewer early rows',
        stage='OFFLINE',split_hash=read(ROOT/'preflight.json')['split_hash'],test_and_reserve=['A2','A4','A10',pick],
        preflight=sha(ROOT/'preflight.json'),reserve_source=sha(ROOT/'reserve.py'),index=sha(A4DIR/'field_index.json'))
    save('selection',lock)
    print('selected',pick,sha(ROOT/'selection.json'))
if __name__=='__main__':lock(Path(sys.argv[1]))
