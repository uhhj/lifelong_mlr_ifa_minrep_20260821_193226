"""Validate restored checkpoints and run holdout only after all three are locked."""
from fit_heads import *
def verify_lock():
    check()
    lock=read(ROOT/'lock.json')
    assert (lock['base'],lock['A0'],lock['parent'])==(PIN,A0,PARENT)
    for k,h in lock['sources'].items():assert sha(ROOT/k)==h
    for k in ORDER:
        v=lock['models'][k]
        assert sha(ROOT/(k+'.pt'))==v['hash'] and sha(ROOT/(k+'.json'))==v['history']
        assert max(read(ROOT/(k+'.json'))['epochs'],key=rank)['epoch']==v['epoch']
    return sha(ROOT/'lock.json')

@torch.no_grad()
def run(s):
    ch.setup();key=verify_lock();ctx=init_stage(s)
    d0=read(ROOT/'prepared.json')
    out=dict(lock=key)
    for sp in ['val','test']:
        data,d=split_data(sp)
        ev=DemoEval(data,d)
        out[sp]={}
        for k in ['A0']+ORDER:
            m=selected_model(k,ctx)
            u=Runner(m)
            actual=ev.run(u,record=True)
            match=ev.run(u,matched=True,record=True)
            if k=='A0':
                ref=read(CHAIN/'holdout.json')['chain'] if sp=='test'else read(CHAIN/'selection.json')['best']
                c=match['counts']
                assert [c['full'],c['segment'],c['approach']]==[ref['chain'][f]for f in ['episodes','segments','approach']]
                assert [c['hit'],c['opportunity']]==ref['counts']['recovery']
                assert c['kept']==75
                assert c['errors']==(173 if sp=='test' else 104)
            elif sp=='val':
                a=read(ROOT/(k+'.json'))['best']
                assert actual['counts']==a['counts'] and actual['score']==a['score']
            out[sp][k]=dict(causal=actual,matched=match)
            print(sp,k,actual['counts'],flush=True)
    assert verify_lock()==key
    station_audit(s);dump('demonstrations',out);print('done')
if __name__=='__main__':run(Path(sys.argv[1]))
