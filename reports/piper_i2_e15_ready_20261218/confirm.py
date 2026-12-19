"""Post-lock comparison. Full coverage and available-event counts are both retained."""
from push_select import *
from continuation import FIRST_TEST,UNUSED
@torch.inference_mode()
def confirm(s):
    src.ch.setup();audit(s);check()
    meta=read(ROOT/'push_selection.json')
    assert meta['source']==sha(ROOT/'push_select.py')
    assert sha(ROOT/'check_test.json')==FIRST_TEST and sha(ROOT/'check_reserve.json')==UNUSED
    best=meta['name']
    assert best==max(meta['scored'],key=lambda k:meta['scored'][k]['rank'])
    assert meta['head']==sha(ROOT/(best+'.pt'))
    ctx=init_stage(s);teacher=a4.reload(ctx).requires_grad_(False)
    for sp in ('val','test','reserve'):
        baseline=read(ROOT/('check_'+sp+'.json'))
        assert baseline['selection']==TOKEN and baseline['source']==sha(ROOT/'check_fixed.py')
        if sp=='reserve':
            data,d=read_reserve()
            new=convert(teacher,data)
        else:new,d=split(sp)
        assert digest(d['idx'])==baseline['index']['idx_hash']
        assert digest(d['goal'])==baseline['index']['target_hash']
        out={}
        for name in ('A10','A22',best):
            m=model(ctx,name);r=Runner(m);ev=DemoEval(new,d)
            causal=ev.run(r,record=True)
            matched=ev.run(r,matched=True,record=True)
            support=detail(new,d,r,causal)
            record=dict(causal=causal,matched=matched,support=support)
            if name!=best:assert record==baseline['results'][name]
            pressrows=presses(new,d,r)
            if sp=='val':
                assert causal==read(ROOT/(name+'.json'))['validation']
                if name in meta['scored']:assert pressrows==meta['scored'][name]['val']
            record['push']=pressrows
            out[name]=record
            c=causal['counts']
            print(sp,name,[c[k]for k in ('full','segment','grasp','hold','reverse','early_frames','kept','opportunity')],
                   [p['offset']for p in pressrows],flush=True)
        save('confirm_'+sp,dict(name=best,selected=sha(ROOT/'push_selection.json'),stage=sp,
           baseline=sha(ROOT/('check_'+sp+'.json')),code=sha(Path(__file__)),results=out))
    check();audit(s)
    print('done')
if __name__=='__main__':confirm(Path(sys.argv[1]))
