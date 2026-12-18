"""Fixed holdout and training-fit audit, run only after the validation-only lock."""
from refine import *
@torch.inference_mode()
def run(s):
    src.ch.setup()
    verify(s)
    lock=check_lock()
    ctx=init_stage(s)
    reference=read(BASE/'demonstrations.json')
    assert sha(BASE/'demonstrations.json')=='e9cd54594ce0b89e341d11a09b7d5f82dae1874c1a004f084dd1e49701cd83e8'
    out=dict(lock=lock)
    for sp in ('val','test','train'):
        out[sp]={}
        for name in ('A2','A4'):
            m=baseline(ctx) if name=='A2'else reload(ctx)
            data,d=split(sp,enhanced=name=='A4')
            ev=DemoEval(data,d)
            r=Runner(m)
            item={'causal':ev.run(r,record=sp!='train')}
            if sp!='train':
                item['matched']=ev.run(r,matched=True,record=True)
                if name=='A2':
                    assert item==reference[sp]['A2']
                elif sp=='val':
                    best=read(D/'A4.json')['best']
                    assert item['causal']['counts']==best['counts']
                    assert item['causal']['score']==best['score']
            out[sp][name]=item
            print(sp,name,item['causal']['counts'],flush=True)
            del data,d,ev,m,r
    assert check_lock()==lock
    verify(s)
    save('demonstrations',out)
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
