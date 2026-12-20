"""Held-out sequence metrics and reproducible offline-only weights. No console registration."""
from fit_contact import *
from contact_head import load_contact
from recode import Trunk
from challenges import build
def choice():
    result=read(D/'selected.json')
    assert result['plan']==sha(D/'plan.json')
    pick=result['pick']
    path=D/(pick['tag']+'_best.pt')
    assert sha(path)==pick['sha'] and load(path)['steps']==pick['step']
    return pick,load_contact(path)
@torch.no_grad()
def evaluate(sp,r,m,tr):
    b=demo(sp)
    if sp=='test' and not (D/'test_probe.json').exists():build(b,tr,r)
    v=Demonstrations(b)
    pc=probe(sp)
    def correction(x,f):
        return torch.cat([m.step(go(a),go(b)) for a,b in zip(x.split(512),f.split(512))])
    dx=torch.stack([correction(x,f)for x,f in zip(b['x'],b['stage'])])
    d=correction(pc['x'],pc['stage'])
    res={}
    for name,shift in [('A23',None),('selected',dx)]:
        val,g,_,_,_=v.run(r,shift,True)
        prob=summary(go(pc['raw']),pc['kind'].numpy(),d if shift is not None else None)
        res[name]=dict(counts=val,probes=prob,goal_hash=digest(g),cost=score(val,prob))
        print(sp,name,val['first'],val['full'],val['kept'],val['event_hits'],[v['close']for v in prob.values()],flush=True)
        if name=='A23':orig=g
        else:
            at=b['aux']
            res['different_by_phase']=[int(np.sum((orig!=g)&(at==j)&b['valid']))for j in range(10)]
    res['desc']=b['desc']
    if sp=='val':
        best=read(D/(read(D/'selected.json')['pick']['tag']+'_done.json'))['best']
        assert res['selected']['counts']==best['val'] and res['selected']['cost']==best['cost']
    return res
@torch.no_grad()
def run():
    seed();meta=audit()
    pick,m=choice()
    print('frozen choice',pick,flush=True)
    tr=Trunk();r=Replay()
    out={}
    for sp in ['val','test']:
        out[sp]=evaluate(sp,r,m,tr)
    assert not any(p.requires_grad for obj in [tr.st,m,r.teacher]for p in obj.parameters())
    out.update(meta=meta,selected=pick,mib=torch.cuda.max_memory_reserved()/2**20)
    assert meta==audit()
    save('heldout.json',out)
    print('PASS',flush=True)
if __name__=='__main__':run()
