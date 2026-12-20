"""Evaluate both six-axis heads on the same pre-closure states for all seven attempts."""
from compare import *
@torch.inference_mode()
def run():
    cfg=catalog()
    p=cfg[new]
    assert p['jaw_step']==cfg[old]['jaw_step']
    a,h=[torch.load(WORK/cfg[t]['checkpoint'],weights_only=True,mmap=True,map_location='cpu') for t in (old,new)]
    assert all(torch.equal(v,h['decoder'][k])for k,v in a['decoder'].items()if not k.startswith('policy_head.'))
    model=I2Ready(p)
    steady=model.core.net.policy_head.head
    parent=copy.deepcopy(steady)
    parent.load_state_dict({k[12:]:v for k,v in a['decoder'].items() if k.startswith('policy_head.')})
    result=[]
    ref=Trial(7)
    for i in range(7):
        b=Trial(i)
        inputs=b.inputs()
        model.reset_history()
        model.core.clear_frames()
        prior=[];check=[]
        for row in inputs[:b.c]:
            w=row['window']
            im=np.stack([pic(b.path.with_suffix('')/x['images']['model']) for x in w])
            q=dict(q=row['q'],state_rows=row['plan']['state_rows'],execution=1,mode_at_query='execute')
            seq=[tuple(x['cameras'][z]['sequence']for z in ('external','wrist')) for x in w]
            model.core.predict_window(im,q,row['history'],seq)
            x=model.core.latent.expand(10,-1).contiguous()
            for group,net in [(prior,parent),(check,steady)]:
                mu,_,l=net.forward_fn(x)
                pred=mu[0,l[0].argmax(),:6].cpu().numpy()
                group.append(np.array(row['plan']['state_rows'][-1],float)[:6]+pred*model.core.units[:6])
        parity=float(np.abs(np.array(check if i<5 else prior)-b.p[:b.c,:6]).max())
        assert parity<1.e-5,(i,parity)
        ids=np.flatnonzero((b.x[:b.c,1]>=130)&(b.x[:b.c,1]<=170))
        refx=ref.x[[ref.depth(y)for y in b.x[ids,1]],0]
        err=b.x[ids,0]-refx
        def stats(p):
            t=fk(np.array(p))[0]
            residual=t[ids,0]-refx
            dx=t[ids,0]-b.x[ids,0]
            dz=t[:,2]-b.x[:b.c,2]
            def count(m):
                return dict(n=int(m.sum()),improves=int((abs(residual[m])<abs(err[m])).sum()),
                      mean_abs_change=rnd(np.mean(abs(residual[m])-abs(err[m])),3) if m.any() else None,
                      mean_dx=rnd(dx[m].mean(),3) if m.any()else None)
            return dict(neg=count(err<-5),pos=count(err>5),up_5=int((dz>5).sum()),max_dz=rnd(dz.max(),3))
        result.append(dict(id=i,n=b.c,reproduction_error=parity,E15=stats(prior),steady=stats(check)))
    return result
if __name__=='__main__':show(run())
