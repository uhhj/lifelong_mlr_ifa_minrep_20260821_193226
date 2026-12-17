"""Same unseen anchors for M6 and both post-release models."""
from policy import *
import runner
@torch.inference_mode()
def main():
    selection=rd(D/'selection.json')
    assert selection['updates']==3000
    z=pack('test')
    results={}
    for k in ['cmd','meas']:
        net=restored(k)
        res,out,info=evaluate(net,z)
        results[k]=dict(test=res,sha=sha(D/(k+'.pt')))
        np.savez(D/(k+'_held.npz'),out=out.cpu().numpy(),aux=info.cpu().numpy())
    model=runner.load_policy(runner.PROFILES[N])
    data=dict(np.load(D/'test.npz'))
    ids=data['ix']
    lookup={i:j for j,i in enumerate(ids)}
    base=[];hits=[]
    for m in marks:
        if m['split']!='test':continue
        model.reset_history()
        for i in range(m['start']+7,m['stop']-8,8):
            model.rows=state[i-7:i+1].copy()
            y=model._rollout(images[i-7:i+1].copy()[None],state[i].copy(),state[i].copy())
            for j,g in enumerate(y[:,6]):
                model.corrector.acknowledge(g)
                model.post.close_history.append(bool(model.original[j]))
            if i in lookup:
                hits.append(lookup[i]);base.append(y[:,:6])
    hits=np.array(hits)
    x,r=fk(data['q'][hits])
    ref=relative(x,r,np.array(base))
    def measure(a):
        lab=data['meas'][hits];phase=data['phase'][hits]
        delta=(a-lab)
        err=np.linalg.norm(delta[:,:,:3]*40,axis=2)
        ang=np.linalg.norm(delta[:,:,3:]*.18,axis=2)*180/np.pi
        forward=(phase==2)&(lab[:,-1,1]>.1)
        return dict(n=len(a),mm=round(float(err.mean()),3),rot_deg=round(float(ang.mean()),3),
            mm_by_phase=field([err[phase==k].mean()for k in range(4)]),
            push_total=int(forward.sum()),forward=int((a[forward,-1,1]>0).sum()),
            push_y_mm=round(float(abs(delta[forward,-1,1]*40).mean()),3))
    results['common']={'M6':measure(ref)}
    for key in ['cmd','meas']:
        results['common'][key]=measure(np.load(D/(key+'_held.npz'))['out'][hits])
    put('held.json',results);print(results['common'])
if __name__=='__main__':main()
