from flow7 import *
import runner
@torch.inference_mode()
def anchors():
    results={}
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

    vals=np.load(D/'ref7.npz')['ref']
    w=rd(D/'flow.json')['chosen']
    ratio,rate=w['ratio'],w['rate']
    row={m['rank']:record(m)for m in marks if m['split']=='test'}
    qs=state[data['ix'][hits,None]+np.arange(-7,1)].astype(float)
    raw=np.load(D/'meas_held.npz')['out'][hits]
    rel=np.concatenate([40*raw[:,:,:3]@r,.18*raw[:,:,3:]],axis=2)
    joint=[]
    for z,h in enumerate(hits):
        d=row[data['rank'][h]]
        v=d['q'][:,6]
        opening=np.maximum.accumulate(np.clip((v-v[0])/max(1e-6,55.-v[0]),0.,1.))
        j=data['ix'][h]-data['landmark'][h,0]
        t=clock7(d,opening)[j]
        new=flow(solve(qs[z,-1,:6],rel[z]),qs[z,-1,:6],t,ratio,rate,vals)
        joint.append(base[z]+opening[j]*(new-base[z]))
    results['common']['flow']=measure(relative(x,r,np.array(joint)))
    put('anchors_flow.json',results['common'])

if __name__=='__main__':anchors()
