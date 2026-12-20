"""Replay head comparisons with frozen camera, state and E15 backbone.
All field scores are descriptive. No fitting or checkpoint selection occurs here.
"""
from windows import *
def rnd(v,k=4):return np.round(np.asarray(v,dtype=float),k).tolist()
def longest(v):
    return max(np.diff(np.r_[-1,np.flatnonzero(~v),v.size])-1).item()
def summarize(n,a,p):
    q=numpy(a['q'][:,:6])
    t=numpy(a['t'])
    x=fk(q)[0]
    dx=fk(p)[0]-x
    dq=np.degrees(p-q)
    sent=numpy(a['sent'])
    c=np.where(sent[:,6]==5)[0][0]
    pre=np.arange(c)
    first=pre[(x[:c,1]>=65)&(x[:c,1]<=110)]
    def stats(ix):
        v=dx[ix]
        return dict(n=len(ix),mean_mm=rnd(v.mean(0)),peak_mm=rnd(abs(v).max(0)),
            xneg=int((v[:,0]<0).sum()),forward=int((v[:,1]>0).sum()),down=int((v[:,2]<0).sum()),
            lift5=int((v[:,2]>5).sum()),consecutive_lift5=longest(v[:,2]>5),
            forward_down=int(((v[:,2]<0)&(v[:,1]>0)).sum()),
            xyz_return=int(((v[:,0]<0)&(v[:,2]<0)&(v[:,1]>0)).sum()),
            j6pos=int((dq[ix,5]>0).sum()),j46_deg=rnd(dq[ix][:,[3,5]].mean(0)))
    info=dict(early=stats(first),pre=stats(pre),aligned_depth=stats(pre[(x[:c,1]>=130)&(x[:c,1]<=180)]))
    if n<2:
        i,j=[(92,103),(87,99)][n]
        info.update(drift=stats(pre[(pre<i)&(x[:c,1]>=130)]),
            critical=stats(np.arange(i,j)),after=stats(np.arange(j,c)),
            at_close=stats(np.array([c])),full_turn=stats(np.arange(i,c)))
    else:
        close,release,grab,drop,push=np.flatnonzero(np.diff(sent[:,6])!=0)+1
        info.update(near=stats(pre[(x[:c,1]>=159)&(x[:c,1]<=179)]),
                    near_contact=stats(np.arange(c-20,c)),
                    pull=stats(np.arange(close+15,release)),carry=stats(np.arange(grab+18,drop)),
                    transition=stats(np.arange(drop,push)),reclose=stats(np.arange(push,push+20)),
                    push=stats(np.arange(push+20,len(q))))
        # Compare direction against observed motion over the next 3 frames.
        # Motionless samples are excluded only from this descriptive metric.
        for key,ix in [('handle',pre),('later',np.arange(c,len(q)-3))]:
            truth=x[ix+3]-x[ix]
            moving=np.linalg.norm(truth,axis=1)>1.
            dot=(truth*dx[ix]).sum(1)
            cosine=dot/np.maximum(np.linalg.norm(truth,axis=1)*np.linalg.norm(dx[ix],axis=1),1.e-9)
            info[key]=dict(moving=int(moving.sum()),concordant=int(((dot>0)&moving).sum()),
                mean_cosine=rnd(cosine[moving].mean()),mean_delta_error=rnd(np.linalg.norm(truth-dx[ix],axis=-1).mean()),
                avg_axis_deg=rnd(np.abs(np.degrees(p[ix]-q[ix+3])).mean(0)))
    return info

def field_data():
    a=read(OUT/'archive.json')
    arr=[]
    for i,v in enumerate(a['inputs']):
        path=OUT/('observed_%d.pt'%i)
        assert sha(path)==v['shard']
        sample=load(path)
        assert sample['hash']==v['hash'] and len(sample['t'])==v['n']
        arr.append(sample)
    return arr
@torch.inference_mode()
def forecast(head,a):
    # Same modal output and matrix layout as the console, including the tenfold repeat.
    z=a['z'].cuda()
    mu=[]
    for v in z:
        m,_,l=head.forward_fn(v[None].expand(10,-1).contiguous())
        k=l[0].argmax().reshape(1)
        mu.append(m[0].index_select(0,k))
    return numpy(a['input'][:,:6]).astype(float)+numpy(torch.cat(mu)[:,:6])*U[:6]

def report(names,path):
    setup();inc.seed(42);arr=field_data()
    net=decoder()
    head=copy.deepcopy(net.policy_head)
    result={}
    for name in ['e15']+names:
        if name!='e15':
            cp=load(OUT/(name+'_best.pt'))
            assert cp['base']==FROZEN and cp['jaw']==JAW_HASH
            head.load_state_dict(cp['model'])
        pred=[forecast(head,a)for a in arr]
        if name=='e15':
            for a,p in zip(arr,pred):
                assert np.array_equal(numpy(a['p'][:,:6]),p)
        result[name]=[summarize(i,a,p)for i,(a,p)in enumerate(zip(arr,pred))]
        print(name,[(b['early']['j6pos'],b['critical']['mean_mm'],b['critical']['lift5'],b['critical']['down'])for b in result[name][:2]],
              result[name][2]['handle'],flush=True)
    assert unchanged()
    save(path,result)
if __name__=='__main__':
    q=read(OUT/'selection.json')
    assert sha(OUT/'selection.json')==read(OUT/'archive.json')['selection']
    report([r['variant']for r in q['all']],'field.json')
