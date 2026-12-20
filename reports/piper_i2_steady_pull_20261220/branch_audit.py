"""Check the two leading mixture alternatives and local J4 error on fixed observations."""
from audit_pull import *
from study import *
def summary(label,head):
    i=4
    a=cache(label,i)
    v=a['z']
    # Match the original FP32 point head's ten copies of each individual row.
    rows=[head.forward_fn(u.expand(10,-1).contiguous()) for u in v.to(DEV).split(1)]
    mu,_,l=[torch.cat([m[:1] for m in part]) for part in zip(*rows)]
    rank=numpy(l.topk(2,-1).indices)
    weights=numpy(l.softmax(-1))
    status=numpy(a['component']).astype(int)
    assert np.array_equal(rank[:,0],status.reshape(-1))
    q=numpy(a['q'])[:,:6].astype(float)
    assert abs(q-np.asarray([r['q'][:6]for r in Recorded(i).sent])).max()<1e-4
    predicted=fk(q[:,None]+numpy(mu[:,:,:6])*U[:6])[0]-fk(q)[0][:,None]
    truth=fk(numpy(a['p'])[:,:6])[0]-fk(q)[0]
    idx=np.arange(len(v))
    diff=abs(truth-predicted[idx,rank[:,0]]).max()
    assert diff==0
    boxes=[]
    for j in [161,162,173]:
        first,second=rank[j]
        boxes.append(dict(index=j,preferred=int(first),second=int(second),
              margin=rnd(weights[j,first]-weights[j,second],5),
              selected=rnd(truth[j]),alternative=rnd(predicted[j,second])))
    left,right=read(D/'selected_comparison_private.json')['profiles'][i]['windows']['gripped']
    take=idx[left:right]
    c=predicted[take,rank[take,0]]
    alt=predicted[take,rank[take,1]]
    close=weights[take,rank[take,0]]-weights[take,rank[take,1]]<.15
    h=cache(label,5)
    obs=np.array([r['measured_at_send']for r in Recorded(5).sent])
    large=abs(np.degrees(numpy(h['p'])[370:385,3]-obs[370:385,3]))
    return dict(targets=boxes,changes=int(np.sum(np.diff(status.reshape(-1)[take])!=0)),
        near=count(close),axes_gap=rnd(abs(c-alt).mean(0)),max_error=rnd(diff,7),
        peak_j4_near_cube=rnd(max(large)))
@torch.no_grad()
def main():
    init()
    # The archived I2Ready backend enables TF32 on this CUDA device.
    torch.backends.cuda.matmul.allow_tf32=True
    result={}
    head=decoder(DEV).policy_head
    for lab in ['baseline','views','actuation','retention','mixture','response','centered']:
        if lab!='baseline':head.load_state_dict(candidate(lab)['model'])
        result[lab]=summary(lab,head)
        print(lab,result[lab]['changes'],result[lab]['peak_j4_near_cube'],flush=True)
    assert unchanged()
    save('branch_audit.json',result)
    print('PASS',flush=True)
if __name__=='__main__':main()
