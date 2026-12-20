"""Guard against losing the original gains on the two earlier E15 failures."""
from freeze_pull import *
from field import field_data,forecast
def metrics(net,ar,i):
    p=forecast(net,ar)
    q=numpy(ar['q'])[:,:6];x=fk(q)[0];v=fk(p)[0]-x
    c=int(np.where(numpy(ar['sent'])[:,6]==5)[0][0])
    l,r=[(92,103),(87,99)][i]
    near=np.arange(c)
    early=near[(x[:c,1]>=65)&(x[:c,1]<=110)]
    part=near[(x[:c,1]>=130)&(near<l)]
    xx,yy,zz=v[l:r].T
    return dict(n=c,j6pos=int(np.sum(p[early,5]>q[early,5])),early=len(early),
             up5=int(sum(v[:c,2]>5)),peak=rnd(max(v[:c,2])),xneg=int(sum(v[part,0]<0)),mid=len(part),
             critical=r-l,aligned=int(np.sum((xx<0)&(yy>0)&(zz<0))),avg=rnd(np.mean(v[l:r],0)))
@torch.inference_mode()
def main(extra=()):
    init()
    data=field_data()
    head=decoder().policy_head
    result={}
    for k in ['steady','selected','follow',*extra]:
        if k!='steady':head.load_state_dict(candidate(k)['model'])
        result[k]=[metrics(head,a,i)for i,a in enumerate(data[:2])]
    assert sum(v['aligned']for v in result['steady'])==23
    assert sum(v['xneg']for v in result['steady'])==65
    assert unchanged()
    save('approach_history.json',result)
    print(result,flush=True)
if __name__=='__main__':main(sys.argv[1:])
