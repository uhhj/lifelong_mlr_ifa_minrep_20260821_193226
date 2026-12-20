"""Measure the locked winner on the held-out eight demo partition."""
from freeze_pull import *
from study import *

def test(which='selected'):
    init()
    h=candidate(which)
    net=decoder()
    data=Samples('test',net.policy_head)
    out={}
    for key in ('steady','candidate'):
        if key=='candidate':net.policy_head.load_state_dict(h['model'])
        with torch.no_grad():
            mu,_,logits=rawhead(net.policy_head,data.z)
            pred=numpy(modal(mu,logits)[:,:6]*data.u)
        stats=assess_delta(data,pred)
        ix=np.where(data.nat)[0]
        dd=index('test')
        assert len(ix)==len(dd['q'])==3321
        q=dd['q'][:,:6]
        arm=pred[ix]+q
        xyz=fk(arm)[0];diff=xyz-fk(dd['u'][:,:6])[0]
        g=dd['group']
        change=norm(xyz-fk(q)[0]-data.xyz0[ix])
        true=numpy(data.info['step'])[ix,:3]
        pose_error=norm(xyz-fk(q)[0]-true)
        b=dd['phase']
        def metrics(mask):
            good=data.good[ix]&mask
            return dict(n=int(mask.sum()),mae_deg=avg(abs(np.degrees(arm-dd['u'][:,:6]))[mask]),
                             vs_command_mm=avg(norm(diff[mask])),vs_future_mm=avg(pose_error[good]),
                             shift_mm=avg(change[mask]))
        out[key]=dict(stages=stats,arm={k:metrics(m)for k,m in [('all',b>=0),('approach',b==0),('handle',b==1),('after',b>=2)]},
            episodes=[metrics(g==i) for i in range(8)])
        print(key,out[key]['arm'],flush=True)
    assert unchanged()
    save(which+'_test.json',dict(rows=len(ix),test_index=sig(dd['ids']),head=read(D/(which+'.json'))['sha'],results=out,at=clock()))
if __name__=='__main__':test()
