"""Recompute test metrics with the previous FP32 mode and natural-only indexing."""
from held_demo import *
from intermediate import extend
@torch.inference_mode()
def check(name):
    prep()
    extend()
    assert val('locked')['choice']==name
    torch.backends.cuda.matmul.allow_tf32=False
    d,_=natural('test')
    net=model();data=Samples('test',net.policy_head)
    ix=np.flatnonzero(data.nat)
    ok=data.good[ix]
    q=d['q'][:,:6]
    assert len(ix)==len(q)==3321 and sig(d['ids'])==val(name+'_held')['index']
    ck=rep.checkpoint(name)
    enc,key=LOCAL[ck['mode']]
    m=val(name+'_held')
    result={}
    for lab in ['rail','candidate']:
        if lab=='candidate':
            net.policy_head.load_state_dict(ck['model'])
            z=cache_z('test',enc).cuda()
        else:z=data.z
        mu,_,l=rawhead(net.policy_head,z)
        p=numpy(modal(mu,l)[:,:6]*data.u)
        if lab=='rail':
            p=p[ix];ref=fk(q+p)[0]
        else:
            p=turn(q,p,key)
        result[lab]=errors(p,d,ref,numpy(data.info['step'])[ix,:3],ok)
    old=priv('centered_test')['results']['candidate']['arm']
    def gap(a,b):
        return max(abs(a[k][t]-b[k][t])for k in old for t in ['mae_deg','vs_command_mm','vs_future_mm'])
    primary=gap(result['rail']['arm'],old)
    delta={k:gap(result[k]['arm'],m['results'][k]['arm'])for k in result}
    print('reference_delta',primary,delta,flush=True)
    assert primary<1.e-5 and clean()
    save(name+'_precision',dict(legacy_delta=primary,native_difference=delta,legacy_arms={k:v['arm']for k,v in result.items()},
         station_ok=True,source=sha(Path(__file__))))
    print('PASS',flush=True)
if __name__=='__main__':check(sys.argv[1])
