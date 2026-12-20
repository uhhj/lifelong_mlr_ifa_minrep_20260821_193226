"""Inspect the original eight held demonstrations only after the choice is fixed."""
from origin import *
from held_demo import errors
from study import Samples
from scaled_input import cache_z,load_bank
from railset import modal,rawhead,norms
from adapter import transform
@torch.inference_mode()
def evaluate():
    begin()
    lock=result('locked')
    name=lock['choice']
    bundle=result(name+'_bundle')
    p=DEST/(name+'_offline.pt')
    assert lock['head']==bundle['head'] and sha(p)==bundle['weight']
    assert all(sha(DEST/k)==v for k,v in bundle['adapter'].items())
    obj=load(p)
    sp='test'
    d,c=natural(sp)
    b=load_bank(sp)
    net=source_model()
    original=Samples(sp,net.policy_head)
    ix=np.flatnonzero(original.nat)
    assert torch.equal(b['original'].cuda(),original.z[ix]) and len(b['original'])==len(d['q'])==len(ix)==3321
    assert np.array_equal(ix,np.arange(3321)) and abs(original.q[ix]-d['q'][:,:6]).max()<1.e-5
    q=d['q'][:,:6];ok=original.good[ix]
    fut=numpy(original.info['step'])[ix,:3]
    h=b['h'][ix].clone()
    assert abs(numpy(h)[:,-1,:6]-q).max()<1.e-5
    h[:,:,6]*=.001
    z=cache_z(sp,'recent')
    assert len(z)==len(ix)
    res={}
    for role in ['aligned','candidate']:
        if role=='candidate':
            net.load_state_dict(obj['decoder'],strict=True)
            z=transform(z,h,obj['specialization'])
        mu,_,l=rawhead(net.policy_head,z.cuda())
        pred=change(q,numpy(modal(mu,l)[:,:6]*original.u),'aligned')
        if role=='aligned':ref=fk(q+pred)[0]
        res[role]=errors(pred,d,ref,fut,ok)
        mean_abs=abs(np.degrees(q+pred-d['u'][:,:6])).mean(0)
        res[role]['axis_deg']=rnd(mean_abs,6)
        assert abs(mean_abs.mean()-res[role]['arm']['all']['mae_deg'])<1.e-8
        print(role,res[role]['arm'],flush=True)
    check=val('aligned_held')['results']['candidate']['arm']
    mismatch=max(abs(m[t]-res['aligned']['arm'][k][t])for k,m in check.items()
                    for t in ['mae_deg','vs_command_mm','vs_future_mm'])
    assert mismatch<.0005 and sig(d['ids'])==result('indices')['split']['test']['sha']
    assert verify()
    write(name+'_held',dict(results=res,code=sha(Path(__file__)),max_reference_error=mismatch,locked=sha(DEST/'locked.json'),
        head=lock['head'],index=sig(d['ids']),testsha=val('test_z_recent')['hash'],at=clock(),station_ok=True))
    print('PASS TEST',flush=True)
if __name__=='__main__':evaluate()
