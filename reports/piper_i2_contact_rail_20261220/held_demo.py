"""A separately locked check on the original eight demonstration episodes."""
from replay_current import *
from local_axes import AXES,LOCAL,convert as turn
from study import Samples
import scaled_input as encoding
from recent_input import Recent
def errors(pred,d,ref,fut,ok):
    q=d['q'][:,:6];a=d['u'][:,:6]
    p=q+pred
    x=fk(p)[0];cmd=fk(a)[0]
    gap=np.linalg.norm(x-cmd,axis=1)
    lead=np.linalg.norm(x-fk(q)[0]-fut,axis=1)
    change=np.linalg.norm(x-ref,axis=1)
    def metrics(m):
        g=m&ok
        return dict(n=int(m.sum()),active=int(g.sum()),
           mae_deg=float(abs(np.degrees(p[m]-a[m])).mean()),
           vs_command_mm=float(gap[m].mean()),vs_future_mm=float(lead[g].mean()),
           shift_mm=float(change[m].mean()))
    b=d['phase']
    return dict(arm={k:metrics(m)for k,m in [('all',b>=0),('approach',b==0),('handle',b==1),('after',b>=2)]},
                 episodes=[metrics(d['group']==i)for i in range(8)])
@torch.inference_mode()
def run(name):
    prep()
    locked=val('locked')
    ck=rep.checkpoint(name)
    assert name==locked['choice'] and val(name+'_done')['weight']==locked['head']
    enc,method={**AXES,**LOCAL}.get(ck['mode'],(ck['mode'],None))
    assert enc in RECENT
    sp='test'
    d,cache=natural(sp)
    net=model()
    b=load_bank(sp)
    original=Samples(sp,net.policy_head)
    ix=np.flatnonzero(original.nat)
    assert torch.equal(b['original'].cuda(),original.z[ix]) and len(b['original'])==len(d['q'])==len(ix)==3321
    assert np.array_equal(ix,np.arange(3321)) and abs(original.q[ix]-d['q'][:,:6]).max()<1.e-5
    key=sp+'_z_'+enc
    if not (OUT/(key+'.json')).exists():
        encoding.MODES.update(RECENT)
        encoding.build(Recent(net),sp,[enc])
    q=d['q'][:,:6]
    fut=numpy(original.info['step'])[ix,:3]
    ok=original.good[ix]
    res={}
    for lab in ['rail','candidate']:
        if lab=='candidate':
            net.policy_head.load_state_dict(ck['model'])
            z=cache_z(sp,enc).cuda()
        else:z=original.z[ix]
        mu,_,l=rawhead(net.policy_head,z)
        delta=numpy(modal(mu,l)[:,:6]*original.u)
        if method and lab=='candidate':delta=turn(q,delta,method)
        if lab=='rail':ref=fk(q+delta)[0]
        res[lab]=errors(delta,d,ref,fut,ok)
        print(lab,res[lab]['arm'],flush=True)
    check=priv('centered_test')['results']['candidate']['arm']
    maximum=max(abs(m[t]-res['rail']['arm'][k][t])for k,m in check.items()
                    for t in ['mae_deg','vs_command_mm','vs_future_mm'])
    print('prior error',maximum,flush=True)
    assert maximum<.0005
    assert clean()
    save(name+'_held',dict(results=res,code=sha(Path(__file__)),max_difference=maximum,
      input_sha=val(key)['hash'],head=locked['head'],index=sig(d['ids']),at=clock(),station_ok=clean()))
    print('PASS TEST',flush=True)
if __name__=='__main__':run(sys.argv[1])
