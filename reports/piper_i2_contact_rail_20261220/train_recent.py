"""Causal aperture conditioning and axial distillation. No change to the backbone."""
import train_rail as tr
from objective import *
from recent_input import RECENT
def pull_loss(net,b,ids,times,settings):
    # Keep the axial response of the teacher in perturbations of a genuine
    # pull. Every target is derived from training observations only.
    mu,_,l=net.forward_fn(b.z[ids])
    v=modal(mu,l)[:,:6]*b.u
    q=b.pose[ids]
    inc=xyz(q+v)-xyz(q)
    held=b.stage[ids]==PULL
    empty=b.stage[ids]==FREE
    base,terms=compute(net,b,ids,times,settings)
    goal=b.want[ids,:3]
    x,y,z=inc.unbind(1)
    retain=h((y-goal[:,1])*1.42)+.60*h(F.relu(y+.94*(-goal[:,1]))*1.95)
    stable=.65*h(z*1.68)+.72*h(F.relu(z)*2.)+.30*h(x*1.5)
    neutral=h(1.56*inc).sum(1)
    loss=base+(held*(3.25*retain+stable)+empty*neutral).mean()
    return loss,torch.cat([loss.detach()[None],terms[1:]])

def prepare():
    tr.FAMILY='recent'
    tr.PLANS={k:dict(mode=k,lr=3.2e-5,layers=3,loss=[1.9,1.72,1.08,3.35,.84]) for k in RECENT}
    deps=tr.dependencies
    tr.dependencies=lambda:dict(deps(),**{n:sha(OUT/n) for n in ['fine_input.py','recent_input.py','train_recent.py']})
    tr.compute=pull_loss
    tr.fit.__defaults__=(pull_loss,)
    assert val('recent_encoding')['station_ok']
    for s in ['train','val']:
        for k in RECENT:
            assert val('recent_encoding')['data'][s][k]['hash']==val(s+'_z_'+k)['hash']
if __name__=='__main__':
    prepare()
    if sys.argv[1]=='smoke':
        tr.smoke()
        assert val('scales_plan')['train']==val('recent_plan')['train']
    else:
        assert sys.argv[1]=='fit'
        tr.run()
