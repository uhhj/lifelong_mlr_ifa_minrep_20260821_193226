"""Losses only. Every trained model retains the original GMM and six-axis readout."""
from quality import *
def h(x):return (1+x.square()).sqrt()-1.
def response(net,b,ids):
    disp,_=b.h_predict(net,ids)
    def motion(v,d):
        x,y,z=v.unbind(1)
        return .48*h(x)+.91*h(z)+.35*h(F.relu(y+d))+.25*h(F.relu(z-1.))
    return (motion(disp[:,1],9.)+.38*motion(disp[:,0],3.4)+.42*motion(disp[:,2],9.2)).mean()
def compute(net,b,ids,times,settings):
    empty_gain,level_gain,simulate,distill,branch=settings
    mu,_,l=net.forward_fn(b.z[ids])
    cand=mu[:,:,:6]*b.u
    v=modal(mu,l)[:,:6]*b.u
    q=b.pose[ids]
    origin=xyz(q)
    incv=xyz(q+v)-origin
    x,y,z=incv.unbind(1)
    label=b.stage[ids]
    held=label==PULL
    miss=label==FREE
    settle=(label==CLOSE)|(label==OPEN)
    soft=held|miss|settle
    before=b.before[ids]
    goal=b.goal[ids]
    want=b.want[ids,:3]
    exposed=~soft
    # Preserve all natural motion, in particular approach and transport.
    cart=h((incv-want)*1.32)
    diff=h((v-before)*215.)
    keep=.68*cart.mean(1)+.39*diff.mean(1)+.29*diff.amax(1)+.18*diff[:,3]
    keep*=1.+.65*(label==APP)
    # Maintain the previous multimodal preference on unrelated stages.
    kl=F.kl_div(l.log_softmax(1),b.ref_logits[ids].softmax(1),reduction='none').sum(1)
    keep+=.63*kl+.30*h((mu[:,:,:6]-b.mu[ids])*14.).mean((1,2))
    # Strongly discourage lateral motion and both directions of tool tilt.
    transverse=h(x*1.8)+1.42*h(z*2.2)
    travel=.63*h(y-want[:,1])+.42*h(F.relu(y+.83*(-want[:,1])))
    joint=h((v-goal)*138.).mean(1)
    rot=(b.j[ids,3:]@(v-goal)[:,:,None]).squeeze(-1)
    pose=h(rot*89.).mean(1)
    rail=level_gain*transverse+travel+.41*joint+.32*pose
    # Supervise neutral arm intent on counterfactual release and low-load examples.
    neutral=h(incv*1.65).sum(1)+.68*h(y*2.)+.48*joint+.31*pose
    closing=.87*transverse+.8*cart[:,1]+.60*h(F.relu(-y-.18))+.27*pose
    group=b.groups[ids]
    mean=(group[:,:,None]*incv[:,None]).sum(0)/group.sum(0).clamp(min=1.)[:,None]
    drift=(h(mean[:,0]*1.4)+1.25*h(mean[:,2]*2.)).mean()
    # The non-selected modes can become the largest after a small visual change.
    pred=xyz(q[:,None]+cand)-origin[:,None]
    wt=.8*(l.detach()/1.72).softmax(1)+.2/cand.shape[1]
    comp=h(pred[:,:,0]*1.3)+1.27*h(pred[:,:,2]*1.5)
    comp=comp+.49*h(pred[:,:,1]-want[:,None,1])*held[:,None]+1.25*h(pred[:,:,1])*miss[:,None]
    affinity=(wt*comp).sum(1)
    total=distill*keep*exposed+rail*held+empty_gain*neutral*miss+closing*settle+branch*affinity*soft
    temporal=response(net,b,times)
    loss=total.mean()+.28*drift+simulate*temporal
    return loss,torch.stack([loss.detach(),temporal.detach(),(transverse*held).mean().detach(),
                       (neutral*miss).mean().detach(),(keep*exposed).mean().detach()])
