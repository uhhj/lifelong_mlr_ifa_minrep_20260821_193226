"""Add past/current signals inside the existing input dimensionality of the six-axis GMM."""
from fit_balance import *
from observation import condition,GAINS
class States(Context):
    def select_input(self,mode):
        if mode=='base':
            self.z=self.teacher_z
            return
        if not hasattr(self,'input_cache'):self.input_cache={}
        if mode not in self.input_cache:
            h=self.b['h'].clone()
            h[:,:,6]*=.001
            seq=[condition(z,a,mode) for z,a in zip(self.teacher_z.split(16384),h.split(16384))]
            x=torch.cat(seq,0)
            assert x.shape==self.teacher_z.shape and torch.isfinite(x).all()
            self.input_cache[mode]=x
        self.z=self.input_cache[mode]
def anchor(head,b,ids,times,cfg):
    loss0,ts=loss(head,b,ids,times,cfg)
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    mode=modal(m,l)[:,:6]*b.u
    q=b.pose[ids]
    xyz0=xyz(q)
    dx=xyz(q+mode)-xyz0
    rest=b.grip[ids]
    a=F.kl_div(l.log_softmax(1),b.ref_logits[ids].softmax(1),reduction='none').sum(1)
    delta=(mode-b.before[ids])*208.
    # Cross-axis posture influences the original per-joint dispatch and response.
    # Distill joint motion, including the unselected modes, on held examples.
    jd=h(delta).mean(1)+.48*h(delta).amax(1)
    other=h((m[:,:,:6]-b.mu[ids])*31.).mean((1,2))
    fidelity=jd+1.05*a+.56*other+.77*h((dx[:,0]-b.old[ids,0])*1.5)
    gain=cfg['retain']
    val0=loss0+(gain*rest*fidelity).mean()
    return val0,torch.cat([val0.detach()[None],ts[1:]])
def design(name,**updates):
    base=dict(lr=3.2e-5,features=name,seq=1.26,asym=.27,x=.27,cmd=.21,
           side=1.31,edge=1.9,push=1.25,empty=3.35,modes=1.45,retain=2.65)
    return cfg(**dict(base,**updates))
PLANS={
 'grip':design('width'),
 'shape':design('shape'),
 'depth':design('depth'),
 'travel':design('travel'),
 'light':design('light',lr=2.6e-5,retain=3.25),
 'observe':design('aperture',retain=3.7,empty=4.3,seq=.93,lr=3.7e-5)}
EXTRA=['features_fit.py','observation.py','statistics_fit.py','statistics.json']
if __name__=='__main__':train('features',PLANS,States,anchor,EXTRA)
