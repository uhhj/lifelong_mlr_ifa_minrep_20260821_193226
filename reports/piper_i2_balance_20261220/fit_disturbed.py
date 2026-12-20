"""Learn from replicated handle contexts and the previous response, offline only."""
from features_fit import *
import augmented,contexts
from learn_response import teacher
from transition_bank import POST
contexts.post_z=railset.cache_z=augmented.tokens
railset.load_bank=augmented.bank
class Disturbed(States):
    def augment(self):
        self.more=numpy(self.b['variant'])>=30
        self.inertial={k:teacher(self,k)for k in (7,13,22)}
        self.realheld=gpu(self.held&(self.ty<=1))
    def draws(self,steps):
        ids,t=super().draws(steps)
        blocks=[ids]
        for k,(pool,n,tag)in enumerate([(self.more,64,'augmented_release'),(self.more&self.anti,46,'miss_tails')]):
            blocks.append(resample(pool,steps,n,124+k))
            self.schedule['pools'].append([tag,int(pool.sum()),n])
        ids=torch.cat(blocks,1)
        self.schedule.update(batch=ids.shape[1],samples=hash_arr(ids))
        return ids,t

def after_loss(head,b,ids,times,cfg):
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    step=modal(m,l)[:,:6]*b.u
    q=b.pose[ids]
    xyz0=xyz(q)
    dx=xyz(q+step)-xyz0
    delta=(step-b.before[ids])*261.
    x,y,z=dx.unbind(-1)
    inc=dx-b.old[ids]
    a,d,e=inc.unbind(1)
    mask=b.stage[ids]
    held=b.grip[ids]
    lost=b.lossflag[ids]
    other=~(held|lost)
    opening=b.torelease[ids]
    # Keep ordinary movements and the mode controlling each posture close to the parent.
    kl=F.kl_div(l.log_softmax(1),b.ref_logits[ids].softmax(1),reduction='none').sum(1)
    otherm=h((m[:,:,:6]-b.mu[ids])*30.).mean((1,2))
    joint=h(delta).mean(1)+.6*h(delta).amax(1)
    dist=joint+.75*otherm+1.7*kl
    retain=(1.48*h(a*1.9)+h(d*1.67)+1.18*h(e*1.73)+dist)*cfg['keep']*(1.+1.42*(mask==APP))
    # The six-step sensitivity is used to form training targets, with a paired
    # history control for genuine old cases. No run-time lookup or output offset.
    lab=b.inertial[cfg['curve']][ids]*cfg['vertical']
    z0=b.old[ids,2]
    vertical_lab=lab+cfg['orig']*z0
    vertical=h((z-vertical_lab)*3.45)+.15*h(z*1.45)
    horizontal=cfg['priorx']*h(a*2.6)+.39*h(x*1.8)
    axial=3.5*h(d*2.)+.8*h(F.relu(y-.97*b.old[ids,1])*2.)
    preserve=cfg['retain']*dist+horizontal+axial+cfg['zloss']*vertical
    hold=preserve+opening*(.72*h(x*2.2)+.38*h(z*1.9))
    edge=opening*other*(h(x*2.)+.41*h(z*1.76))
    alternatives=xyz(q[:,None]+m[:,:,:6]*b.u)-xyz0[:,None]
    av=h(alternatives*2.38).sum(2)+.092*alternatives.square().sum(2)
    w=(l.detach()/1.94).softmax(1)
    # Teach low-width held contexts to keep the new target close to the tool.
    # Penalize both signs and all mixture components including less likely ones.
    free=h(dx*2.55).sum(1)+.22*dx.square().sum(1)+.39*h(step*282.).mean(1)
    free=free+cfg['push']*h(F.relu(y)*2.66)+cfg['side']*h(x*2.5)
    free=free+cfg['modes']*(.4*(av*w).sum(1)+.38*av.mean(1)+.22*av.amax(1))
    seq=response_loss(head,b,times,cfg)
    total=(other*retain+held*hold+edge+cfg['empty']*lost*free).mean()+cfg['seq']*seq
    return total,torch.stack([v.detach()for v in [total,(other*retain).mean(),(lost*free).mean(),
        (held*hold).mean(),seq,(held*abs(a)).mean(),(held*abs(e)).mean()]])
def plan(obs,**kw):
    choices=dict(features=obs,keep=5.2,seq=.58,cmd=.25,x=.24,asym=.22,side=1.31,
        push=.73,empty=3.15,modes=1.19,retain=1.78,curve=7,vertical=1.15,priorx=3.19,
        zloss=2.75,orig=.33,lr=3.8e-5)
    return cfg(**dict(choices,**kw))
DPLANS={
  'cover':plan('aperture',vertical=.0,orig=1.,zloss=1.8),
  'profiled':plan('depth'), 'drift':plan('shape'),
  'hinge':plan('travel',vertical=1.48,zloss=4.5,retain=1.2),
  'tact':plan('aperture',empty=5.1,modes=1.85),
  'weight':plan('width',curve=13,vertical=1.63,zloss=4.5,side=1.55,push=1.15)}
ADDITIONAL=EXTRA+['augmented.py','disturbed.json','learn_response.py','training_response.json','fit_disturbed.py']
if __name__=='__main__':train('disturbed_fit',DPLANS,Disturbed,after_loss,ADDITIONAL)
