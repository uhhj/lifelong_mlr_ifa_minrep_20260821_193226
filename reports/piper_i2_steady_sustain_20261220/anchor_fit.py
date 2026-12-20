"""Preserve A23 on demonstrated cases. Distill the original positive evidence and train hard negatives."""
from fit_offset import *
import fit_offset as origin
# The calibration task and epoch count are unchanged. Reduce the weight of
# positive synthetic examples as classification targets; use logit distillation.
SET={'anchor':(2.,.23,.02),'light':(4.,.08,.0),'paired':(2.2,.25,.14)}
class Anchored(Data):
    def loss(self,m,i,name):
        x,k,y=self.x[i],self.k[i],self.y[i]
        base=margin(self.z[i])
        coeff,aux=m(x)
        dx=coeff[:,0]+(coeff[:,1:]*self.h[i]).sum(-1)
        s=dx+base
        kp,cls,vs=SET[name]
        early=self.eligible[i].float()
        # Symmetric anchors on positive demonstrations; penalize closing before
        # the demonstrated switch. No rule is placed after the learned head.
        soft=(torch.sigmoid(s)-torch.sigmoid(base)).square()
        nat=kp*(dx.square()*.48+4.*soft)
        natural=nat*(1.15-.15*early)+.9*early*(1.-y.float())*F.softplus(s+1.5)
        # If a plausible positive is already handled by the original classifier,
        # leave it alone; minimize excess confidence on displaced counterfactuals.
        val=F.softplus(1.6+s)+.16*F.softplus(dx+3.)+.0018*dx.square()
        keep=.23*dx.square()+1.3*soft+cls*F.softplus(1.-s)
        synthetic=torch.where(y.bool(),keep,val)
        semantic=F.cross_entropy(aux,y,reduction='none')
        item=torch.where(k>=0,synthetic,natural)+vs*semantic*((k>=0)&(k<7))+.0002*coeff.square().mean(-1)
        return item.mean(),torch.stack([item[:108].mean(),item[108:].mean(),dx.abs().mean()]).detach()
if __name__=='__main__':
    origin.CONFIGS.update(SET)
    origin.Data=Anchored
    if "--smoke" in sys.argv:
        origin.save=lambda name,obj:save("anchor_smoke.json",obj)
    origin.train(sys.argv[1],'--smoke'in sys.argv)
