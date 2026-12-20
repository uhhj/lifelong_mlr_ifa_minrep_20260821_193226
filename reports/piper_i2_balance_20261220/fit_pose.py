"""Fit the original action head against training-only multivariate response labels."""
from fit_ridge import *
import smooth_fit as surface
from pose_input import embed
features_fit.condition=embed
class ResponseLabels(Center):
    def augment(self):
        super().augment()
        bank=result('radial')['fit']
        j=np.flatnonzero(self.held)
        f=surface.feature(self)[j]
        self.hint={}
        self.mi={}
        for key in ['coupled','hybrid','local']:
            for row in bank:
                if row['key']!=key or row['alpha']!=24.:continue
                out=np.zeros(len(self.q))
                for sl in range(0,len(j),3072):
                    sel=slice(sl,sl+3072)
                    out[j[sel]]=surface.radial(f[sel],key)@row['coefs']
                self.hint[key]=gpu(out).float()
                self.mi[key]=float(self.hint[key][self.realheld].mean())
        self.wrist=gpu(self.q[:,5]).float()
    def select_input(self,mode):
        if mode==getattr(self,'current_mode',None):return
        self.input_cache={}
        # Convert training widths from mm to metres just as the official observation code does.
        if mode=='base':self.z=self.teacher_z
        else:
            h=self.b['h'].clone()
            h[:,:,6]*=.001
            self.z=torch.cat([features_fit.condition(z,x,mode)for z,x in zip(self.teacher_z.split(16384),h.split(16384))])
            assert self.z.shape==self.teacher_z.shape and torch.isfinite(self.z).all()
        self.current_mode=mode
def pose_loss(head,b,ids,times,cfg):
    value,t=after_loss(head,b,ids,times,cfg)
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    u=modal(m,l)[:,:6]*b.u
    q=b.pose[ids]
    v=xyz(q+u)-xyz(q)
    d=v-b.old[ids]
    k=cfg['surface']
    target=cfg['scaled']*b.hint[k][ids]-cfg['center']*b.mi[k]
    # Regress the correction, without copying a particular demonstration.
    # Robustly regularize far-tail labels and avoid a constant upward bias.
    target=1.37*torch.tanh(target/1.37)
    vertical=v[:,2]-cfg['inherited']*b.old[ids,2]-target
    held=b.grip[ids];free=b.lossflag[ids]
    cost_z=h(vertical*4.35)+.35*vertical.square()
    x,y,z=v.unbind(1)
    horiz=h(d[:,0]*2.85)+.72*h(d[:,1]*2.4)
    neutral=.96*h(x*3.8)+h(y*4.15)+.81*h(z*3.6)+.36*x.square()+.47*y.square()
    def signed(x,mask):
        return h((x*mask).sum()/mask.float().sum().clamp(min=1.)*5.8)
    bias=cfg['push_center']*signed(y,free)+.74*signed(x,free)+signed(vertical,held)+.65*signed(d[:,0],held)
    extra=(held*(cfg['depth_cost']*cost_z+cfg['plane']*horiz)+free*cfg['still']*neutral).mean()
    out=value+extra+.64*bias
    return out,torch.cat([out.detach()[None],t[1:],extra.detach()[None]])
def settings(obs,**changes):
    opt=dict(empty=4.8,modes=1.45,lr=4.3e-5,seq=.09,cmd=.14,x=.20,asym=.11,
        vertical=0.,orig=1.,zloss=.07,priorx=1.76,keep=6.4,retain=2.21,push=1.42,side=1.33,
        still=2.3,plane=6.55,depth_cost=9.9,scaled=1.04,center=1.12,inherited=.9,
        surface='coupled',push_center=2.15)
    return plan(obs,**dict(opt,**changes))
POSEPLANS={
 'tangent':settings('spatial'),
 'height':settings('jointpose',surface='hybrid',scaled=1.48,center=1.42,depth_cost=10.33),
 'spatial':settings('localpose',surface='coupled',scaled=1.24,center=1.32,depth_cost=11.6),
 'vertex':settings('steady',surface='local',scaled=1.58,center=1.72,depth_cost=9.65),
 'settle':settings('subtle',surface='hybrid',scaled=.88,center=1.07,inherited=.78),
 'moment':settings('moment',surface='coupled',scaled=1.53,center=1.39,plane=8.35)}
PDEPS=RDEPS+['pose_input.py','fit_pose.py','derivatives.py','smooth_fit.py','radial.json']
if __name__=='__main__':train('pose_fit',POSEPLANS,ResponseLabels,pose_loss,PDEPS)
