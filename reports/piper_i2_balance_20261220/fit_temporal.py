"""Pair six-step estimates of command change and observed response.
Current policies see only normal archived measurements, never a loss label."""
from fit_disturbed import *
from sequence_data import dataset
from response_data import Response
from types import SimpleNamespace
class SeqBank(Disturbed):
    def augment(self):
        super().augment()
        b=dataset(self.sp)
        self.aux=b
        self.total_aux=len(b['h'])
        self.old_aux=int((b['kind']==0).sum())
        self.sel=torch.arange(self.total_aux,device=GPU)
        self.term=SimpleNamespace(h_zero=b['zero'].cuda().float(),h_obs=b['weights'].cuda().float(),
          h_free=b['paired'].cuda().float(),h_step=np.deg2rad(24.)*b['interval'].cuda().float().clamp(0.,.05),h_limits=self.h_limits)
        self.term.h_free=.74*self.term.h_free+.26*b['free'].cuda().float()
        q=numpy(b['h'][:,0,:,-1,:6].reshape(-1,6)).astype(float)
        m=calibrated(jacobian(q)[:,:3],'aligned')
        self.aux_R=gpu(m).view(-1,6,6,6).float()
        self.aux_q=gpu(q).float().view(-1,6,6)
        self.select_input('base')
    def select_input(self,mode):
        super().select_input(mode)
        if not hasattr(self,'aux') or getattr(self,'aux_mode',None)==mode:return
        q=self.aux['h'].clone().reshape(-1,8,7)
        q[:,:,6]*=.001
        v=self.aux['z'].reshape(-1,512).cuda()
        self.aux_z=torch.cat([condition(a,h,mode)for a,h in zip(v.split(16384),q.split(16384))]).reshape(-1,2,6,512)
        self.aux_mode=mode
    def draws(self,steps):
        ids,ix=super().draws(steps)
        gen=torch.Generator().manual_seed(161719)
        early=torch.randint(0,self.old_aux,(steps,16),generator=gen)
        full=torch.randint(self.old_aux,self.total_aux,(steps,48),generator=gen)
        out=torch.cat([ix,early.cuda(),full.cuda()],1)
        self.schedule.update(old_sequences=hash_arr(ix),sequential=hash_arr(out),paired_steps=64,
                              pairs_available=self.total_aux,old_pairs=self.old_aux)
        return ids,out
    def path(self,net,ids):
        z=self.aux_z[ids].reshape(-1,512)
        m,_,l=net.forward_fn(z)
        val=(modal(m,l)[:,:6]*self.u).view(-1,2,6,6)
        moves=(self.aux_R[ids,None]*val[...,None,:]).sum(-1)
        batch=ids[:,None].expand(-1,2).reshape(-1)
        out,_=Response.h_roll(self.term,moves.reshape(-1,6,6),batch)
        return out.reshape(-1,2,3,3)
def train_cost(head,b,ids,times,cfg):
    base,diag=after_loss(head,b,ids,times[:96],cfg)
    chosen=times[96:]
    paths=b.path(head,chosen)
    loaded,missing=paths.unbind(1)
    def vis(x,depth):
        a,d,e=x.unbind(1)
        return .42*h(a)+1.25*h(e*1.42)+.18*e.square()+.49*h(F.relu(-e-.7)*1.67)+.79*h(F.relu(d+depth))
    def radius(x,skew=0.):
        a,d,e=x.unbind(1)
        return .52*h(a)+.48*h(e)+1.38*h(d*1.28)+skew*h(F.relu(d)*1.47)+.05*d.square()
    hold=vis(loaded[:,1],10.7)+.29*vis(loaded[:,0],3.5)+.25*vis(loaded[:,2],11.)
    off=cfg['way']*radius(missing[:,2],cfg['brake'])+radius(missing[:,1])+.26*radius(missing[:,0])
    a=(hold*cfg['carry']+off*cfg['stop']).mean()
    total=base+a
    return total,torch.cat([total.detach()[None],diag[1:],a.detach()[None]])
def design_trajectory(feature,**updates):
    opts=dict(empty=4.85,modes=1.68,lr=3.95e-5,seq=.26,asym=.25,cmd=.17,x=.16,
              retain=4.15,vertical=.0,orig=1.,zloss=2.5,priorx=5.4,keep=6.3,side=1.45,push=.86,
              way=1.06,brake=.44,carry=.62,stop=.52)
    return plan(feature,**dict(opts,**updates))
SPLANS={
 'joint':design_trajectory('aperture'),
 'static':design_trajectory('aperture',carry=.20,seq=.05,stop=.8,way=1.65,brake=.78,retain=6.16),
 'slide':design_trajectory('aperture',carry=.76,stop=.84,way=.68,brake=.16,seq=.12),
 'swing':design_trajectory('aperture',vertical=.58,orig=.62,carry=.53,stop=.62),
 'mutual':design_trajectory('travel',carry=.67,stop=.77,way=1.35),
 'pair':design_trajectory('width',vertical=.6,orig=.67,carry=.47,stop=.6,way=1.7)}
SEQDEPS=ADDITIONAL+['temporal.json','sequence_data.py','fit_temporal.py']
if __name__=='__main__':train('paired',SPLANS,SeqBank,train_cost,SEQDEPS)
