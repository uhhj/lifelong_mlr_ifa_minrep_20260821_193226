"""Vectorized teacher precomputation. Use exact single-window decoding separately for field replay."""
from parent import *
from sustain_predictor import geometry,rotation,signal

class Batched:
    def __init__(self):
        self.single=Experts()
    @torch.no_grad()
    def pair(self,visual,history):
        a=self.single.m
        net=a.core.net
        v=to(visual).view(-1,8,2,512)
        h=to(history)
        w=h.clone()
        w[:,:,6]=signal(h[:,:,6]*1000.,a.meta['coordinate'],a.meta['scale'])
        y=torch.cat([h,w],0)
        n=len(h)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            layer=net.state_encoder(y)*a.gain+a.bias
            tokens=torch.cat((a.z[:,None,None].expand(n*2,8,1,-1),v.repeat(2,1,1,1),layer[:,:,None]),2)
            z=torch.cat([net.temporal_transformer.forward(part)[:,-4].float() for part in tokens.flatten(1,2).split(32)])
        hist=history.astype(float)
        g=geometry(hist,a.sensor['constants'],(12.7,3.76,1.02,10.))
        ctx=z[n:]+torch.as_tensor(g@a.matrix[:g.shape[1]],device=z.device,dtype=z.dtype)
        def decode(head,feat):
            mu,_,r=head.head.forward_fn(feat)
            mix=(r-r.logsumexp(1,keepdim=True)).argmax(1)
            return arr(mu[torch.arange(n),mix,:6])*a.units
        st=decode(self.single.head,z[:n])
        su=decode(net.policy_head,ctx)
        q=hist[:,-1,:6]
        jac=((pos(q[:,None]+np.eye(6)[None]*1.e-5)-pos(q)[:,None])/1.e-5).transpose(0,2,1)
        R=rotation(jac,a.meta['axis'],np.asarray(a.meta['reference'],float))
        u=q+st
        x=q+np.einsum('ijk,ik->ij',R,su)
        if not hasattr(self,'tested'):
            ids=np.linspace(0,n-1,12,dtype=int)
            aa,bb,cc=self.single.pair(visual[ids],history[ids])
            self.tested=[max(np.linalg.norm(pos(aa)-pos(u[ids]),axis=1)),
                max(np.linalg.norm(pos(bb)-pos(x[ids]),axis=1)),float(abs(cc-z[ids].cpu()).max())]
            log('spot FK max mm, max latent difference',self.tested)
        return u,x,z[:n].cpu()

if __name__=='__main__':
    seed(921);audit()
    start=time.time();log('vectorized preparation')
    arm=Batched()
    jaw=FrozenJaw()
    for sp in sys.argv[1:]:
        compute(sp,arm,jaw)
    log('PASS',round(time.time()-start,1))
