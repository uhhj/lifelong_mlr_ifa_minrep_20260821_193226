"""Training-only drift compensation using the historical response and recent travel.
Inference still uses exactly the existing GMM and continuous 8-frame observation.
No low-width test, control flag or override enters the prediction path.
"""
from fit_pose import *
def drift_loss(head,b,ids,times,cfg):
    base,parts=after_loss(head,b,ids,times,cfg)
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    q=b.pose[ids]
    xyz0=xyz(q)
    u=modal(m,l)[:,:6]*b.u
    v=xyz(q+u)-xyz0
    x,y,z=v.unbind(1)
    d=v-b.old[ids]
    k=cfg['surface']
    drift=cfg['scaled']*b.hint[k][ids]-cfg['center']*b.mi[k]
    # Interpolate the local fit and the smoother, marginal lag target.
    # Distances came only from old training samples. All operations below
    # belong to the loss and have no analogue in the live policy.
    dep=cfg['pooled']*b.direction[ids]
    dz=b.speed[ids,2]
    follow=cfg['lag']*1.7*torch.tanh(dz/1.7)
    label=1.35*torch.tanh((drift+dep+follow)/1.35)
    err=z-label-cfg['inherited']*b.old[ids,2]
    held=b.grip[ids];miss=b.lossflag[ids]
    cost=h(err*4.25)+.41*err.square()
    plane=h(d[:,0]*2.91)+.73*h(d[:,1]*2.38)
    other=xyz(q[:,None]+m[:,:,:6]*b.u)-xyz0[:,None]
    # Emphasize wrong-direction outliers, including infrequent components.
    # Paired motion observations train a smooth estimate of the coast phase.
    vy=torch.tanh(b.speed[ids,1]/4.7)
    g=cfg['coast']*vy
    delta=y-g
    mix=other[:,:,1]-g[:,None]
    tight=(.68*mix.square().mean(1)+.22*mix.square().amax(1)+.25*other[:,:,0].square().mean(1))
    idle=h(x*4.1)+h(delta*5.)+.9*h(z*3.5)+.75*x.square()+.82*delta.square()
    def bias(a,mask):return h((a*mask).sum()/mask.float().sum().clamp(min=1.)*5.7)
    signed=bias(err,held)+.67*bias(d[:,0],held)+cfg['push_center']*bias(delta,miss)+.72*bias(x,miss)
    total=base+.64*signed+((cfg['plane']*plane+cfg['depth_cost']*cost)*held+
            (cfg['still']*idle+cfg['tails']*tight)*miss).mean()
    return total,torch.cat([total.detach()[None],parts[1:],signed.detach()[None]])
def transport(mode,**changes):
    d=dict(surface='coupled',scaled=1.21,center=1.3,depth_cost=10.6,pooled=.34,lag=.12,
          still=4.2,coast=.02,tails=1.32,push_center=2.3)
    return settings(mode,**dict(d,**changes))
TPLANS={
  'velocity':transport('localpose'),
  'lag':transport('localpose',lag=.22,coast=.12,pooled=.67,scaled=1.08,center=1.14,tails=2.1),
  'history':transport('spatial',lag=.17,coast=.09,pooled=.28,still=6.2,tails=3.2,plane=7.1),
  'course':transport('jointpose',surface='hybrid',lag=.11,coast=.06,pooled=.48,scaled=1.38,center=1.39,tails=2.5),
  'balance':transport('moment',lag=.19,pooled=.82,scaled=1.1,center=1.23,coast=.02,plane=7.75),
  'tune':transport('localpose',lag=0.,pooled=0.,scaled=1.24,center=1.32,coast=.11,
       depth_cost=11.6,still=8.2,tails=4.5,push_center=4.6)}
TDEPS=PDEPS+['fit_transport.py']
if __name__=='__main__':train('transport_fit',TPLANS,ResponseLabels,drift_loss,TDEPS)
