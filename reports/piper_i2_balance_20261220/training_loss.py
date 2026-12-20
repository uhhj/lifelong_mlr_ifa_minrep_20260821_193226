"""Costs for offline fine tuning of the unchanged action mixture. All labels are training-only."""
from contexts import *
from objective import h
from quality import audit
def response_loss(head,b,times,cfg):
    d,_=b.h_predict(head,times)
    def cost(u,dist):
        x,y,z=u.unbind(1)
        return (cfg['x']*(h(x)+.045*x.square())+h(z*1.24)+.16*z.square()+
             cfg['asym']*h(F.relu(-z)*1.65)+.55*h(F.relu(y+dist))+.31*F.relu(abs(z)-1.2).square())
    a=cost(d[:,1],11.)+.39*cost(d[:,0],4.0)+cfg['cmd']*cost(d[:,2],11.)
    return (a*torch.where(times<b.true_n,1.,.34)).mean()

def loss(head,b,ids,times,cfg):
    m,_,l=Chart(head,b,ids).forward_fn(b.z[ids])
    mode=modal(m,l)[:,:6]*b.u
    q=b.pose[ids]
    xyz0=xyz(q)
    dx=xyz(q+mode)-xyz0
    dh=mode-b.before[ids]
    jd=h(dh*210.).mean(1)+.54*h(dh*184.).amax(1)
    other=xyz(q[:,None]+m[:,:,:6]*b.u)-xyz0[:,None]
    x,y,z=dx.unbind(-1)
    dr=dx-b.old[ids]
    x0,y0,z0=dr.unbind(-1)
    # Preserve previous decisions for exposed movements, including later narrow
    # grasps when a low reading must not suppress the arm's natural motion.
    app=(b.stage[ids]==APP)
    lost=b.lossflag[ids]
    held=b.grip[ids]
    edge=b.clsflag[ids]
    opening=b.torelease[ids]
    close=(b.stage[ids]==CLOSE)
    rest=~(lost|held|edge)
    label=b.ref_logits[ids]
    kl=F.kl_div(l.log_softmax(1),label.softmax(1),reduction='none').sum(1)
    prior=h((m[:,:,:6]-b.mu[ids])*22.).mean((1,2))
    follow=1.52*h(x0*1.7)+1.02*h(y0*1.4)+1.25*h(z0*1.53)+jd+.75*prior+1.9*kl
    keep=follow*rest*cfg['keep']*(1.+app*1.25)
    # Retain the axial speed distribution rather than trading a pause for apparent accuracy.
    longitudinal=3.4*h(y0*1.53)+1.08*h(F.relu(y-.96*b.old[ids,1])*2.1)
    rail=longitudinal+1.69*h(x*2.3)+1.87*h(z*1.88)+.47*jd+.63*kl+.17*prior
    side=h(other[:,:,0]*1.38)+h(other[:,:,2]*1.32)
    wt=.68*(l.detach()/1.6).softmax(1)+.32/other.shape[1]
    rails=.4*(wt*side).sum(1)+opening*(cfg['edge']*h(x*2.8)+.85*h(z*2.15))
    settle=(.48*follow+.53*h(x*1.5)+.72*h(z*1.3)+.7*jd+1.55*kl)*edge
    # Center all alternative GMM components on neutral translations after a miss.
    # Minimize both tails independently and retain orientation at the current pose.
    no=h(dx*2.36).sum(1)+.35*dx.square().sum(1)+.29*h(mode*186.).mean(1)
    ne=h(other*1.78).sum(2)+.11*other.square().sum(2)
    alt=(ne*wt).sum(1)*.53+.27*ne.mean(1)+.2*ne.amax(1)
    neutral=no+cfg['push']*h(F.relu(y)*2.7)+cfg['side']*h(x*2.4)+cfg['modes']*alt
    normal=keep+held*rail+(held|edge)*rails+settle
    gap=cfg['empty']*lost*neutral
    seq=response_loss(head,b,times,cfg)
    total=(normal+gap).mean()+cfg['seq']*seq
    return total,torch.stack([u.detach()for u in [total,normal.mean(),gap.mean(),seq,(h(y0)*held).mean(),(app*abs(x0)).mean()]])

@torch.no_grad()
def report(head,b):
    m,_,l=rawhead(Chart(head,b),b.z)
    u=numpy(modal(m,l)[:,:6]*b.u)
    v=fk(b.q+u)[0]-b.loc
    before=b.before_mm[:,:3]
    g={}
    for tag,sel in [('empty',b.tests),('fake',b.allfree&(b.ty==AUG_OFF)),('post',b.transition),
       ('near_release',b.release&b.held),('opening',b.ok&(b.st==OPEN)),('natural',b.steady),
       ('paired',b.pairs),('historic',b.held&b.train),('pull',b.held&b.standard)]:
        r=v[sel]
        g[tag]=dict(audit(r),push=mean(r[:,1]>2),abs90=rnd(np.percentile(abs(r),90,axis=0)),
               abs99=rnd(np.percentile(abs(r),99,axis=0)),shift=mean(norms(r-before[sel])),
               mouth=max(0.,float(-before[sel,1].mean() + r[:,1].mean())))
    for tag,sel in [('app',b.near&b.natural),('variant',b.ty==AUG_NEAR),('close',b.ok&(b.st==CLOSE)),
                 ('late',b.later&b.natural),('small',b.later&b.natural&(b.width<9.))]:
        a,c=v[sel],before[sel]
        dist=norms(a-c)
        move=norms(c)>1.
        g[tag]=dict(n=len(a),shift=mean(dist),p95=float(np.percentile(dist,95)),x=mean(abs(a[:,0]-c[:,0])),
            same=mean((a[move]*c[move]).sum(1)>0),j4=mean(abs(np.degrees(u[sel,3]-numpy(b.before)[sel,3]))))
    g['response']=b.h_metrics(head)
    return g
def score(g):
    t=0.
    for tag,c in [('empty',.48),('fake',1.5),('post',1.23)]:
        a=g[tag]
        t+=c*(.59*a['norm']+.26*a['p90']+1.5*a['push']+1.3*a['strong']+.92*a['side']+.44*a['absolute'][0])
    for tag,c in [('natural',.77),('paired',.62),('historic',.67),('near_release',.76),('opening',.48)]:
        a=g[tag]
        t+=c*(1.14*a['absolute'][0]+.63*a['absolute'][2]+2.3*(1-a['straight'])+1.1*a['mouth']+.32*a['abs90'][0])
    for tag,c in [('app',2.1),('variant',.65),('close',.48),('late',.9),('small',.48)]:
        a=g[tag]
        t+=c*(.45*a['shift']+.13*a['p95']+.32*a['x']+1.4*(1.-a['same']))
    for tag,c in [('history',1.),('rest',.46)]:
        for k,p in [('three',.3),('six',1.),('cmd',.41)]:
            a=g['response'][tag][k]
            t+=c*p*(.35*a['x']+1.16*a['z']+2.1*a['down']+1.66*a['up']+2.15*(1.-a['direct'])+
             .59*a['slow']+.22*max(0.,(5. if k=='three'else 13.)-a['move']))
    return float(t)
def brief(r):
    a=r['response']['history']['six']
    return rnd([score(r),r['empty']['norm'],r['post']['norm'],r['app']['shift'],r['late']['shift'],
               r['natural']['strong'],a['down'],a['up'],a['direct'],a['move']],4)
