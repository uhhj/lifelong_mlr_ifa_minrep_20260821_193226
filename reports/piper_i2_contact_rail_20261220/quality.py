"""Common validation only. The six designated recordings are excluded."""
from railset import *
def audit(v):
    x,y,z=v.T
    return dict(n=len(v),mean=rnd(v.mean(0)),absolute=rnd(abs(v).mean(0)),down=mean(z<-2),up=mean(z>2),
          side=mean(abs(x)>2),strong=mean(y<-2),straight=mean((y<-2)&(abs(x)<2)&(abs(z)<2)),
          drag=mean(np.maximum(-y,0.)),norm=mean(norms(v)),p90=float(np.percentile(norms(v),90)))
@torch.no_grad()
def compare(net,b):
    mu,_,l=rawhead(net,b.z)
    p=numpy(modal(mu,l)[:,:6]*b.u)
    dx=fk(b.q+p)[0]-b.loc
    before=b.before_mm[:,:3]
    goal=numpy(b.want)[:,:3]
    t=b.st
    prime=b.ty==FIELD
    box={}
    for key,m in [('settle',b.ok&(t==CLOSE)),('release',b.ok&(t==OPEN)),('kept',b.steady),
                  ('historic',prime&b.held),('empty',b.tests),('miss',b.empty&(b.ty==AUG_OFF)&(b.age>1)),
                  ('before',b.empty&(b.age==1)),('paired',b.pairs&(b.age>1)),
                  ('early',b.empty&(b.age>=2)&(b.age<=3)),('demo',b.steady&b.standard)]:
        box[key]=audit(dx[m])
    pos=dx[b.pairs&(b.age>1)]
    neg=dx[b.empty&(b.ty==AUG_OFF)&(b.age>1)]
    assert len(pos)==len(neg)
    box['pair_both']=mean((pos[:,1]<-2)&(norms(neg)<2.))
    box['pair_axial']=mean(neg[:,1]-pos[:,1])
    diff=norms(dx-before)
    raw=numpy(b.before)
    for name,m in [('approach',b.near&b.natural),('test_offset',(b.ty==AUG_NEAR)),
       ('after',b.later&b.natural),('late_small',b.later&b.natural&(b.width<9.))]:
        v=dx[m];u=before[m];move=norms(u)>1
        dg=abs(np.degrees(p[m]-raw[m]))
        box[name]=dict(n=len(v),shift=mean(diff[m]),p95=float(np.percentile(diff[m],95)),
            positive=mean(v[:,1]>0),forward=mean((v[move]*u[move]).sum(1)>0),
            j4=float(np.percentile(dg[:,3],95)),peak_axis=mean(dg.max(1)),same=mean((v[:,0]*u[:,0])>0))
    box['history']=b.h_metrics(net)
    return box
def score(v):
    # Signed elevation and downward deviations are both costly.
    def vertical(d):
        return d['absolute'][0]*.56+d['absolute'][2]*.89+.6*d['up']+.8*d['down']+.38*d['side']
    acc=0.
    for tag,w in [('kept',.8),('historic',.7),('paired',.82)]:
        g=v[tag]
        acc+=w*(vertical(g)+2.4*(1-g['straight'])+.24*max(0,5.-g['drag']))
    for tag,w in [('miss',.82),('early',.44),('empty',.55)]:
        g=v[tag];acc+=w*(.68*g['norm']+.17*g['p90']+.6*g['drag']+2.*g['strong'])
    acc+=2.4*(1.-v['pair_both'])
    for tag,w in [('approach',1.55),('test_offset',.51),('after',.84),('late_small',.25)]:
        g=v[tag];acc+=w*(.48*g['shift']+.095*g['p95']+1.75*(1-g['forward'])+.15*g['peak_axis']+.13*g['j4'])
    for tag,w in [('release',.63),('settle',.44)]:
        d=v[tag];acc+=w*(.38*d['norm']+.44*d['drag']+.35*vertical(d))
    for mode,w in [('history',.89),('rest',.43)]:
        for stage,m in [('six',1.),('cmd',.48),('three',.33)]:
            d=v['history'][mode][stage]
            acc+=w*m*(.45*d['x']+.89*d['z']+1.28*d['up']+1.34*d['down']+.43*d['side']+
                     1.9*(1-d['direct'])+.17*max(0,(4 if stage=='three'else 10)-d['move']))
    return float(acc)
def brief(v):
    return rnd([score(v),v['empty']['drag'],v['miss']['strong'],v['paired']['straight'],
         v['history']['history']['six']['up'],v['history']['history']['six']['down'],
         v['approach']['shift'],v['after']['shift']],4)
