"""Separation-paired supervision in the existing fifth head, with no inference branches.
Construct both loaded and unloaded samples from the SAME demonstrations and the SAME visual context.
All synthetic ranges, speed factors and labels below are training operations."""
from fit5 import *
import fit5 as engine
from eval5 import evaluate
BASE=engine.population
RECIPE={'pair':(1.,1.,.95,1.),'glide':(.75,1.,.7,1.),'taper':(.70,.65,.6,.7),'align':(.9,.8,.85,.9)}
def paired(b,idx,rng,ratio,shrink,offer,velocity):
    g=b['goal'][b['ep'][idx]];n=len(g)
    source=b['prev'][idx].copy()
    noise=rng.normal(0.,[15,14,9,4,4,3],(n,6))
    off=g+noise
    use=rng.uniform(0.,1.,(n,1))
    h=(use*off+(1-use)*source[:,2])[:,None,:]
    h=h+rng.normal(0.,[2.,2.,2.,1.,1.,1.],(n,1,6))*np.linspace(-1.,0.,3)[None,:,None]
    goal=g.copy();goal[:,1]+=rng.normal(0.,5.,n)
    base=b['base'][idx].copy();prior=b['scores'][idx].copy();v=b['visual'][idx].copy()
    swap=rng.random(n)<.48
    j=np.roll(idx,n//2)
    base[swap]=b['base'][j[swap]];prior[swap]=b['scores'][j[swap]]
    orig=np.ones(n,int)
    # Use advances from observed successful early departures as targets.
    moving=np.flatnonzero(b['valid']&(b['phase']==2)&(b['teacher'][:,2]>3.))
    rv=b['teacher'][rng.choice(moving,n)].copy()
    v0=np.median(b['teacher'][moving],0)
    positive=(.18*rv+.82*v0)*np.array([.14,.18,.49,.15,.15,.15])*ratio
    # Build paired slow, partial and completed openings. The elapsed command age is not an input.
    g0=rng.uniform(32.,37.,(n,1))
    a=np.linspace(0.,1.,8)[None]**rng.uniform(.35,2.1,(n,1))
    xf=rng.uniform(.0,1.,(n,1));ss=rng.uniform(.0,1.,(n,1))
    ini=g0+(rng.uniform(49.,50.5,(n,1))-g0)*xf
    w=ini-(ini-g0)*ss*(1.-a)
    complete=rng.uniform(52.2,59.,(n,1))
    progress=rng.uniform(.0,1.,(n,1))**1.5
    w2=complete-(complete-g0)*progress*(1.-a)
    w2+=rng.normal(0.,.18,(n,8))
    clean=np.zeros((n,6))
    no=np.ones((n,1))
    panels=[]
    for ww,k,y,wt in [(w,1,clean,2.8),(w2,2,positive,2.25)]:
        f=pack_input(h,ww,goal,base,prior,orig,v)
        panels.append(np.c_[f,k*no,y,wt*no])
    return np.concatenate(panels).astype('f')
def carry(b,idx,rng,ratio,shrink,offer,velocity):
    g=b['goal'][b['ep'][idx]];n=len(g)
    d=rng.normal(0.,[44.,44.,31.,4.,5.,5.],(n,6))
    d[:,2]+=rng.uniform(0.,45.,n)
    vel=rng.normal(0.,[4,5,4,1,2,1],(n,6))
    h=g[:,None,:]+d[:,None,:]+vel[:,None,:]*np.linspace(-2.,0.,3)[None,:,None]
    r=np.linalg.norm(d[:,:2],axis=1)
    z=48.*(1-np.exp(-(r/48.)**2))
    y=-.155*d-.13*vel
    y[:,2]=.20*(z-d[:,2])-.12*vel[:,2];y[:,3:]*=.45
    y*=velocity
    good=(r<22)&(np.abs(d[:,2])<20.)
    y[good]=0
    ww=rng.uniform(31.5,37.,(n,1))+rng.normal(0.,.2,(n,8))
    return assembly(b,idx,(h,ww,g,np.zeros(n,int),good.astype(int),y,np.where(good,4.,2.1)),rng,True)
def fields(b,k,seed):
    args=RECIPE[k];ratio,shrink,offer,velocity=args
    base,count=BASE(b,'nudge',seed)
    rng=np.random.default_rng(seed+8)
    stamp=b['landmarks'][b['ep']]
    off=b['j']-stamp[:,3]
    # Physical-width supervision during slow opening and the first upward movement.
    source=np.flatnonzero(b['valid']&(off>=-15)&(b['j']<stamp[:,6]))
    pairs=paired(b,rng.choice(source,13500),rng,*args)
    real=len(np.flatnonzero(b['valid']))
    ids=np.tile(np.flatnonzero(b['valid']),4)
    old=base[:len(ids)]
    # Prefer a centered motion before the last handoff. Reduce response near release.
    decay=1.-(1-shrink)*np.exp(-np.square(off[ids]/23.))
    old[:,249:255]*=decay[:,None]
    # A still-open visual but the actuator is already opening: learn gentle departure from actual data.
    u=(b['phase'][ids]==2)&(b['q'][ids,-1,6]>51.)&(b['j'][ids]-stamp[ids,5]<9)
    d=old[u,249:255].copy()
    w=np.exp(-np.square((b['j'][ids[u]]-stamp[ids[u],5])/6.))
    d[:,0:2]*=(1.-.67*w[:,None]);d[:,2]=d[:,2]*(1.-.64*w)+.64*ratio*w*3.8
    old[u,249:255]=d
    # Do not teach opening after observing someone already lifting the block.
    src=np.flatnonzero(b['valid']&(off>=-35)&(off<12))
    adjust=carry(b,rng.choice(src,14000),rng,*args)
    data=np.concatenate([base,adjust,pairs])
    assert np.isfinite(data).all()
    count.update(paired=len(pairs),return_to_center=len(adjust))
    return data,count
def makeup(b,k):
    mu,dev=stats(b)
    # Nonzero linear feature scaling for the last eight measured widths.
    dev[33:41]*=.44;dev[40]*=.6
    return Skill(mu,dev,vision=RECIPE[k][2],drop=.27)
def runner():
    init();audit_pre()
    b=bank('train')
    engine.make=makeup;engine.population=fields
    for k in RECIPE:
        fit(b,k,True);fit(b,k,False)
    evaluate('val',[(tag,j)for tag in RECIPE for j in range(300,2401,300)],'paired_board')
    emit('DONE',state()['station_files'])
if __name__=='__main__':runner()
