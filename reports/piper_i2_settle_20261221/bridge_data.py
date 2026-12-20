"""Counterfactual contact supervision uses training or held-out demonstrations isolated by episode.
No archived field example or field-derived target is used for learning.
"""
from bridge import *
from parent import frozen,arr
from i2_landmarks import frames
def basis(b):
    idx=arr(b['j']);ep=arr(b['ep'])
    x=arr(b['x']);obs=x[:,-56:].reshape(-1,8,7)
    q=obs[:,-1,:6].astype(float)
    p,R,mot,w=measurement(obs)
    view=np.vstack([bands(chunk) for chunk in np.array_split(arr(b['wrist']),max(1,len(x)//512))])
    block=np.zeros(len(x),bool);active=np.zeros(len(x),bool)
    code=arr(b['code'])
    for i in range(ep.max()+1):
        j=np.flatnonzero(ep==i)
        block[j[1:]]=np.maximum.accumulate(code[j[:-1]]==1)
        active[j]=np.maximum.accumulate(code[j]==0)
    return idx,ep,obs,q,p,R,mot,w,view,block,active
def supervise(sp,b):
    if sp=='test':assert (D/'selection.json').exists()
    anchors=read(D/('anchors_'+sp+'_private.json'))
    raw=frames()
    glob,ep,obs,q,p,R,mot,w,view,block,active=basis(b)
    allp,allR=fk(raw['state'][:,:6].astype(float))
    valid=arr(b['valid']).astype(bool)
    ok=raw['gripper_valid'].astype(bool)
    gap=raw['gap_after'].astype(bool)
    holes=np.r_[0,(~ok).cumsum()];bad=np.r_[0,gap.cumsum()]
    sel=np.flatnonzero(valid & active)
    kind=np.full(len(q),ORIGINAL,np.int64)
    walk=np.zeros((len(q),6));objective=np.zeros((len(q),3))
    balanced=np.zeros(len(q),bool)
    annotated=np.ones(len(q),bool)
    near=np.zeros(len(q),bool)
    for i,e in enumerate(anchors):
        ix=np.flatnonzero((ep==i)&active&valid)
        c,r=arr(b['edges'])[i,:2]
        if not e:
            annotated[ix[glob[ix]<r]]=False
            continue
        # Parent release labels mark the start of opening; the motion reference uses the later 50 mm crossing.
        assert e['c']==c and e['stable']<r<=e['r'],(i,e['c'],e['stable'],r,e['r'])
        j=ix[glob[ix]<r]
        turn=e['turn'];seated=e['seat'];touch=e['touch']
        k=glob[j]
        near[j]=k<=e['stable']
        # Do not cross a frame gap or invalid gripper label to supervise a contact displacement.
        dest=np.where(k<touch,seated,np.minimum(k+3,r-1))
        lo=np.minimum(k,dest);hi=np.maximum(k,dest)
        clear=(bad[hi]==bad[lo])&(holes[hi+1]==holes[lo])
        annotated[j[~clear & (k<=e['stable'])]]=False
        a=j[k<touch]
        l=j[(k>=touch)&(k<=turn+3)]
        kind[a]=SEAT;kind[l]=TAKE
        objective[j]=allp[seated]-p[j]
        # The advantage of finishing the reach is relative to the current demo, never a fixed depth.
        if len(a):
            dr=relrot(R[a],np.repeat(allR[[seated]],len(a),0))
            rel=np.c_[objective[a],dr]
            walk[a]=rel*np.array([.16,.235,.135,.085,.085,.085])
        if len(l):
            d=glob[l];ahead=allp[d+3]-p[l]
            # Move smoothly into the measured pull and retain its principal-axis component.
            walk[l,:3]=ahead*np.array([.12,.70,.09])
            walk[l,3:]=relrot(R[l],allR[d+3])*.10
        balanced[j]=(k<=turn+4)
    valid=valid&active&annotated
    con=arr(context(b['before'],b['t'],as_tensor(block)))
    rng=np.random.default_rng(dict(train=22110,val=22111,test=22112)[sp])
    geo=geom(p,R,mot,w,view)
    records=[]
    def add(ix,tag,cls,goal,offset,aa,mm,ww,vv,cc,loss=None):
        assert np.all(valid[ix])
        g=geom(aa,R[ix],mm,ww,vv)
        rec=dict(id=ix,type=np.full(len(ix),tag),cls=cls,y=goal,aux=offset,geo=g,con=cc,
                 width=ww,losslabel=(cls==EMPTY)if loss is None else loss)
        records.append(rec)
    # Real observations include the entire trajectory beyond the first closure.
    j=np.flatnonzero(valid)
    add(j,0,kind[j],walk[j],objective[j],p[j],mot[j],w[j],view[j],con[j])
    cal=np.asarray(read(D/'calibration.json')['world']['slopes'][:3])
    def shifted(ix,ofs):
        v=view[ix].copy()
        v[:,::3]+=(ofs@cal)[:,None]
        return v
    reps=9 if sp=='train'else 5
    core=np.flatnonzero(valid&(kind==SEAT))
    # Paired displacement, including a depth-only and a side-only ablation pair.
    for mode in range(3):
        ii=np.repeat(core,reps if mode==2 else 2);n=len(ii)
        shift=np.zeros((n,3));mu=rng.uniform
        if mode==0:shift[:,0]=mu(8.,20.,n)*np.tile([1,-1],n//2)
        elif mode==1:shift[:,1]=-mu(6.,23.,n)
        else:shift=mu([-19.,-23.,-9.],[19.,6.,9.],(n,3))
        goal=walk[ii].copy()
        goal[:,:3]-=shift*np.array([.155,.205,.13])
        goal[:,3:]*=.60
        variation=rng.normal(size=(n,1,3))*[.42,.65,.37]
        add(ii,mode+1,kind[ii],goal,objective[ii]-shift,p[ii]+shift,mot[ii]+variation,w[ii],shifted(ii,shift),con[ii])
    # Matched perceptual offsets at fixed proprioception, calibrated against train-only motion.
    ii=np.repeat(core,2)
    v=view[ii].copy();off=np.tile([-1,1],len(core))*rng.uniform(6.,17.,len(ii))
    v[:,::3]+=off[:,None]
    goal=walk[ii].copy()
    # Resolve the measured projection along the direction learned from local wrist motion.
    equiv=off[:,None]*cal/(cal@cal)
    goal[:,:3]-=equiv*[.135,.13,.072]
    add(ii,4,kind[ii],goal,objective[ii]-equiv,p[ii],mot[ii],w[ii],v,con[ii])
    # An observation of fingers moving in or loading is different from a completed grasp.
    # Stretch the closure time and vary prior forward motion without modifying any raw recording.
    ii=np.repeat(np.flatnonzero(valid&(kind==TAKE)),5)
    n=len(ii);u=rng.uniform
    slip=rng.normal(size=(n,3))*[4.,4.5,2.6]
    sw=w[ii].copy()
    sw+=rng.normal(size=(n,1))*.72
    goal=walk[ii].copy()
    add(ii,5,kind[ii],goal,objective[ii]-slip,p[ii]+slip,mot[ii],sw,shifted(ii,slip),con[ii])
    # Generated *diagnostic* loss and return examples. No field record is copied.
    # Feed back an independently sampled empty close or a slip after a brief hold.
    pool=np.flatnonzero(valid&near&(~block)&(arr(b['before'][:,0])==0))
    for tag in (6,7,8):
        ii=np.repeat(pool,3 if tag!=8 else 2)
        n=len(ii);phase=np.full(n,EMPTY if tag!=8 else RETURN)
        off=u([-19.,-25.,-8.],[19.,7.,10.],size=(n,3))
        cfg=con[ii].copy()
        mm=mot[ii].copy()
        ww=w[ii].copy();t=np.arange(8)[None,:]
        endgap=u(1.2,6.4,(n,1));endgap[:n//2]=rng.normal(5.,.22,(n//2,1))
        if tag in (6,7):
            old=u(11.,37.,(n,1)) if tag==6 else u(8.6,16.,(n,1))
            collapse=u(-4.,7.,(n,1));span=u(.75,4.,(n,1))
            ww=endgap+(old-endgap)*np.clip((collapse-t)/span,0.,1.)+rng.normal(0,.13,(n,8))
            mm=mm*u(0.,1.,(n,1,1))
            goal=np.zeros((n,6))
            # Include repeated missed observations even after the open request, to avoid immediate reclose.
            m=rng.random(n)<.34
            cfg[m,1]=1.
            cfg[m,2:5]=u(0,1,(sum(m),3));cfg[m,5:7]=u(.01,.95,(sum(m),2))
        else:
            origin=u(3.,11.,(n,1));dest=u(28.,56.,(n,1))
            ww=origin+(dest-origin)*np.clip((t+u(-3.,7.,(n,1)))/7.,0.,1.)
            ww[:,-1]=dest[:,0]
            cfg[:,1]=1.;cfg[:,2:5]=u(.0,.85,(n,3));cfg[:,5:7]=u(.12,.9,(n,2))
            goal=np.zeros((n,6))
            goal[:,:3]=(objective[ii]-off)*[.14,.135,.095]
        add(ii,tag,phase,goal,objective[ii]-off,p[ii]+off,mm,ww,shifted(ii,off),cfg)
    out={k:torch.as_tensor(np.concatenate([x[k]for x in records])) for k in records[0]}
    ids=out['id'].numpy()
    out['valid']=torch.as_tensor(valid);out['natural_class']=torch.as_tensor(kind)
    out['geo_all']=as_tensor(geo);out['view_all']=as_tensor(view);out['block_all']=as_tensor(block)
    out['near']=torch.as_tensor(near);out['active']=torch.as_tensor(active)
    out['natural_motion']=as_tensor(walk);out['objective']=as_tensor(objective)
    assert all(bool(torch.isfinite(t).all()) for t in out.values()) and np.all(arr(b['valid'])[ids])
    return out
def examples(sp):
    if sp=='test':assert (D/'selection.json').exists()
    path=D/('samples_'+sp+'.pt')
    assert sha(path)==read(path.with_suffix('.json'))['private']
    return load(path)
def build(sp):
    b=frozen(sp);data=supervise(sp,b)
    stats=dict(natural=int(sum(data['type']==0)),per_type=torch.bincount(data['type']),per_class=torch.bincount(data['cls']),
               episodes=len(torch.unique(b['ep'][data['id']])),n=len(data['id']),dims=data['geo'].shape[1],
               anchored_natural=torch.bincount(data['cls'][data['type']==0]),features=digest(data['geo']))
    log(sp,stats)
    stats['private']=pack('samples_'+sp+'.pt',data)
    save('samples_'+sp+'.json',stats)
if __name__=='__main__':
    seed(22110,False);audit()
    for sp in sys.argv[1:]:build(sp)
    log('PASS')
