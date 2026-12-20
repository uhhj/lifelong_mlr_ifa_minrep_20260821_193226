"""Build offline supervision, without any phase signal at inference."""
from basis import *
from latent import inputs
# labels used ONLY to generate training examples and diagnostics
APP,CLOSE,PULL,OPEN,EXIT,LATE,FREE=range(7)
LABELS=('approach','closing','pull','opening','depart','later','lost')
def geom(a,b):
    x,r=fk(a);y,s=fk(b)
    w=Rotation.from_matrix(r.transpose(0,2,1)@s).as_rotvec()
    return np.c_[y-x,w]
def near(j,a,b):return (j>=a)&(j<b)
def first(mask,default):
    v=np.flatnonzero(mask)
    return int(v[0]) if len(v) else default

def partition(q,c,stop,release,last):
    # Convert previous demonstration and field labels to landmark times.
    # For old recordings work from the first physical closing movement,
    # ignoring a short opening pulse before the fingers really move.
    j=np.arange(len(q))
    x=fk(q[:,:6])[0]
    low=first(near(j,c,stop)&(q[:,6]<=20.),stop)
    if low>=stop:return None
    # Some continuous demonstrations hover around 20 mm while pulling.
    pos=np.argmax(x[c:low+1,1])+c
    pull=first(near(j,pos,stop)&(x[:,1]<x[pos,1]-7.),stop)
    held=min(low,pull)
    if held==stop:return None
    clear=first(near(j,stop,last)&(q[:,6]>=30.),last)
    if release and stop<len(q):
        # A few demonstrations keep a 22-30 mm opening while the arm
        # has already lifted free. Do not label their whole lift as a wait.
        clear=min(clear,first(near(j,stop,last)&(q[:,6]>=20.)&(x[:,2]>x[stop,2]+8.),last))
    tag=np.full(len(q),LATE)
    tag[:c]=APP
    tag[c:held]=CLOSE
    tag[held:stop]=PULL
    if release:
        tag[stop:clear]=OPEN
        tag[clear:min(last,clear+22)]=EXIT
    return tag,[int(c),int(held),int(stop),int(clear),int(pos),int(pull)]

def source(sp):
    data=[]
    d,b=natural(sp)
    q=np.load(C/'state.npy');st=np.load(C/'stamps_ns.npy')
    gap=np.load(C/'gap_after.npy').astype(bool)
    qext=np.vstack([q,np.load(BASE/'windows.npz')['I2_extra']])
    meta=[x for x in read(C/'metadata.json')['episodes']if x['split']==sp]
    for i,ep in enumerate(meta):
        a,stop=ep['start'],ep['stop']
        mask=d['group']==i
        c,o,g,drop,last=d['edge'][mask][0]-a
        local=q[a:stop].copy()
        # Position recording and jaw validity are independent.
        tag=np.full(len(local),LATE)
        group=partition(local,c,o,True,g)
        if group is None:
            # If the aperture does not pass 20 mm, use the first outward
            # travel in that successful demonstration to locate the pull.
            x=fk(local[:,:6])[0]
            low=c+int(np.argmin(local[c:o,6]))
            pos=np.argmax(x[c:low+1,1])+c
            pull=first(near(np.arange(len(x)),pos,o)&(x[:,1]<x[pos,1]-7.),o)
            held=min(low,pull)
            clear=first(near(np.arange(len(x)),o,g)&(local[:,6]>=30.),g)
            tag[:c]=APP;tag[c:held]=CLOSE;tag[held:o]=PULL;tag[o:clear]=OPEN
            tag[clear:min(g,clear+22)]=EXIT
            marks=[int(v)for v in [c,held,o,clear,pos,pull]]
        else:tag,marks=group
        ix=np.flatnonzero(mask);j=d['end'][ix]-a
        hist=qext[d['ids'][ix]]
        src=np.minimum(np.arange(len(local))+3,len(local)-1)
        ok=src==np.arange(len(local))+3
        for t in range(3):ok &= ~gap[a+np.minimum(len(local)-1,np.arange(len(local))+t)]
        ok &= (st[a+src]-st[a:a+len(local)]<160000000)&(st[a+src]>st[a:a+len(local)])
        assert np.max(abs(hist[:,-1]-local[j]))<.0001
        data.append(dict(group=i,source=0,hist=hist,rows=ix,z=b['z'][ix],q=local[j],allq=local,
            tag=tag[j],ok=ok[j],valid=d['valid'][ix],future=local[src[j],:6],j=j,marks=marks))
    if sp=='test':return data
    db=database()
    for ident,(key,r) in enumerate(db.items()):
        if r['hold']!=(sp=='val'):continue
        state=numpy(r['obs']);local=numpy(r['q'])
        j=np.arange(len(local));c=r['c'];tt=numpy(r['stamps'])
        future=np.minimum(j+3,len(j)-1)
        ok=(future==j+3)&(tt[future]>tt)&(tt[future]-tt<160.e6)
        marks=None;tag=np.full(len(j),APP)
        if not r['shift']:
            u=numpy(r['actual'])[:,6]
            measured=first((j>=c)&(local[:,6]<=20.),len(j))
            release=first((j>measured)&(u>=50),len(j))
            end=first((j>release)&(u<=30),len(j))
            rec=partition(local,c,release,release<len(j),end)
            if rec is None:
                tag[c:]=LATE
            else:tag,marks=rec
        data.append(dict(group=100+ident,source=1+int(r['shift']),hist=state,vis=r['v'],
            z=r['z'],q=local,allq=local,tag=tag,ok=ok,valid=np.ones(len(j),bool),future=local[future,:6],
            j=j,marks=marks))
    return data
def summary(sp):
    rr=[]
    for a in source(sp):
        c=a['marks']
        v=dict(group=a['group'],source=a['source'],n=len(a['q']),eligible=int((a['ok']&a['valid']).sum()),stages=np.bincount(a['tag'],minlength=7))
        if c:
            start,h,o,free,pos,pull=c
            q=a['allq'];x=fk(q[:,:6])[0]
            v.update(landmarks=c,delay=free-o,travel=rnd(x[o-1]-x[h],3),grip=rnd(x[h],3),width=rnd(q[h,6],3))
        rr.append(v)
    return rr
if __name__=='__main__':
    init(False)
    for sp in ('train','val'):
        a=summary(sp)
        save('landmarks_'+sp+'_private.json',a)
        for hist in [False,True]:
            v=[x for x in a if bool(x['source'])==hist]
            sel=[x for x in v if 'landmarks'in x and x['landmarks'][2]<x['n']]
            print(sp,hist,len(v),np.sum([x['stages']for x in v],axis=0),
                  len(sel),[z['delay']for z in sel],flush=True)
