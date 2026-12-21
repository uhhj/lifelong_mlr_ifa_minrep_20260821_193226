"""Only the pre-existing demonstration split produces supervision. RGB uses the original 192x144 views."""
from index35 import *
from jointview_predictor import semantic
def roi(top):
    # RGB, N x H x W x 3. Two strips of the front edge and the cabinet rim.
    t=top[:,16:52,79:91,:].astype('f').reshape(len(top),36,2,6,3).mean((3,4))
    return t.transpose(0,2,1).reshape(len(t),72)
def context(x):
    cp=load(J/'compression.pt')
    return array(((semantic(x)-cp['mean'])/cp['scale'])@cp['mat'])
def history(h):
    h=np.asarray(h,float)
    v=fk(h[:,[0,3,5,6,7],:6])[0]
    p=v[:,-1];a=p[:,None]-v[:,:4];w=h[:,:,6]*1e3
    return np.c_[p,a.reshape(len(p),12),w].astype('f')
def observed(b,top):
    z=b['x'];h=array(z)[:,-56:].reshape(len(z),8,7)
    return np.c_[history(h),roi(top),context(z)].astype('f')
def prep(sp):
    if sp=='test':assert (D/'lock.json').exists()
    b=demo(sp);a=banks();j=array(b['idx']);n=len(j);ep=array(b['ep'])
    p=pose(a['state'][:,:6])
    x=np.concatenate([observed({'x':b['x'][v:v+512]},a['images'][j[v:v+512],0].transpose(0,2,3,1)) for v in range(0,n,512)])
    assert x.shape==(n,131) and np.isfinite(x).all()
    xr=pose(array(b['x'])[:,-7:-1])
    assert abs(x[:,:3]-xr[:,:3]).max()<.001
    edges=array(b['edges']);code=array(b['code']);w=x[:,22]
    rel=j-edges[ep,1];close=j-edges[ep,0];until=j-edges[ep,2]
    # Offset zero is the existing first opening label. No future path is used in inference.
    z=np.zeros((n,5));jump=a['gap_after'];ok=a['gripper_valid'];size=a['state'][:,6]
    live=np.zeros(n,bool);summary=[]
    mask=array(b['valid'])&ok[j]
    prog=np.zeros(n);stop=np.zeros(n,dtype=np.int32)
    for i,v in enumerate(phase_episodes(ep)):
        c,r,k=map(int,edges[i,:3]);stop[v]=items(sp)[i]['stop']
        ini=v[code[v]==0][0]
        final=v[(code[v]==2)&(v>ini)][0]
        z0=np.maximum.accumulate(x[ini:v[-1]+1,1])
        prog[ini:v[-1]+1]=z0-x[ini:v[-1]+1,1]
        live[ini+1:final+1]=True
        base=float(np.median(size[r-5:r]))
        # Proxy for disengagement from the measured opening excursion, not a runtime threshold.
        # Atypical demonstrations with a low plateau keep their own labels.
        h=next((t for t in range(r,min(k,r+65)) if size[t]>=base+.50*(min(55.,float(size[r:min(k,r+65)].max()))-base)),None)
        if h is None:h=k
        z[v]=np.c_[np.full(len(v),base),j[v]-h,np.full(len(v),j[final]-r),
            np.full(len(v),float(w[ini])),np.full(len(v),p[c:r,1].max()-p[r,1])]
        summary.append([j[ini]-c,j[final]-r,h-r,base,z[v[0],4]])
    # No crossing a gap or a split boundary for future arm labels.
    label_ok=mask&(j+2<stop)
    for d in range(2):label_ok&=~jump[np.minimum(len(jump)-1,j+d)]
    dest=p[np.minimum(j+2,stop-1)]-xr
    d=dict(features=x,idx=j,ep=ep,rel=rel,close=close,until=until,hold=live,mask=mask,
        arm_valid=label_ok,progress=prog.astype('f'),proxy=z.astype('f'),target=dest.astype('f'),
        code=code,route=array(b['route']),raw=array(b['raw']),w=w)
    out=D/('samples_'+sp+'.npz')
    np.savez(out,**d)
    counts=dict(n=n,episodes=len(summary),windows_used=int(mask.sum()),near_handoff=int(((rel>=-7)&(rel<14)&mask).sum()),
        candidates=int((live&mask).sum()),valid_next=int(label_ok.sum()),event_percentile=pct(summary),digest=sha(out))
    save('samples_'+sp,counts)
    print(sp,counts,flush=True)
def data(sp):
    if sp=='test':assert (D/'lock.json').exists()
    p=D/('samples_'+sp+'.npz')
    assert sha(p)==read(p.with_suffix('.json'))['digest']
    return dict(np.load(p,allow_pickle=False))
if __name__=='__main__':
    init()
    assert read(D/'index.json')['parents']==audit()['parents']
    for sp in sys.argv[1:]:
        if sp=='test':save('index_test',check(sp))
        prep(sp)
    print('PASS')
