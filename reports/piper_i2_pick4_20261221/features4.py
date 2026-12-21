"""Shared MLR+IFA features and pose coordinates. The only route names used here are inherited from A23."""
from p4 import *
from vision4 import xy
from scipy.spatial.transform import Rotation
from settle_predictor import jac,solve
R0=np.diag([-1.,1.,-1.])
def pose(q):
    p,r=fk(np.asarray(q,float))
    return np.c_[p,Rotation.from_matrix(r@R0).as_rotvec()*100]
def decode(q,v):
    p,r=fk(np.asarray(q,float))
    a=Rotation.from_matrix(r@R0).as_rotvec()
    change=r.transpose(0,2,1)@(Rotation.from_rotvec(a+v[:,3:]/100).as_matrix()@R0)
    u=np.c_[v[:,:3],Rotation.from_matrix(change).as_rotvec()*100]
    return q+np.einsum('nij,nj->ni',solve(jac(q)),u)
def groups(code,phase):
    # This only names which learned expert supplies a prediction. It never blocks a command.
    out=np.zeros(len(code),bool);seen=False;pick=False;carry=False
    last=2
    for k,(c,r) in enumerate(zip(code,phase)):
        if last==1 and c==2:carry=True
        if c==0:seen=True
        if seen and last==2 and r in (3,4,5)and not carry:pick=True
        if c==0:pick=False
        out[k]=pick and not carry
        last=c
    return out
def label_groups(b):
    ep=array(b['ep'])
    active=np.zeros(len(ep),bool)
    for v in phase_episodes(ep):active[v]=groups(array(b['code'])[v],array(b['route'])[v])
    return active
def semantic(x):
    # E15 temporal feature, the last wrist embedding, and its actual eight-frame contrast.
    return torch.cat([x[:,1542:2054],x[:,2566:3078],x[:,3590:4102]],dim=1)
def rawdata(src):
    name='demo_'+src if isinstance(src,str)else 'record%d'%src
    return load(D/(name+'.pt'))
def make_pca(b):
    # Fit only on the training episodes, never on validation or field inputs.
    assert len(torch.unique(b['ep']))==50
    z=semantic(b['x'])[label_groups(b)].cuda()
    mu=z.mean(0)
    sig=z.std(0)+.1*z.std(0).mean()
    a=(z-mu)/sig
    e,r=torch.linalg.eigh((a.T@a)/len(a))
    mat=r[:,-36:]/(e[-36:]+.01).sqrt()
    return dict(mean=mu.cpu(),scale=sig.cpu(),mat=mat.cpu())
def compress(b,cp):
    return (((semantic(b['x'])-cp['mean'])/cp['scale'])@cp['mat']).numpy()
def scaled_data(b,cp):
    norm=dict(np.load(W/profile['cube_m3']['path']/'norm.npz'))
    q=array(b['x'])[:,-56:].reshape(-1,8,7).astype(float)
    v=pose(q[:,-1,:6]);vel=v-pose(q[:,0,:6])
    uv=array(b['top'])
    g=xy(uv[:,:2],norm);g2=xy(uv[:,2:4],norm)
    move=pose(array(b['axes']))-v
    h=array(b['hand']);raw=array(b['raw'])
    feat=np.c_[v,vel,g,g2,uv[:,4],h,q[:,:,6]*1000,move,raw,compress(b,cp)].astype('f')
    assert feat.shape==(len(q),88)and np.isfinite(feat).all()
    return feat
def get(src,cp):
    b=rawdata(src)
    return dict(x=scaled_data(b,cp),ep=array(b['ep']),time=array(b['t']),q=array(b['x'])[:,-7:-1].astype(float),
       obs=array(b['x'])[:,-56:].reshape(-1,8,7),base=array(b['axes']),goal=array(b['code']),prior=array(b['raw']),route=array(b['route']),
       active=label_groups(b),valid=array(b['valid']),idx=array(b['idx']))
def refdata(d,b,sp):
    a=banks();j=d['idx'];n=len(j)
    pose_all=pose(a['state'][:,:6]);u=pose_all[j]
    assert abs(u-d['x'][:,:6]).max()<.001
    invalid=np.r_[0,(~a['gripper_valid'].astype(bool)).cumsum()]
    gap=np.r_[0,a['gap_after'].astype(bool).cumsum()]
    target=np.zeros((n,6));goal=np.zeros_like(target);cov=np.zeros_like(target)
    close=np.zeros(n,int);distpeak=np.zeros(n,int);keep=np.zeros(n,bool);age=np.zeros(n)
    events=[]
    for i,v in enumerate(phase_episodes(d['ep'])):
        e=items(sp)[i]
        h,r,c,o,t=edges(a,e)
        act=v[d['active'][v]];assert len(act)>0
        rr=j[act[0]]
        assert abs(int(rr)-int(r))<40
        peak=r+int(np.argmax(pose_all[r:c,2]))
        validclose=(invalid[c+1]==invalid[c])
        # Use only same-episode future observations with no bad feedback or camera gap.
        last=np.minimum(j[v]+3,e['stop']-1)
        ok=(gap[last]==gap[j[v]])&(invalid[last+1]==invalid[j[v]])&(last==j[v]+3)
        keep[v]=ok&d['valid'][v]&(j[v]>=rr)&(j[v]<o)
        target[v]=pose_all[last]-pose_all[j[v]]
        contact=pose_all[c]
        goal[v]=contact
        cov[v]=pose_all[peak]
        close[v]=j[v]-c;distpeak[v]=j[v]-peak
        age[v]=(a['stamps_ns'][j[v]].astype(float)-float(a['stamps_ns'][c]))*1e-9
        events.append([int(h),int(r),int(c),int(o),int(t),int(peak),int(rr)])
        assert validclose and np.count_nonzero(keep[v])>0 and e['start']<=h<r<c<o<t<e['stop']
    return dict(future=target,goal=goal,arc=cov,offset=close,relative_peak=distpeak,clean=keep&d['active'],
          elapsed=age,events=np.array(events))
def build(sp,cp):
    b=rawdata(sp);d=get(sp,cp);a=refdata(d,b,sp)
    keep=a['clean'];n=int(sum(keep));assert len(np.unique(d['ep'][keep]))==len(items(sp))
    assert np.isfinite(a['future'][keep]).all()
    parts=Counter(np.select([a['relative_peak']<0,a['offset']<0,a['offset']<=10],[0,1,2],3)[keep].tolist())
    rec=dict(episodes=len(items(sp)),windows=len(d['idx']),route=int(d['active'].sum()),usable=n,segments=parts,
        dropped=int(sum(d['active']&~keep)),image_head=int(np.sum(keep&(abs(a['offset'])<6))),close_visible=int(sum(d['x'][np.where(a['offset']==0)[0],21]>0)))
    h=pack('bank_'+sp,({k:torch.from_numpy(np.array(v))for k,v in d.items()},{k:torch.from_numpy(np.array(v)) for k,v in a.items()}))
    rec['sha']=h
    save('bank_'+sp,rec)
    log('bank',sp,rec)
    return rec
def bank(sp):
    if sp=='test':assert (D/'selected.json').exists()
    d,a=load(D/('bank_'+sp+'.pt'))
    return {k:array(v)for k,v in d.items()},{k:array(v)for k,v in a.items()}
if __name__=='__main__':
    seed(4474)
    if sys.argv[1]=='train':
        cp=make_pca(rawdata('train'))
        save('projection',dict(sha=pack('compression',cp),fit='train',size=36))
    else:cp=load(D/'compression.pt')
    for sp in sys.argv[1:]:build(sp,cp)
