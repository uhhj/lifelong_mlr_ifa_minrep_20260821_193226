"""Chronological downstream regression check using the pinned eight-frame MLR input and original policy state."""
from paired_path import *
from selection import nice
from jointview_predictor import Stream
sys.path.insert(0,str(H))
from verify_export import Restored
from phase_run import chrono,moves
from jaw_replay import advance
class NewHistory(torch.nn.Module):
    extra=1
    def __init__(self):
        super().__init__();self.src=Restored()
    def forward(self,x,f,t,mem,flags,geo):
        st,mode,logit,new,p,v,w=self.src(x,f,t,mem,flags,geo[:,:-1])
        release=geo[:,-1:].bool()
        code=advance(mem,torch.full_like(t,2.),t,x[:,-1]*1000.)
        return torch.where(release,code,st),mode,logit,new,p,v,w
def stream():
    cfg=read(S/'profiles.json')[ID]
    net=torch.jit.load(str(J/'pick4_jointview.pt'),map_location='cpu').eval()
    cp=load(J/'compression.pt')
    norm=dict(np.load(W/cfg['cube_m3']['path']/'norm.npz'))
    return Stream(net,cp,norm)
def route(net,a):
    modes=[];commands=[];score=[];go=Choice(net,sys.argv[1] in ("both","motion"))
    for v in phase_episodes(a['ep']):
        go.reset()
        for j in v:
            mode,sc,vec,_=go.step(a['features'][j:j+1],int(a['code'][j]),int(a['route'][j]))
            modes.append(mode);commands.append(vec if vec is not None else np.zeros(6))
            score.append(sc if sc is not None else [-999.,-999.])
    return np.array(modes),np.array(commands)
def complete(stream,m,q,b,axis,z,mode,vec):
    n=len(q)
    out=axis.copy().astype(float)
    codes=array(z['code']).copy()
    arm=np.full(n,0,dtype=np.int32)
    bridge=(mode=='release')|(mode=='opening')
    if bridge.any():
        out[bridge]=decode(q[bridge],vec[bridge])
        assert np.all(codes[bridge]==2)
        arm[bridge]=1
    for v in phase_episodes(array(b['ep'])):
        stream.reset()
        for j in v:
            if bridge[j]:
                stream.c.last=2;continue
            ctx=3 if mode[j]=='transfer' else int(z['route'][j])
            if stream.c.route(codes[j],ctx):
                act,c,_,_=stream.step(b['x'][j],float(b['t'][j]),axis[j],array(z['raw'][j]),
                                       ctx,int(codes[j]),array(b['top'][j]),array(b['hand'][j]))
                codes[j]=c;out[j]=act;arm[j]=2
    return out,codes,arm
def info(q,axis,codes,idx,anchor,is_pick):
    c=np.flatnonzero(codes==1)
    z=pose(axis)-pose(q)
    c0=c[0]if len(c)else None
    a=np.flatnonzero((codes==2)&(np.arange(len(q))>(c0 if c0 is not None else len(q))))
    return dict(pick=int(idx[c0]-anchor[2])if c0 is not None else None,place=int(idx[a[0]]-anchor[3])if len(a)else None,
        picks=int(sum(np.diff((codes==1).astype(int))==1)),events=[int(codes[i])for i in changes(codes)],
        involved=int(is_pick.sum()),shift=nice(np.percentile(np.linalg.norm(z[:,:3],axis=1),95)))
def compare(sp,net,model):
    a=data(sp);b=demo(sp);f=p4.frozen(sp)
    sc=H/('samples_'+sp+'.pt')
    assert sha(sc)==read(sc.with_suffix('.json'))['private']
    g=load(sc)['geo_all']
    modes,vec=route(net,a)
    use=(modes!='base')
    y0=chrono(model,f,torch.cat([g,torch.zeros(len(g),1)],1));assert torch.equal(y0['code'],b['code'])
    y=chrono(model,f,torch.cat([g,torch.from_numpy(use.astype('f'))[:,None]],1))
    q=array(b['x'])[:,-7:-1].astype(float)
    raw=moves(f,y0);assert abs(raw-array(b['axes'])).max()<1e-5
    original,c0,r0=complete(stream(),None,q,b,raw,y0,np.full(len(q),'base'),vec)
    proposed,c1,r1=complete(stream(),None,q,b,moves(f,y),y,modes,vec)
    offset=array(b['idx']);results=[]
    for i,v in enumerate(phase_episodes(a['ep'])):
        e=array(b['edges'])[i];j=offset[v]
        p=np.flatnonzero(modes[v]=='release')
        g=np.flatnonzero(modes[v]=='transfer')
        k=p[0]if len(p)else len(v)
        assert np.array_equal(c0[v[:k]],c1[v[:k]])
        assert abs(original[v[:k]]-proposed[v[:k]]).max()<.00002
        if len(g):assert r1[v[g[0]]]==2
        post=v[j>=e[2]-20]
        shift=np.max(np.abs(original[post]-proposed[post]),1)
        results.append(dict(before=int(k),intent_frame=int(j[k]-e[1])if len(p)else None,
            transfer_frame=int(j[g[0]]-e[1])if len(g)else None,exit_feedback=float(a['w'][v[g[0]]])if len(g)else None,
            original=info(q[v],original[v],c0[v],j,e,r0[v]==2),candidate=info(q[v],proposed[v],c1[v],j,e,r1[v]==2),
            after_grip_disagreements=int(sum(c0[post]!=c1[post])),after_peak_joint_rad=float(shift.max()),after_frames=len(post)))
    print(sp,'compare',[(q['original']['pick'],q['candidate']['pick'],q['original']['place'],q['candidate']['place'],
         q['after_grip_disagreements'],round(q['after_peak_joint_rad'],6))for q in results],flush=True)
    return dict(n=len(q),verified_prefix=sum(r['before']for r in results),episodes=results,same_late_jaw=sum(r['after_grip_disagreements']==0 for r in results))
@torch.inference_mode()
def main():
    init();torch.set_num_threads(1)
    model=NewHistory().requires_grad_(False).eval()
    tag=sys.argv[1];net=chosen('pair' if tag=='both'else tag)
    with torch.jit.optimized_execution(False):
        v={k:compare(k,net,model)for k in ['val','test']}
    save(tag+'_retention',v);print('PASS')
if __name__=='__main__':main()