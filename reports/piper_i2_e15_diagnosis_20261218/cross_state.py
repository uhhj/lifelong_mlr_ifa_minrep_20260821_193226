"""Separate the influence of absolute joint angles, history offsets and jaw width.
This uses matched progress from the full trajectory for audit only.
"""
from cross_views import *

def record(core,sp,logs,prev):
    src=core.predict_window
    states=[]
    def save_states(*args):
        y=src(*args)
        states.append(core.obs.clone())
        return y
    core.predict_window=save_states
    group=subset(core,sp,logs,prev)
    core.predict_window=src
    a=0
    for v in group:
        b=a+len(v['pos'])
        v['state']=torch.cat(states[a:b])
        a=b
    assert a==len(states)
    return group

def graph(core):
    net=core.net
    x=core.frozen.clone()
    q=core.obs.clone()
    def forward():
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z=x.view(1,8,4,512)[:,0,0]
            st=net.state_encoder(q)
            state=st*(1+net.state_scale(z)[:,None])+net.state_shift(z)[:,None]
            y=x.clone()
            y.view(1,8,4,512)[:,:,3]=state
            feat=net.temporal_transformer(y)[:,-4]
        return net.policy_head(feat.float()),state
    stream=torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):forward()
    torch.cuda.current_stream().wait_stream(stream)
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=stream):out,encoded=forward()
    def replay(tokens,states,obs,ref,check=False):
        result=[];dev=[]
        for t,r in zip(tokens,states):
            x.copy_(t.view_as(x));q.copy_(r[None])
            g.replay()
            result.append(out[0,:7].clone())
            if check:dev.append((encoded[0]-t[:,3]).abs().max())
        if check:
            assert torch.stack(dev).max().item()==0,torch.stack(dev).max().item()
        targets=obs+torch.stack(result).cpu().numpy()*core.units
        return xyz(targets)[:,1]-xyz(ref)[:,1]
    return replay

def assess_state(replay,k,receivers,donors):
    xs=torch.cat([v['tokens']for v in receivers])
    states=torch.cat([v['state']for v in receivers])
    def join(key):return np.concatenate([v[key]for v in receivers])
    pos=join('pos');q=join('q');obs=join('obs');base=join('dy')
    original=replay(xs,states,obs,q,True)
    err=float(np.max(np.abs(base-original)))
    assert err<1e-4
    result=dict(error=err,n=len(base),reference=score(original,base))
    tests={}
    angles=[]
    for v in donors:
        sel=np.argmin(abs(pos[:,None]-v['pos'][None,:]),axis=1)
        source=v['state'][sel]
        shift=source[:,-1:,:6]-states[:,-1:,:6]
        angles.append(torch.rad2deg(shift).abs().mean(2).flatten().cpu().numpy())
        for key in ['width','arm','offset','trend','full']:
            x=states.clone()
            if key=='width':x[:,:,6]=source[:,:,6]
            if key=='arm':x[:,:,:6]=source[:,:,:6]
            if key=='offset':x[:,:,:6]+=shift
            if key=='trend':x[:,:,:6]=source[:,:,:6]-shift
            if key=='full':x=source
            tests.setdefault(key,[]).append(score(replay(xs,x,obs,q),base))
    result['counts']={k:np.sum(v,axis=0).tolist() for k,v in tests.items()}
    result['spread']={k:dist([r[1]/r[0]for r in v])for k,v in tests.items()}
    result['mean_abs_axis_difference_deg']=dist(np.concatenate(angles))
    if (ROOT/'cross_views.json').exists():
        old=read(ROOT/'cross_views.json').get(k)
        if old:assert result['counts']['full']==old['donors']['seen']['counts']['state']
    return result
@torch.inference_mode()
def main():
    setup();validate();audit();cv2.setNumThreads(1)
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2')and v['epoch']==1))
    cp=INC/'epoch015.pt';paths=list(map(Path,sys.argv[2:]))
    prof.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(station.parent)),sha256=sha(cp))
    core=CacheCore(prof);prev=read(ROOT/'push_review.json')
    donors=record(core,'train',paths,prev)
    replay=graph(core)
    results={}
    for k in ['val','test','field']:
        group=record(core,k,paths,prev)
        print('read',k,flush=True)
        results[k]=assess_state(replay,k,group,donors)
        print(k,results[k]['counts'],flush=True)
        dump('cross_state.json',results)
    validate();print('done')
if __name__=='__main__':main()
