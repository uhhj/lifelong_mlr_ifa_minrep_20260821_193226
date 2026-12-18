"""Offline input sensitivity on push strokes. Donor progress uses future
information and is never an input to a deployable controller."""
from screen import *
def subset(core,sp,paths,previous):
    group=[]
    for idx,base,peak,ids,q,cmd,frame in make_segments(sp,paths):
        if sp=='train'and idx>=10:break
        y=xyz(q)[:,1]
        keep=(ids>=base)&(ids<peak)&(y[ids+6]-y[ids]>4)
        ids=ids[keep]
        seq=[];orig=[];obs_q=[]
        for j in ids:
            rgb,obs=frame(j)
            orig.append(core.predict_window(rgb,obs,obs['history'],list(range(8))))
            obs_q.append(core.trace['state_rows'][-1])
            seq.append(core.frozen.clone())
        name='seen'if sp=='train'else sp
        s=previous[name][len(group)]['motion']['stroke']
        assert len(seq)==s['n'] and len(seq)>0
        target=xyz(np.array(orig))[:,1]-y[ids]
        assert np.sum(target>0)==s['modal']
        progress=(y[ids]-y[base])/(y[peak]-y[base])
        assert progress.min()>=-1e-4 and progress.max()<1.0001
        group.append(dict(tokens=torch.cat(seq).view(-1,8,4,512),
            pos=progress,dy=target,q=q[ids],obs=np.array(obs_q)))
    return group

def decode(core,tokens,obs,ref):
    out=[]
    for z in tokens:
        core.frozen.copy_(z.view_as(core.frozen))
        core.graph.replay()
        out.append(core.values[0,:7].clone())
    targets=obs+torch.stack(out).cpu().numpy()*core.units
    return xyz(targets)[:,1]-xyz(ref)[:,1]

def score(dy,base):
    a=dy>0;b=base>0
    return [int(len(a)),int(a.sum()),int((a&~b).sum()),int((~a&b).sum())]
def report(core,receivers,donors):
    xs=torch.cat([v['tokens']for v in receivers])
    def join(key):return np.concatenate([v[key]for v in receivers])
    pos=join('pos');q=join('q');obs=join('obs');base=join('dy')
    n=len(pos)
    check=decode(core,xs,obs,q)
    error=float(np.max(np.abs(base-check)))
    assert error<1e-4
    result=dict(episodes=len(receivers),n=n,reference=score(check,base),error=error)
    masks=[(pos>=lo)&(pos<hi)for lo,hi in [(-.001,1/3),(1/3,2/3),(2/3,1.001)]]
    result['thirds']=[score(base[a],base[a])[:2]for a in masks]
    result['jaw_mm']=dist(q[:,6])
    # Remove only temporal variation at one interface. Other streams are unchanged.
    result['static']={}
    for name,index in [('overhead',1),('wrist',2),('state',3)]:
        f=xs.clone()
        f[:,:,index]=xs[:,-1:,index]
        result['static'][name]=score(decode(core,f,obs,q),base)
    result['donors']={}
    for name,giver in donors.items():
        # Same progress in every donor, no selection based on prediction.
        stats={};dif=[]
        for v in giver:
            cost=abs(pos[:,None]-v['pos'][None,:])
            sel=cost.argmin(1)
            dif.extend(cost.min(1))
            tx=v['tokens'][sel]
            assert torch.equal(tx[:,:,0],xs[:,:,0])
            for k,index in [('overhead',[1]),('wrist',[2]),('state',[3]),('views',[1,2]),('all',[1,2,3])]:
                f=xs.clone()
                f[:,:,index,:]=tx[:,:,index,:]
                # Only the input changes. Anchor the output increments on the original pose.
                stats.setdefault(k,[]).append(score(decode(core,f,obs,q),base))
        result['donors'][name]=dict(n_donors=len(giver),mismatch=dist(dif),
            counts={k:np.sum(s,axis=0).tolist()for k,s in stats.items()},
            donor_fractions={k:dist([u[1]/u[0]for u in s])for k,s in stats.items()})
    return result
@torch.inference_mode()
def main():
    setup();validate();audit();cv2.setNumThreads(1)
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2')and v['epoch']==1))
    cp=INC/'epoch015.pt';paths=list(map(Path,sys.argv[2:]))
    prof.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(station.parent)),sha256=sha(cp))
    core=CacheCore(prof);previous=read(ROOT/'push_review.json')
    parts={}
    for k in ['train','val','test','field']:
        parts[k]=subset(core,k,paths,previous)
        print(k,len(parts[k]),flush=True)
    original_graph=core.graph
    decoder_graph(core)
    result={}
    for k in ['train','val','test','field']:
        donors={}
        if k!='train':donors['seen']=parts['train']
        if k!='val':donors['val']=parts['val']
        r=report(core,parts[k],donors)
        result[k]=r
        print(k,r['thirds'],r['static'],flush=True)
        dump('cross_views.json',result)
    validate();print('done')
if __name__=='__main__':main()
