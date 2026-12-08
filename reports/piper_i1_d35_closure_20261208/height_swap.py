"""Offline D35 closure diagnosis. Run beside the deployed audit modules."""
from ad_replay import *
from eef4eval import _wood
p=next(p for p in runner.PROFILES.values() if p.get('task')=='I1' and p.get('group')=='D')
m=runner.load_policy(p)
def jaw(h):
    return net.local_actions(m.model,np.ascontiguousarray(h[None]))[0,:,6]
def z(q):return float(fk(np.array(q[:6],dtype=float))[0][2])
def features(h):
    return _wood(h[-1,1])
def sample(h,q):
    y=jaw(h)
    return dict(z=z(q),actual=float(q[6]),dx=features(h),first=float(y[0]),minimum=float(min(y)))
def field(path):
    a=[r for r in lines(path) if r.get('sent_ids')]
    root=path.with_suffix('');inp={v['stamp']:v for v in lines(root/'inputs.jsonl')}
    def im(u):
        rgb=cv2.imread(str(root/u['images']['model']))[:,:,::-1]
        return np.stack(np.split(rgb,2,axis=1)).transpose(0,3,1,2)
    obs=[];hs=[]
    for j,r in enumerate(a):
        v=inp[r['stamp']];h=np.stack([im(u) for u in v['window']])
        hs.append(h)
        obs.append(dict(t=(r['stamp']-a[0]['stamp'])*1e-9,refresh=v['plan']['recomputed'],**sample(h,r['q'])))
    k=min(range(len(obs)),key=lambda i:abs(obs[i]['z']-5))
    return obs[k],hs[k]
fields,ends=zip(*(field(path) for path in (f1,f2)))
meta=read(subset/'selection.json')['splits']
def demo(j):
    ep=c.meta['episodes'][j];lo,hi=ep['start'],ep['stop'];s=slice(lo,hi)
    cc=binary_events(c.command[s,6],c.gripper_valid[s],c.gap_after[s],3)['close']
    i=lo+int(cc)
    assert j!=51 or '222617' in ep['episode_id']
    def probe(a):
        if c.gap_after[a-7:a].any():return None
        h=np.array(c.images[a-7:a+1])
        v=sample(h,c.state[a])
        v.update(row=int(a-lo),time=float(c.stamps_ns[a]-c.stamps_ns[lo])*1e-9,prev_target=float(c.command[a-1,6]),target=float(c.command[a,6]),swaps=[])
        for end in ends:
            def replace(k):
                x=end.copy();x[:,k]=h[:,k]
                return float(jaw(x).min())
            v['swaps'].append(dict(wrist=replace(1),overhead=replace(0)))
        return v
    result=dict(close=probe(i),pre=probe(i-4))
    if j==51:result['around']=[probe(i+k) for k in [-8,-6,-3,-2,-1,1,2,3,5]]
    return result
ids=meta['train']['rows']
res={'fields':fields,'train':[demo(j) for j in ids],'reference_index':ids.index(51) if 51 in ids else None}
if 51 not in ids:res['reference']=demo(51)
print(json.dumps(res,allow_nan=False,default=lambda x:x.item()))
