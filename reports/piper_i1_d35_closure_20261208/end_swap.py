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
    return obs,hs[-1]
fields,ends=zip(*(field(path) for path in (f1,f2)))
meta=read(subset/'selection.json')['splits']
def demo(j,test):
    ep=c.meta['episodes'][j];lo,hi=ep['start'],ep['stop'];s=slice(lo,hi)
    cc=binary_events(c.command[s,6],c.gripper_valid[s],c.gap_after[s],3)['close']
    if cc is None:return None
    i=lo+int(cc)
    rel=lambda a:float((c.stamps_ns[a]-c.stamps_ns[lo])*1e-9)
    res=dict(close_t=rel(i),close_z=z(c.state[i]),close_dx=_wood(c.images[i,1]),actual=float(c.state[i,6]),matched=[])
    for f in fields:
        idx=lo+int(np.argmin(abs((c.stamps_ns[lo:i+1]-c.stamps_ns[lo])*1e-9-f[-1]['t'])))
        res['matched'].append(dict(z=z(c.state[idx]),dt=rel(i)-f[-1]['t'],dx=_wood(c.images[idx,1])))
    if test:
        checks={}
        for k in [-8,-4,0,3,7]:
            a=i+k
            if a-7<lo or a>=hi or c.gap_after[a-7:a].any():continue
            h=np.array(c.images[a-7:a+1])
            row=dict(t=rel(a),**sample(h,c.state[a]))
            if k in [-4,0,3]:
                swaps=[]
                for end in ends:
                    def mix(index):
                        x=end.copy();x[:,index]=h[:,index]
                        return float(min(jaw(x)))
                    swaps.append(dict(overhead=mix(0),wrist=mix(1)))
                row['swaps']=swaps
            checks[str(k)]=row
        res['checks']=checks
    return res
res={'fields':fields}
for split in ['train','test']:
    res[split]=[demo(j,split=='test') for j in meta[split]['rows']]
print(json.dumps(res,allow_nan=False,default=lambda x:x.item()))
