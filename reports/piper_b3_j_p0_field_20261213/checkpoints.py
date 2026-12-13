from archives import *
import cv2, torch
p0 = root.parent/'b3_drawer_j_p0_20261213'
sys.path[:0] = [str(root/'code'),str(p0)]
from evaluate_p0 import load
from train_p0 import memory
import train5 as tr
from score5 import predict
torch.set_num_threads(2)
cv2.setNumThreads(1)
ds = tr.Dataset('J')
sources = []
for p,e in runs():
    s,t0,wall,t,saved,data,pl,q,m,raw,f = events_data(p,e)
    pics = {}
    def frame(h):
        name = h['images']['model']
        if name not in pics:
            bgr = cv2.imread(str(p.with_suffix('')/name))
            pics[name] = np.stack(np.split(bgr[:,:,::-1],2,axis=1)).transpose(0,3,1,2).copy()
        return pics[name]
    blocks = []
    for i,r in enumerate(s):
        if not pl[i]['recomputed']:
            continue
        inp = data[r['stamp']]
        assert i%8==0 and len(inp['window'])==8
        rgb = np.stack([frame(x) for x in inp['window']])
        obs = tr.normalize(np.array([pl[i]['state_rows']]), 'current_width', ds.metadata['state_center'],
                           ds.metadata['state_scale'], None, tr.geom)[0]
        assert not np.any(obs[:6])
        blocks.append((i,rgb,q[i],obs,pl[i]['jaw_plan']))
    sources.append((blocks,raw))
runs_out=[]
for epoch in range(5,51,5):
    model,h=load(ds,epoch,False)
    summary=[]
    for k,(blocks,raw) in enumerate(sources):
        prior=[]
        side=[]
        errors=[]
        late=[]
        poses_core=[]
        for i,rgb,q,obs,plan in blocks:
            if i>=48 and k>0:
                break
            x=obs.copy()
            x[:4]=memory(prior)
            xyz,R,cls=predict(model,rgb[None],q[None],x[None])
            n=min(8,len(raw)-i)
            closed=np.isin(cls[0,:n],[1,2])
            prior.extend(closed.tolist())
            D=(xyz[0]-poses(q)[0])@P
            if i<48:
                side.append(D[-1,1])
            if k==0 and i<88:
                actual,orient=poses(raw[i+7])
                errors.append(np.linalg.norm(xyz[0,-1]-actual))
                poses_core.append(rot(R[0,-1],orient))
            if k==0 and i>=93 and n==8:
                late.append((i,float(D[-1,0]),bool(closed.all())))
        summary.append(dict(side=round(float(np.mean(side)),3),negative=sum(bool(x<0) for x in side)))
        if k==0:
            hits=[z and x>5 for i,x,z in late]
            after=dict(first=prior.index(True) if any(prior) else None,
                       reopen=sum(a and not b for a,b in zip(prior,prior[1:])),
                       pairs=sum(a and b for a,b in zip(hits,hits[1:])),
                       last4_out=round(float(np.median([x for i,x,z in late[-4:]])),3),
                       approach_error_vs_J35=round(float(np.mean(errors)),3),
                       angle_vs_J35=round(float(np.mean(poses_core)),2))
    runs_out.append(dict(epoch=epoch,weight=h,approach=summary,ref=after))
    del model
print(json.dumps(runs_out))
