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
checks = {}
alt = {}
for name,epoch,base in [('J35',35,True),('P10',10,False),('J10',10,True),('P35',35,False)]:
    model,h = load(ds,epoch,base)
    result = []
    maxerr = 0.
    for k,(blocks,raw) in enumerate(sources):
        prior = []
        points = []
        switches = []
        verify = (name=='J35' and k==0) or (name=='P10' and k>0)
        for i,rgb,q,obs,plan in blocks:
            x = obs.copy()
            if not base:
                x[:4] = memory(prior)
            xyz,R,cls = predict(model,rgb[None],q[None],x[None])
            D = (xyz[0]-poses(q)[0])@P
            binary = np.isin(cls[0],[1,2])
            n = min(len(raw)-i,8)
            if verify:
                assert ''.join('OCHR'[j] for j in cls[0])==''.join(t[0] for t in plan)
                err = np.linalg.norm(poses(raw[i:i+n])[0]-xyz[0,:n],axis=1).max()
                maxerr = max(maxerr,float(err))
                assert err<.001,err
            for step,z in enumerate(binary[:n]):
                if (len(prior)==0 and z) or (len(prior) and prior[-1]!=z):
                    switches.append(i+step)
                prior.append(bool(z))
            points.append(D[-1])
        result.append(dict(first=brief(points[0]),mean_6=brief(np.mean(points[:6],0)),
                           first6_side=brief(np.array(points[:6])[:,1]),
                           directed_6=int((np.array(points[:6])[:,1]>0).sum()),
                           mean_6_to_10=brief(np.mean(points[6:11],0)),switches=switches))
    checks[name]=dict(weight=h,runs=result,max_mm=maxerr)
    if name in ('J35','P10'):
        refs = sources[0][0]
        # Matched observations, fixed six-axis anchors, prior kept empty before first closure.
        # Exchange one stream at a time over the first six approach blocks.
        res = []
        for target, _ in sources[1:]:
            variants = {v:[] for v in ('actual','width_ref','width70','wrist_ref','overhead_ref','images_ref','all_ref')}
            for j in range(6):
                _, rgb, q, x, _ = target[j]
                _, ref_rgb, ref_q, ref_x,_ = refs[j]
                for v,out in variants.items():
                    im, obs = rgb.copy(), x.copy()
                    if v in ('width_ref','all_ref'):
                        obs[-1] = ref_x[-1]
                    if v=='width70':
                        obs[-1] = (70-ds.metadata['state_center'][6])/ds.metadata['state_scale'][6]
                    if v in ('wrist_ref','images_ref','all_ref'):
                        im[:,1]=ref_rgb[:,1]
                    if v in ('overhead_ref','images_ref','all_ref'):
                        im[:,0]=ref_rgb[:,0]
                    xyz,R,cls=predict(model,im[None],q[None],obs[None])
                    out.append(float(((xyz[0,-1]-poses(q)[0])@P)[1]))
            res.append({key:dict(first=round(z[0],3),mean6=round(float(np.mean(z)),3),
                                mean_2to6=round(float(np.mean(z[1:])),3)) for key,z in variants.items()})
        alt[name]=res
    del model
print(json.dumps(dict(comparison=checks,exchanges=alt)))
