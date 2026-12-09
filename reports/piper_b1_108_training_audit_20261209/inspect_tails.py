from pathlib import Path
import sys,json,numpy as np,cv2
root,work=map(Path,sys.argv[1:3])
episodes=[v['id'] for v in json.loads((work/'source_identity.json').read_bytes()) if v['outcome']=='success'][::-1]
tech=[json.loads(l) for l in (work/'tech.jsonl').read_bytes().splitlines()]
visual=json.loads((work/'visual_v2/visual.json').read_bytes())
snaps=[];output=[]
for j,a in enumerate(tech,1):
    ep=root/a['episode'];z=[json.loads(l) for l in (ep/'alignment.jsonl').read_bytes().splitlines()]
    g=np.array([v['feedback']['gripper_mm'] for v in z]);q=np.rad2deg([v['feedback']['joints_rad'] for v in z])
    tg=np.array([v['target']['gripper_mm'] if v['target'] else np.nan for v in z])
    start=a['events']['release'];shown=visual[a['episode']]['stable_rows'];n=len(z)
    gaps=[e['left'] for e in a['gaps_over_80ms']]
    if start is None:continue
    special=j in [5,8,14,51,67,103]
    for i in gaps:
        if i>start and i>shown[1]:
            output.append(dict(rank=j,gap=i,stable=shown,tail=n-i,span=np.ptp(q[i:],axis=0).round(2).tolist(),gripspan=round(float(np.ptp(g[i:])),2),target_gripspan=round(float(np.ptp(tg[i:])),2)))
    if special:
        sub=[]
        for i in range(start,n,5):
            sub.append([i,round(float(g[i]),1),round(float(tg[i]),1),round(float(np.max(abs(q[i]-q[-1]))),1)])
        output.append(dict(rank=j,rows=[start,n-1],stable=shown,grip_and_arm=sub))
    if special or any(i>start and i>shown[1] for i in gaps):
        frames=sorted((ep/'episode0/camera/color/overhead').glob('*.jpg'))
        inds=sorted(set([start,min(start+12,n-1), (start+n-1)//2,*[i for i in gaps if i>start],n-16,n-8,n-1]))
        tiles=[]
        for i in inds:
            im=cv2.imread(str(frames[i]));im=cv2.resize(im,(120,90));cv2.putText(im,f'{j}/{i}',(1,12),0,.35,(0,0,255),1);tiles.append(im)
        strip=np.hstack(tiles);snaps.append(strip)
width=max(im.shape[1] for im in snaps);cv2.imwrite(str(work/'tail_flags.jpg'),np.vstack([cv2.copyMakeBorder(im,0,0,0,width-im.shape[1],cv2.BORDER_CONSTANT) for im in snaps]))
(work/'tail_diagnostics.json').write_text(json.dumps(output,allow_nan=False))
