from pathlib import Path
import cv2,numpy as np,sys,json
root=Path(sys.argv[1]);episodes=[p for p in sorted(root.glob('20261209_*')) if (meta:=json.loads((p/'episode_summary.json').read_bytes()))['task']=='B1' and meta['outcome']=='success'][::-1]
def frames(p):return sorted((p/'episode0/camera/color/overhead').glob('*.jpg'),key=lambda x:float(x.stem))
def read_image(p):return cv2.imread(str(p))
sys.path.insert(0,str(root.parent/'piper_test_console_pika_b1_full_v1'))
from i1_eef_ik import fk
def wood(im):
    im=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    box=hsv[61:170,87:178]
    mask=cv2.inRange(box,(6,31,55),(33,169,207))
    n,lab,stats,ctr=cv2.connectedComponentsWithStats(mask)
    xy=[]
    for z in range(1,n):
        x,y,w,h,a=stats[z]
        if 55<=a<=420 and 7<=w<=28 and 7<=h<=29 and a>=.36*w*h and 0<x and 0<y and x+w<91 and y+h<109:
            xy.append((a,(ctr[z]+[87,61]).round(2).tolist()))
    return [v for _,v in sorted(xy,reverse=True)]
def portion(xyz,a,b):
    if a is None or b is None or b<=a:return None
    idx=np.unique(np.r_[np.arange(a,b+1,3),b])
    xyz=xyz[idx]
    xy=xyz[:,:2];d=np.linalg.norm(xy-xy[-1],axis=1)
    flat=np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()
    return [round(float(y),2) for y in (flat-d[0],(d-np.minimum.accumulate(d)).max(),(xyz[:,2]-np.minimum.accumulate(xyz[:,2])).max())]
def measure(p):
    rows=[json.loads(v) for v in (p/'alignment.jsonl').read_bytes().splitlines() if v]
    im=frames(p);assert len(rows)==len(im)
    t=np.array([r['sample_monotonic_ns'] for r in rows]);t=(t-t[0])*1e-9
    q=np.array([r['feedback']['joints_rad']+[r['feedback']['gripper_mm']] for r in rows])
    g=q[:,6];xyz=fk(q[:,:6])[0]
    state=False;events=[]
    for i in range(len(g)-2):
        if (state and min(g[i:i+3])>=50) or (not state and max(g[i:i+3])<50):
            state=not state;events.append(i)
    first=[wood(read_image(im[i])) for i in [0,2,4]]
    pts=[z[0] for z in first if len(z)==1]
    firstxy=np.median(pts,axis=0).round(2).tolist() if pts else None
    c=events[0] if events else None
    o=events[1] if len(events)>1 else None
    return dict(id=p.name.split('_')[1],xy=firstxy,valid_views=len(pts),close_s=round(t[c],3) if c!=None else None,
                carry_s=round(t[o]-t[c],3) if o!=None else None,events=len(events),
                pickup=portion(xyz,0,c),transport=portion(xyz,c,o),total_s=round(t[-1],3))
cv2.setNumThreads(1)
print(json.dumps([measure(p) for p in episodes],allow_nan=False))
