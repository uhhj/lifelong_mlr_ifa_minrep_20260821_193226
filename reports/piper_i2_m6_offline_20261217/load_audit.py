import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,sys.argv[2])
from inputs import *
K=key.replace('M4','M5')
F=[f for f in sorted(logs.glob("20261217_*"+K+".jsonl")) if f.name[9:15] in ['164518','164728','164859','165020']]
D=Path.cwd()
def dump6(name,v):
 (D/name).write_text(json.dumps(v,ensure_ascii=False,allow_nan=False,indent=1))
from pika17_guard.boundary import width
from pika_usb17 import POSITION
import struct
ang={k:struct.unpack('<Bf2s',v)[1]for k,v in POSITION.items()}
grid=np.linspace(-.2,1.78,3000)
dist=[width(a)for a in grid]
def angle(x):return np.interp(x,dist,grid)
def make():
 out=[];cnt=0
 for f in sorted(logs.glob('202612*.jsonl')):
    first=json.loads(f.open().readline())
    if first.get('gripper_transport',{}).get('opcode')!='0x17':continue
    a=[v for v in map(json.loads,f.open()) if v.get('mode')=='execute'and v.get('event')=='prediction' and 'pika_target_mm'in v]
    if not a or any(v['pika_target_mm'] is None for v in a):continue
    cnt+=1
    t=np.array([v['send_started_ns'] for v in a])*1e-9
    w=np.array([v['q'][6] for v in a])
    c=np.array([v['gripper_at_image']['current_ma']for v in a])
    goal=np.array([v['pika_target_mm'] for v in a])
    g=np.r_[0,np.flatnonzero(np.diff(goal))+1,len(a)]
    for i,j,k in zip(g,g[1:],g[2:]):
        if goal[j]<=goal[i] or goal[j] not in ang or goal[i]not in ang:continue
        if not (a[j].get('pika_write_sent') and a[i].get('pika_write_sent')):continue
        if j-i<6 or k-j<3:continue
        ww=float(np.median(w[j-2:j+1]))
        if ww>goal[j]-3 or ww<1:continue
        before=float(np.median(c[max(i,j-5):j]))
        dur=t[j]-t[i]
        obs=t[k-1]-t[j]
        def onset(x,base,thr):
            hit=(x>=base+thr)&(x<100)
            ix=np.flatnonzero(hit[1:]&hit[:-1])
            return t[j+ix[0]]-t[j] if len(ix)else None
        cur=np.flatnonzero(c[j:k]>-800)
        ref=np.flatnonzero(w[i:j]<ww+1)
        clamp=(t[j]-t[i+ref[0]]) if len(ref)else 0.
        load=np.sum(np.diff(t[i:j+1])*(c[i:j]<-950))
        r=angle(ww)
        d=r-ang[goal[i]]; op=ang[goal[j]]-r
        cum=np.sum((angle(w[i:j])-ang[goal[i]])*np.diff(t[i:j+1]))
        out.append([f.name[4:15],first['policy']['task'],int(j),int(goal[i]),int(goal[j]),ww,before,dur,clamp,load,obs,onset(w[j:k],ww,1.),onset(w[j:k],ww,5.),t[j+cur[0]]-t[j]if len(cur)else None,dur*d/op,clamp*d/op,cum/op,load*d/op,int(sum(v['pika_write_sent']for v in a[j:k]))])
 return dict(runs=cnt,data=[[round(x,4)if isinstance(x,float)else x for x in row]for row in out])
if __name__=='__main__':
 result=make()
 dump6("load.json",result)
 print(json.dumps(result))
