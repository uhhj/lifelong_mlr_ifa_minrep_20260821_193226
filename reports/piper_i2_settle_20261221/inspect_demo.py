from scan import *
import sys
sys.path.insert(0,str(WD/'piper_test_console_pika_b1_full_v1'))
from i1_eef_ik import fk
def sequences():
 for u in json.loads((D/'inventory_private.json').read_bytes())['items']:
    if u.get('events')is None:continue
    path=WD/'recordings'/u['id']/'alignment.jsonl'
    rows=[json.loads(z)for z in path.open('rb') if z.strip()]
    if not rows:continue
    q=np.array([(*((r.get('feedback')or{}).get('joints_rad')or [0]*6),((r.get('feedback')or{}).get('gripper_mm')or 0.))for r in rows])
    p=fk(q[:,:6])[0]
    w=q[:,6]
    high=np.flatnonzero((w>21)&(p[:,1]>152))
    inds=np.flatnonzero((w<22)&(w>0))
    groups=[g for g in np.split(inds,np.where(np.diff(inds)>2)[0]+1)if len(g)>1]
    if len(groups)>=2 or u['status']=='failed' and len(groups)==1 and w[groups[0]].min()<9:
      print(u['id'][9:15],u['status'],[(int(t[0]),int(t[-1]),round(float(w[t].min()),1),int(p[t[0],1]),int(p[t[-1],1]),int(max(w[t[-1]:min(len(w),t[-1]+30)])))for t in groups[:4]])
if __name__=='__main__':sequences()
