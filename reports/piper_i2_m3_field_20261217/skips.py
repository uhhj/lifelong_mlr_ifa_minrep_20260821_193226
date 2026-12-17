"""Measure timing, gripper response, and phase scores for three M3 executions."""
from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M3-5-20261217'
def trials():
    return [f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[:15] in ['20261217_150612','20261217_150738','20261217_150856']]

out=[]
for f in trials():
 t,q,p,x,c,g,a,h=calc(f)
 seq=np.array([[v['window'][-1]['cameras'][k]['sequence'] for k in ['external','wrist']]for v in h])
 ix=np.where((np.diff(seq,axis=0)>1).any(1))[0]+1
 out.append([[int(i),round(t[i],3),round(1000*(t[i]-t[i-1]),2),(seq[i]-seq[i-1]).tolist(),h[i]['plan']['advance']] for i in ix])
print(json.dumps(out))