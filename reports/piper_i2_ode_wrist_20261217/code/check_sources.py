from tech import audit_episode
from masking import make_masks
import cv2, json, numpy as np,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1)
work=Path(__file__).resolve().parents[1]
recs=work.parents[1]/'agilex_data_tools/recordings'
previous=[]
def inspect(p):
 d=audit_episode(p)
 r=[json.loads(v)for v in (p/'alignment.jsonl').read_bytes().splitlines()]
 v=np.array([x['target']['gripper_mm'] if x['target'] else 80 for x in r])
 f=np.array([x['feedback']['gripper_mm'] for x in r])
 lo=d['trim']['initial_idle'][1]+1 if d['trim']['initial_idle'] else d['first_valid_target']
 hi=d['trim']['terminal_idle'][0]-1 if d['trim']['terminal_idle'] else len(r)-1
 v=np.convolve(np.pad(v,(2,2),mode='edge'),np.ones(5)/5,'valid')
 groups=[]
 for l,h in np.flatnonzero(np.diff(np.r_[False,v<46,False])).reshape(-1,2):
  if h-l>10: groups.append([int(l),int(h),round(float(np.min(f[l:h])),1)])
 d.update(analysis=groups,span=[lo,hi])
 return d
files=[p for p in sorted(recs.glob('20261215_*')) if (p.name[9:15] in previous or p.name[9:15]>'190000') and json.loads((p/'episode_summary.json').read_bytes())['outcome']=='success']
with ThreadPoolExecutor(5) as workers,open(work/'extra.jsonl','w') as out:
 for d in workers.map(inspect,files):
  print(json.dumps(d,ensure_ascii=False),file=out,flush=True)
  print(d['episode'],d['errors'])
print('done')
