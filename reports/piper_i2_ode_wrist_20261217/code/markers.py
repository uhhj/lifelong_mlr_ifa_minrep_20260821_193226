from pathlib import Path
import json,numpy as np
work=Path(__file__).resolve().parents[1]
recs=work.parents[1]/'agilex_data_tools/recordings'
def analyze(p):
 r=[json.loads(v)for v in (p/'alignment.jsonl').read_bytes().splitlines()]
 v=np.array([x['target']['gripper_mm'] if x['target'] else 80 for x in r])
 f=np.array([x['feedback']['gripper_mm'] for x in r])
 def smooth(x):return np.convolve(np.pad(x,(2,2),mode='edge'),np.ones(5)/5,'valid')
 v=smooth(v)
 f=smooth(f)
 groups=[]
 for l,h in np.flatnonzero(np.diff(np.r_[False,v<46,False])).reshape(-1,2):
  if h-l>9: groups.append([int(l),int(h),round(float(np.min(f[l:h])),1)])
 return [p.name[9:15],len(v),groups]
if __name__=='__main__':
 prior=json.loads((work/'prior.json').read_text())
 new=[p for p in sorted(recs.glob('20261215_19*')) if json.loads((p/'episode_summary.json').read_bytes())['outcome']=='success']
 table=[analyze(p) for p in [recs/a[0] for a in prior]+new]
 (work/'spans.json').write_text(json.dumps(table))
