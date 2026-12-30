"""Recompute gated-rollout BC vs archived DEBR from episode-level evidence alone. No model or server access."""
from pathlib import Path
from statistics import mean,stdev
from math import isfinite,isclose
from collections import Counter
import json,csv,hashlib,sys
KEYS=('FWT','NBT','AUC','OldFinal','NewFinal','FinalAll')
ARMS=('rollout_BC','archived_DEBR','DEBR_minus_rollout_BC')
def unpack(x):
 return {k:float(x[k]) for k in KEYS}
def delta(a,b):
 return {k:a[k]-b[k] for k in KEYS}
def summary(rows):
 return {k:dict(mean=mean(r[k] for r in rows),sample_sd=stdev(r[k] for r in rows)) for k in KEYS}
def same(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
 return isclose(a,b,rel_tol=1e-11,abs_tol=1e-10)
def metrics(rows):
 assert len(rows)==200
 ok=Counter()
 keys=set()
 for r in rows:
  s,t,i=(int(r[k]) for k in ('stage','task','initial_index'))
  assert 6<=t<=s<=9 and 0<=i<20 and (s,t,i) not in keys
  keys.add((s,t,i))
  v=int(r['success']);assert v in (0,1)
  ok[s,t]+=v
 assert len(keys)==200
 p={k:5.0*ok[k] for k in ((s,t) for s in range(6,10) for t in range(6,s+1))}
 result=dict(FWT=mean(p[t,t] for t in range(6,10)),
             NBT=mean(p[t,t]-mean(p[s,t] for s in range(t+1,10)) for t in range(6,9)),
             AUC=mean(mean(p[s,t] for s in range(t,10)) for t in range(6,10)),
             OldFinal=mean(p[9,t] for t in range(6,9)),NewFinal=p[9,9],FinalAll=mean(p[9,t] for t in range(6,10)))
 assert isclose(3*result['OldFinal']+result['NewFinal'],4*result['FinalAll'])
 return result,{str(s)+'_'+str(t):ok[s,t] for s,t in sorted(p)}
def measure(data):
 runs={};groups={};key=lambda r:tuple(int(r[q]) for q in ('stage','task','initial_index'))
 sig=lambda r:tuple(r[q] for q in ('initial_sha256','initial_file_sha256','noise_sha256','env_seed'))
 assert len(data) in (1,2,3,4,5,6)
 for name,pair in data.items():
  a,b=pair
  assert all(6<=r['task']<=r['stage']<=9 for r in a+b)
  assert {key(r):sig(r) for r in a}=={key(r):sig(r) for r in b}
  m,c=metrics(a);s,d=metrics(b)
  runs[name]=dict(rollout_BC=m,archived_DEBR=s,DEBR_minus_rollout_BC=delta(s,m),hits=dict(rollout_BC=c,archived_DEBR=d))
 for suite in ('GOAL','OBJECT'):
  names=[suite+'_'+str(seed)+'_RBC' for seed in (41,42,43)]
  if not set(names)<=set(runs):continue
  groups[suite]={arm:summary([runs[n][arm] for n in names]) for arm in ARMS}
 return runs,groups
def main():
 root=Path(__file__).resolve().parent;f=root/'episodes.jsonl'
 assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((root/'acceptance.json').read_bytes())['episode_sha256']
 data={};pairs=0
 for ln in f.read_text('utf8').splitlines():
  r=json.loads(ln);n=r.pop('case');a,b=data.setdefault(n,([],[]))
  hit_a=r.pop('rollout_BC');hit_b=r.pop('archived_DEBR')
  a.append(dict(success=hit_a,**r));b.append(dict(success=hit_b,**r));pairs+=1
 assert pairs==1200 and set(data)=={s+'_'+str(i)+'_RBC' for s in ['GOAL','OBJECT'] for i in [41,42,43]}
 runs,groups=measure(data)
 assert same(groups,json.loads((root/'summary.json').read_bytes()))
 for s,g in groups.items():print(s,{k:round(g[k]['AUC']['mean'],4) for k in ARMS})
 print('Verified',pairs,'matched pairs across both suites')
if __name__=='__main__':main()
