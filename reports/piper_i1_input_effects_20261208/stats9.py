"""Descriptive paired effects, computed from diagnostic distances, never model tensors."""
from pathlib import Path
from itertools import permutations
import json,statistics,sys
def med(seq):return round(statistics.median(seq),3)
def stats(d):
 result={}
 for g,group in d['models'].items():
  test=group['test']
  base=med([x for r in test for x in r['baseline_mm']])
  assert len(test)==5 and len(group['field'])==4
  out={'baseline_mm':base,'swap':{},'field':[]}
  for k in test[0]['probes']:
   def values(name):return [v for r in test for v in r['probes'][k][name]]
   agg={name:med(values(name)) for name in ['change_mm','relative_change_mm','error_mm','grip_change_mm']}
   assert len(values('change_mm'))==280
   agg['error_up_episodes']=sum(med([r['probes'][k]['error_mm'][i*7+j] for r in test for j in range(7)])>med([r['baseline_mm'][i] for r in test]) for i in range(8))
   good=[]
   for row in test:
    x=row['offset_px']
    for ix,(u,v) in enumerate(permutations(range(8),2)):
     if x[u] is None or x[v] is None or abs(x[u]-x[v])<5:continue
     good.append(row['probes'][k]['left_mm'][ix]*(1 if x[u]>x[v] else -1))
   agg['direction']=[len(good),sum(v>0 for v in good),sum(v>1 for v in good),sum(v< -1 for v in good),med(good)] if good else []
   out['swap'][k]=agg
  for r in group['field']:
   cur={'x':r['offset_px'],'time':r['times']}
   for k,y in r['probes'].items():
    cur[k]=[-y['left_mm'][0],y['left_mm'][1]]
   out['field'].append(cur)
  result[g]=out
 return result
if __name__=='__main__':
 d=json.loads(Path(sys.argv[1]).read_bytes())
 print(json.dumps(stats(d),ensure_ascii=False,indent=1))
