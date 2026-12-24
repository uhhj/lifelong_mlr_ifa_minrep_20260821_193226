"""Compare closed-loop trials to historical controls and summarize completed runs."""
from prepare import *
import statistics
def metrics(r):
 return dict(FWT=sum(r[j,j] for j in range(6,10))/4,NBT=sum(sum(r[j,j]-r[i,j] for i in range(j+1,10))/(9-j) for j in range(6,9))/3,AUC=sum(sum(r[i,j] for i in range(j,10))/(10-j) for j in range(6,10))/4,OldFinal=sum(r[9,j] for j in range(6,9))/3,NewFinal=r[9,9],FinalAll=sum(r[9,j] for j in range(6,10))/4)
def summarize(rows):
 assert len(rows)==200
 matrix={(i,j):5*sum(r['success'] for r in rows if r['stage']==i and r['task']==j) for i in range(6,10) for j in range(6,i+1)}
 return dict(metrics=metrics(matrix),matrix={'%d_%d'%k:v for k,v in matrix.items()})
def main():
 check()
 import torch
 ref=js('reference.json')
 result={}
 for suite in protocol['suites']:
  values={}
  for seed in protocol['seeds']:
   key='%s_%d'%(suite,seed);base=ref[key];tensors=None
   values[seed]={'DEBR_historical':summarize(base)}
   for sel in protocol['selectors']:
    d=ROOT/'cases'/(key+'_'+sel)
    assert js(d/'FINAL_CPU.json')['status']=='PASS_CPU_CASE_RECONSTRUCTION'
    assert (d/'verify.exit').read_text().strip()=='0'
    ev=[json.loads(l) for l in (d/'EVAL_EVENTS.jsonl').read_text().splitlines()];assert len(ev)==40
    for a,b in zip(ev[::2],ev[1::2]):assert a['kind']=='start' and b['kind']=='complete' and a['run']==b['run']
    rows=js(d/'OUTCOMES.json')
    assert len(rows)==len(base)==200
    def index(rs):return {(r['stage'],r['task'],r['initial_index']):r for r in rs}
    old=index(base);new=index(rows);assert old.keys()==new.keys() and len(old)==200
    for k in old:
     for name in ('env_seed','initial_sha256','initial_file_sha256','noise_sha256'):assert old[k][name]==new[k][name]
    state=torch.load(ROOT/'models'/d.name/'stage6.pth',map_location='cpu')['state_dict']
    if tensors is None:tensors=state
    differences=[k for k in state if not torch.equal(state[k],tensors[k])]
    values[seed][sel]=dict(**summarize(rows),first_stage_different_tensors_vs_random=differences,paired=200,cpu_sha256=sha(d/'FINAL_CPU.json'))
  agg={}
  for sel in values[41]:
   agg[sel]={}
   for m in values[41][sel]['metrics']:
    x=[values[i][sel]['metrics'][m] for i in protocol['seeds']]
    agg[sel][m]=dict(mean=statistics.mean(x),sample_sd=statistics.stdev(x))
  result[suite]=dict(by_seed=values,summary=agg)
 out=dict(status='PASS_SERVER_RECONSTRUCTION_PENDING_LOCAL_REVIEW',runs=18,episodes=3600,stage_checkpoints=72,training_updates=1634400,admission_updates=360,reference_episodes=1200,results=result)
 (ROOT/'REPORT.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
