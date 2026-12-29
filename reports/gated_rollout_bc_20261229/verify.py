"""Read-only aggregate audit. The final report is written only after all six reconstructions."""
from seal import *
from statistics import mean,stdev
def metrics(rows):
 assert len(rows)==200
 table={}
 for s in range(6,10):
  for t in range(6,s+1):
   cell=[r for r in rows if r['stage']==s and r['task']==t]
   assert sorted(r['initial_index'] for r in cell)==list(range(20))
   assert all(r['success'] in (True,False) for r in cell)
   table[s,t]=100*mean(int(r['success']) for r in cell)
 return dict(FWT=mean(table[t,t] for t in range(6,10)),
             NBT=mean(mean(table[t,t]-table[s,t] for s in range(t+1,10)) for t in range(6,9)),
             AUC=mean(mean(table[s,t] for s in range(t,10)) for t in range(6,10)),
             OldFinal=mean(table[9,t] for t in range(6,9)),NewFinal=table[9,9],
             FinalAll=mean(table[9,t] for t in range(6,10)))
def summarize(data):
 return {m:dict(mean=mean(x[m] for x in data),sample_sd=stdev(x[m] for x in data)) for m in data[0]}
def paired(a,b):
 key=lambda x:(x['stage'],x['task'],x['initial_index'])
 sig=lambda x:tuple(x[f] for f in ('initial_sha256','initial_file_sha256','env_seed','noise_sha256'))
 assert len(a)==len(b)==200
 assert {key(x):sig(x) for x in a}=={key(x):sig(x) for x in b}
def totals(expected):
 cases=verify_seal(expected);refs=js(BASE/'reference.json');runs={};groups={}
 assert js(Q/'STARTED.json')['predecessor']['verified'] is True
 for n,c in cases.items():
  d=Q/'cases'/n
  for f in ('train_RBC','evaluate','verify')+tuple('collect_RBC_'+str(t) for t in range(6,10)):
   assert (d/(f+'.exit')).read_text().strip()=='0'
  a=js(d/'FINAL_CPU.json');rows=js(d/'OUTCOMES.json');ref=refs[n.rsplit('_',1)[0]]
  assert a['contract']==c['run_lock'] and a['status']=='PASS_CPU_CASE_RECONSTRUCTION'
  assert a['committed_updates']==c['committed'] and a['physical_optimizer_calls']==c['physical']
  assert a['admission_optimizer_calls']==91 and a['gate_audit']['blocks']==c['gate_blocks']
  assert a['gate_audit']['recomputed'] and a['evaluation_pairing_exact'] and a['episodes']==200
  assert all(sha(d/f)==h for f,h in a['light_sha256'].items())
  for t in range(6,10):
   assert sha(Q/'models'/n/('stage%d.pth'%t))==a['checkpoints'][str(t)]['sha256']
  assert sum(js(d/('COLLECTION_STATE_PARITY_RBC_%d.json'%t))['environments'] for t in range(6,10))==40
  paired(rows,ref)
  m=metrics(rows);r=metrics(ref)
  runs[n]=dict(rollout_BC=m,archived_DEBR=r,DEBR_minus_rollout_BC={k:r[k]-m[k] for k in r},
               gates=a['gate_audit'],evidence=sha(d/'FINAL_CPU.json'),outcomes=sha(d/'OUTCOMES.json'))
 for suite in ('GOAL','OBJECT'):
  subset=[v for n,v in runs.items() if n.startswith(suite+'_')]
  assert len(subset)==3
  groups[suite]={k:summarize([x[k] for x in subset]) for k in ('rollout_BC','archived_DEBR','DEBR_minus_rollout_BC')}
 assert P['collection_total']==sum(c['collection'] for c in cases.values())==240
 assert P['eval_total']==sum(c['evaluation'] for c in cases.values())==1200
 return dict(audit='VERIFIED_SIX_CASES',verified=True,contract=expected,runs=runs,suites=groups,
             training_episodes=240,evaluation_episodes=1200,training_updates=P['commits'],production_optimizer_calls=P['calls'],
             isolated_admission_calls=sum(c['admission'] for c in cases.values()),evaluation_initial_and_noise_matches=1200)
if __name__=='__main__':
 out=totals(sys.argv[1])
 assert not (Q/'verified.json').exists()
 emit(Q/'verified.json',out)
 print(json.dumps(out['suites'],sort_keys=True))
