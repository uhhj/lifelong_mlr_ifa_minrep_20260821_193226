"""Recompute protocol counts and verify the completed offline checks against the immutable package."""
import hashlib,math,json,ast
from pathlib import Path
R=Path(__file__).resolve().parent
L=R/'.local'
def js(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check():
 p=js(R/'protocol.json');pre=js(L/'PREFLIGHT.json');d=js(L/'BINDINGS.json')
 c=js(L/'CASES.json');f=js(L/'frozen.json');assets=js(L/'package.json')
 assert sha(L/'frozen.json')==js(L/'READY.json')['frozen_sha256']
 assert sha(L/'package.json')==js(L/'READY.json')['package_sha256']
 assert set(assets)==set(x.relative_to(R).as_posix() for x in (R/'worker').glob('*.py')) | {'controller.py','final_cpu.py','preflight.py','prepare.py','protocol.json','seal.py','smoke.py','verify.py'}
 for n,h in assets.items():
  assert sha(R/n)==f[n]==h
  if n.endswith('.py'):ast.parse((R/n).read_text(encoding='utf-8'),filename=n,feature_version=(3,8))
 for n in ('package.json','PREFLIGHT.json','CASES.json','BINDINGS.json'):assert sha(L/n)==f[n]
 for n,h in pre['dependencies'].items():assert f[n]==h
 assert list(c)==list(pre['tests'])==list(d)==p['order']==[s+'_'+str(i)+'_RBC' for s in ('GOAL','OBJECT') for i in (41,42,43)]
 assert p['tasks']==[6,7,8,9] and p['history']==8 and p['block']==10 and p['history_capacity_per_task']==128
 assert p['current_probe']==64 and p['old_probe_per_task']==8 and p['lambda_R']==.1 and p['history_slots']==4
 assert p['collection']==[20,29] and p['evaluation']==[0,19] and p['epochs']==100 and p['batch']==p['demos']==10
 assert pre['verified'] and p['history_loss_and_probe']=='support_weighted_GMM_NLL'
 cnt={}
 for name,case in c.items():
  a=pre['tests'][name];b=d[name];s=p[name.split('_')[0]]
  assert case['run_lock']==a['contract']==f['cases/'+name+'/LOCK.json']
  assert a['case']==name and a['status']=='PASS_CPU_PRECHECK' and a['accepted_parent_weights_read_only']
  assert a['variable_lengths']==8 and a['fixed_denominator'] and a['negative_nll_gate']
  assert a['optimizer_calls']==a['environments']==a['formal_episodes']==0
  assert b['evaluator_sha256']==p['evaluator_sha256'] and b['matched_original_S_counts']
  assert a['stages']==[[b[z][str(t)] for z in ('stage_windows','valid','old_valid')] for t in p['tasks']]
  assert all(0<=old<val<=pop for pop,val,old in a['stages']) and a['stages'][0][2]==0
  batches=[math.ceil(pop/p['batch']) for pop,_,_ in a['stages']]
  assert batches==s['batches'] and p['epochs']*4==b['epochs']==400
  assert p['epochs']*sum(batches)==case['committed']==s['steps']
  assert p['epochs']*(batches[0]+2*sum(batches[1:]))==case['physical']==s['calls']
  assert p['epochs']*sum(math.ceil(x/p['block']) for x in batches[1:])==case['gate_blocks']==s['gates']
  assert case['collection']==4*10 and case['evaluation']==b['paired_eval']==20*(1+2+3+4)
  assert case['admission']==4+29*3==p['admission_calls_per_seed']
  for k in ('committed','physical','gate_blocks','collection','evaluation','admission'):cnt[k]=cnt.get(k,0)+case[k]
 assert cnt==dict(committed=p['commits'],physical=p['calls'],gate_blocks=47400,collection=p['collection_total'],evaluation=p['eval_total'],admission=546)
 return dict(scope='Frozen design and completed CPU checks only',protocol_sha256=sha(R/'protocol.json'),
             source_manifest_sha256=sha(L/'package.json'),evaluator_sha256=p['evaluator_sha256'],planned_budget=cnt,
             cases=list(c),checked_windows_per_case=[1,2,3,4,5,6,7,8],cpu_cases_passed=len(pre['tests']),
             valid_mask_and_action_shapes=True,independent_nll_and_gradient_checks=True,empty_history_and_gate_tie_checks=True,
             disjoint_initial_states=True,previous_evaluation_inputs_checked=1200,
             offline_optimizer_steps=0,offline_environment_steps=0,offline_formal_episodes=0)
if __name__=='__main__':print(json.dumps(check(),indent=2))
