"""Post-completion independent CPU reconstruction of aligned Gated Rollout BC; no optimizer or environments."""
import os,sys,json,hashlib,math,copy,io,contextlib,random,time
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',MUJOCO_EGL_DEVICE_ID='0',PYOPENGL_PLATFORM='egl',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
# Preimport EGL explicitly before LIBERO metric.py mutates its device variable.
import mujoco
Q=Path(__file__).resolve().parent
assert len(sys.argv)==2
CASE=sys.argv[1];assert CASE in json.loads((Q/'CASES.json').read_text())
sys.path.insert(0,str(Q/'cases'/CASE))
from runtime import *
from libero.lifelong.models.brief import BriefPolicy
from memory import tensor_sha
def ah(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def finite(x):
 if torch.is_tensor(x):assert torch.isfinite(x).all()
 elif isinstance(x,dict):
  for v in x.values():finite(v)
 elif isinstance(x,(list,tuple)):
  for v in x:finite(v)
def linear(step,total):
 return float(step)/500 if step<500 else max(0.,float(total-step)/max(1,total-500))
def scale(rows):
 y=torch.stack([torch.as_tensor(r['next_action']) for r in rows]).float()
 return torch.stack([y[:,lo:hi].square().mean().sqrt().clamp_min(.1) for lo,hi in [(0,3),(3,6),(6,7)]])
class Wrapped(torch.nn.Module):
 def __init__(self,cfg):
  super().__init__();self.module=BriefPolicy(copy.deepcopy(cfg),None)
def construct(cfg):
 with contextlib.redirect_stdout(io.StringIO()):return Wrapped(cfg).eval()
@torch.no_grad()
def infer(model,x):
 if x.ndim==5:x=x.squeeze(1)
 assert x.ndim==4 and 1<=x.shape[1]<=8 and tuple(x.shape[2:])==(4,512)
 out=model.module.policy_head.forward_fn(model.module.temporal_encode(x)[:,-1]);finite(out);return out
def main():
 tic=time.time();assert not torch.cuda.is_initialized() and not torch.cuda.is_available()
 contract=verify()
 assert js(Q/'CASES.json')[CASE]['run_lock']==contract
 assert all((R/f).read_text().strip()=='0' for f in ('train_RBC.exit','evaluate.exit'))
 ref=Path(INPUT['parent_accepted_case']);assert sha(ref/'LOCK.json')==INPUT['parent_accepted_lock_sha256']
 cfg=EasyDict(js(R/'resolved_random.json'));cfg.device='cpu'
 init=js(R/'INITIAL_RBC.json');previous=js(ref/'INITIAL_A.json')
 assert init['status']=='PASS_OFFICIAL_INITIALIZATION' and init['tensors']==previous['tensors']==INPUT['initial_state']['tensors']
 assert all(init['rng'][k]==previous['rng'][k]==INPUT['initial_state']['rng'][k] for k in init['rng'] if k!='cuda')
 assert init['official_cp_sha256']==previous['official_cp_sha256']==sha(cfg.pretrain)
 assert init['hardware']['device']==previous['hardware']['device']=='NVIDIA GeForce RTX 3090'
 train=js(R/'TRAIN_RBC.json');hist=js(R/'EPOCHS_RBC.json')
 assert train['status']=='PASS_EXECUTION_PENDING_FINAL' and train['variant']=='GATED_ROLLOUT_BC' and train['alignment'] is True
 assert train['steps']==EXPECTED and train['physical_optimizer_calls']==PHYSICAL and train['epochs']==len(hist)==400
 assert train['physical_calls_observed']==dict(production=PHYSICAL,admission=91) and train['training_collection_episodes']==40
 gates=[json.loads(l) for l in (R/'GATES.jsonl').read_text().splitlines()]
 assert len(gates)==train['gate_blocks']==GATE_BLOCKS
 starts=[0]+[sum((POP[t]+9)//10*100 for t in range(6,s)) for s in (7,8,9)]
 cp_eq=js(R/'COPY_EQ.json');assert set(cp_eq['checked'])==set(map(str,starts)) and all(x['all_state_exact'] and x['optimizer_calls_added']==x['environments_added']==0 for x in cp_eq['checked'].values())
 split=js(R/'INITIAL_SPLIT.json');actual_initial={}
 for t in range(6,10):
  sp=split[str(t)];assert sha(sp['path'])==sp['file_sha256'];arr=torch.load(sp['path'],map_location='cpu')
  hs={str(i):ah(np.asarray(arr[i])) for i in range(30)}
  assert all(hs[i]==v for i,v in sp['training'].items()) and all(hs[i]==v for i,v in sp['evaluation'].items())
  assert not set(sp['training'].values())&set(sp['evaluation'].values());actual_initial[t]=hs
 cached={};strict={};stages={};memory_evidence={};offset=physical=admission=accepted_q=collection_rows=0;all_gate_i=0;action_windows=0;final_model=None
 for stage in range(6,10):
  assert sha(R/f'manifests/task{stage}.json')==sha(ref/f'manifests/task{stage}.json')
  assert sha(R/f'ifa_task{stage}.json')==sha(ref/f'ifa_task{stage}.json')
  ds=Dataset(stage);assert len(ds)==POP[stage] and len(ds.ids)==OLD[stage]
  for i,r in enumerate(ds.rows):
   x,t=ds[i];assert x['causal_bc_valid']==r['bc_valid'] and torch.equal(x['next_action'],torch.as_tensor(r['next_action']))
  binding=js(R/f'TRAIN_INPUT_RBC_{stage}.json')
  assert binding['alignment'] is True and binding['history_target']=='executed_action_gmm_nll' and all(binding[k] for k in ('execution_expert','retention','support_weights','candidate_gating'))
  assert binding['expert_valid']==VALID[stage] and binding['old_eligible']==OLD[stage]
  assert binding['manifest_sha256']==sha(R/f'manifests/task{stage}.json') and binding['ifa_sha256']==sha(R/f'ifa_task{stage}.json')
  schedule=js(R/f'SCHEDULE_RBC_{stage}.json');nb=(POP[stage]+9)//10;total=100*nb
  assert schedule['status']=='PASS' and schedule['total_updates']==total and schedule['warmup']==500
  ad=js(R/f'ADMISSION_RBC_{stage}.json')
  expected_ad=4 if stage==6 else 29;admission+=expected_ad
  assert ad['optimizer_calls']==expected_ad and ad['environments']==0
  if stage==6:
   assert ad['status']=='PASS' and all(ad[k] for k in ('roundtrip_exact','next_step_exact','restore_initial_exact','baseline_or_legacy_update_exact','stateless_sampling_replay_exact'))
  else:
   assert ad['status']=='PASS_OWN_GPU_ADMISSION' and ad['extra_autograd_calls']==11 and all(ad[k] for k in ('roundtrip_next_step_exact','q_one_unweighted_bc_exact','lambda_zero_original_C_exact','ten_step_C_replay_exact','accepted_and_rejected_full_state_restore','measurement_state_exact','probe_all_state_exact','synthetic_gate_accept_reject'))
  if stage==6:assert np.allclose(binding['scale'],[1,1,1],atol=0,rtol=0)
  else:
   assert np.allclose(scale([ds.rows[i] for i in ds.ids]).numpy(),binding['scale'],atol=1e-7,rtol=1e-7)
   pr=js(R/f'PROBES_{stage}.json')
   current=[i for i,r in enumerate(ds.rows) if r['task']==stage and r['bc_valid']]
   gen=np.random.RandomState(20261027+SEED*100+stage)
   assert pr['new_indices']==sorted(int(x) for x in gen.choice(current,min(64,len(current)),replace=False))
   assert np.allclose(scale([ds.rows[i] for i in current]).numpy(),pr['new_scale'],atol=1e-7,rtol=1e-7) and pr['new_population']==len(current)
   assert pr['source']=='TRAINING_ONLY_FIXED_NOT_VALIDATION'
   assert set(pr['old_indices'])==set(pr['support'])==set(pr['support_trajectories'])==set(binding['memory'])=={str(t) for t in range(6,stage)}
   for t in range(6,stage):
    mem=cached[t];trs=sorted({int(row['trajectory']) for row in mem['rows']});assert len(trs)==js(R/f'MEMORY_RBC_{t}.json')['collection_successes']
    assert pr['support'][str(t)]==binding['memory'][str(t)]['support']==len(trs)/10. and pr['support_trajectories'][str(t)]==binding['memory'][str(t)]['support_trajectories']==trs
    gen=np.random.RandomState(20261027+SEED*1000+t);n=len(mem['rows'])
    assert pr['old_indices'][str(t)]==(sorted(int(x) for x in gen.choice(n,min(8,n),replace=False)) if n else [])
    assert binding['memory'][str(t)]['cache_sha256']==sha(memory_path('RBC',t)) and binding['memory'][str(t)]['source_sha256']==sha(model_path('RBC',t))
  target=model_path('RBC',stage);cp_sha=sha(target);raw=torch.load(target,map_location='cpu');sd=raw['state_dict'];finite(sd)
  assert raw['stage']==stage and raw['steps']==offset+total and raw['contract']==contract and raw['manifest_sha256']==binding['manifest_sha256'] and raw['ifa_sha256']==binding['ifa_sha256']
  assert raw['epoch']==99 if stage<9 else raw['next_epoch']==100
  assert train['checkpoints'][str(stage)]==cp_sha and js(R/f'STAGE_RBC_{stage}.json')['sha256']==cp_sha
  model=construct(cfg);assert len(sd)==len(model.state_dict())==100
  model.load_state_dict(sd,strict=True);assert equal(model.state_dict(),sd)
  stream=io.BytesIO();torch.save(sd,stream);stream.seek(0);reloaded=torch.load(stream,map_location='cpu');assert equal(reloaded,sd)
  replay=construct(cfg);replay.load_state_dict(reloaded,strict=True)
  sample=torch.utils.data.default_collate([ds[0],ds[len(ds)-1]])[0]['feature']
  before=cpu(rng());a=infer(model,sample);b=infer(replay,sample);assert equal(a,b) and equal(before,cpu(rng()))
  del stream,reloaded,replay,a,b
  strict[str(stage)]=dict(sha256=cp_sha,tensor_keys=100,strict_load=True,cpu_serialization_exact=True,cpu_parameter_forward_replay_exact=True)
  for ep in range(100):
   row=hist[(stage-6)*100+ep];steps=offset+(ep+1)*nb
   assert (row['stage'],row['epoch'],row['steps'],row['batches'])==(stage,ep,steps,nb)
   order=torch.randperm(POP[stage],generator=torch.Generator().manual_seed(ep)).numpy().astype(np.int64)
   assert ah(order)==row['sampler_sha256']
   assert math.isclose(row['lr_first'],cfg.train.optimizer.kwargs.lr*linear(ep*nb,total),rel_tol=1e-12,abs_tol=1e-15)
   assert math.isclose(row['lr_after'],cfg.train.optimizer.kwargs.lr*linear((ep+1)*nb,total),rel_tol=1e-12,abs_tol=1e-15)
   t=row['totals'];assert t['valid']==VALID[stage] and t['invalid']==POP[stage]-VALID[stage] and t['retain_route']==0 and t['old_eligible']==OLD[stage] and all(math.isfinite(float(v)) for v in t.values())
   kept=0
   if stage>6:
    for bi in range(0,nb,10):
     g=gates[all_gate_i];all_gate_i+=1
     start=offset+ep*nb+bi;n=min(10,nb-bi)
     assert (g['stage'],g['epoch'],g['batch'],g['start_step'],g['steps'],g['end_step'])==(stage,ep,bi,start,n,start+n)
     c,q=g['C'],g['Q'];assert all(math.isfinite(x[k]) for x in (c,q) for k in ('bc_new','exec_new','retain_support'))
     checks=dict(bc_new=q['bc_new']<=c['bc_new'],exec_new=q['exec_new']<=c['exec_new'],retain_improved=q['retain_support']<c['retain_support'])
     assert 0<=g['q_success_slots']<=4*n and math.isfinite(g['q_rollout_nll_sum'])
     assert g['checks']==checks and g['accepted']==('Q' if all(checks.values()) else 'C')
     if g['accepted']=='Q':kept+=n;accepted_q+=1
   physical+=nb*(2 if stage>6 else 1)
   assert row['physical_optimizer_calls']==physical and row['physical_calls_observed']==dict(production=physical,admission=admission)
   assert row['gate_blocks']==all_gate_i and row['gate_Q_accepts']==accepted_q
   assert t['anchor_slots']==4*kept==t['anchor_actual']+t['anchor_empty']
  mp=memory_path('RBC',stage);mem=torch.load(mp,map_location='cpu');meta=js(R/f'MEMORY_RBC_{stage}.json')
  assert meta['status']=='PASS_FROZEN_ACQUISITION_MEMORY' and meta['target']=='executed_action_at_same_step'
  assert sha(mp)==meta['cache_sha256'] and mem['source_sha256']==meta['source_sha256']==cp_sha and mem['contract']==contract
  assert len(mem['rows'])==len(meta['rows'])==meta['count']<=128 and mem['task']==stage and mem['arm']=='RBC'
  assert 'scales' not in mem
  rr=js(R/f'COLLECTION_OUTCOMES_RBC_{stage}.json');assert len(rr)==10 and sha(R/f'COLLECTION_OUTCOMES_RBC_{stage}.json')==meta['collection_outcomes_sha256']
  assert (R/f'collect_RBC_{stage}.exit').read_text().strip()=='0' and js(R/f'COLLECTION_STATE_PARITY_RBC_{stage}.json')['parent_all_state_exact']
  ca=js(R/f'COLLECTION_ADMISSION_RBC_{stage}.json');assert ca['status']=='PASS' and ca['cp_sha256']==cp_sha and len(ca['cache_parity'])==8 and ca['updates']==ca['environments']==0
  assert meta['training_attempts']==10 and meta['collection_successes']==sum(r['success'] for r in rr)
  chosen={};quotas=[13]*8+[12]*2
  for j,r in enumerate(rr):
   assert (r['arm'],r['task'],r['initial_index'],r['attempt'],r['env_seed'])==('RBC',stage,20+j,1,SEED+100)
   assert r['initial_file_sha256']==split[str(stage)]['file_sha256'] and r['initial_sha256']==actual_initial[stage][str(20+j)] and r['cp_sha256']==cp_sha
   assert 0<r['steps']<=600 and r['termination']==('success' if r['success'] else 'timeout600') and (r['success'] or r['steps']==600)
   noise=np.random.RandomState(20271025+SEED*1000+stage*100+20+j).standard_normal((600,7)).astype(np.float32);assert ah(noise)==r['noise_sha256']
   gen=np.random.RandomState((90100+SEED)+stage*100+20+j);pool=[]
   for step in range(r['steps']):
    n=step+1;slot=step if n<=quotas[j] else int(gen.randint(n))
    if slot<quotas[j]:
     if n<=quotas[j]:pool.append(step)
     else:pool[slot]=step
   chosen[j]=set(pool) if r['success'] else set()
  assert {(r['trajectory'],r['step']) for r in mem['rows']}=={(j,s) for j,steps in chosen.items() for s in steps}
  maxdiff=0.
  for row,pub in zip(mem['rows'],meta['rows']):
   assert all(row[k]==v for k,v in pub.items() if k not in ('feature_sha256','action_sha256'))
   assert 'mu' not in row and 'sd' not in row and row['action'].shape==(7,)
   for k in ('feature','action'):assert tensor_sha(row[k])==pub[k+'_sha256']
   assert row['source']=='online' and row['length']==min(row['step']+1,8) and row['initial_index']==20+row['trajectory']
   mu,sd,z=infer(model,row['feature'][None]);k=row['mode']
   assert int(z[0].argmax())==k or (z[0].max()-z[0,k]).abs().item()<2e-4
   noise=np.random.RandomState(20271025+SEED*1000+stage*100+row['initial_index']).standard_normal((600,7)).astype(np.float32)
   predicted=mu[0,k]+sd[0,k]*torch.from_numpy(noise[row['step']])
   maxdiff=max(maxdiff,float((predicted-row['action']).abs().max()))
   assert torch.allclose(predicted,row['action'],atol=5e-4,rtol=5e-4)
   action_windows+=1
  cached[stage]=mem;assert sum(len(m['rows']) for m in cached.values())<=512
  memory_evidence[str(stage)]=dict(cache_sha256=sha(mp),count=meta['count'],successes=meta['collection_successes'],cpu_executed_action_max_abs=maxdiff,exact_reservoir=True)
  collection_rows+=len(rr);offset+=total
  stages[str(stage)]=dict(pop=POP[stage],old=OLD[stage],effective_valid=VALID[stage],accepted_updates=offset,physical_updates=physical,admission=admission,total_gates=all_gate_i)
  if stage==9:final_model=model
  del ds,raw,model
 assert offset==EXPECTED and physical==PHYSICAL and all_gate_i==GATE_BLOCKS and admission==91 and collection_rows==40
 assert accepted_q==train['Q_accepts']
 ce=[json.loads(l) for l in (R/'COLLECTION_EVENTS.jsonl').read_text().splitlines()];assert len(ce)==8 and all(a['kind']=='start' and b['kind']=='complete' and a['task']==b['task'] and b['attempts']==10 for a,b in zip(ce[::2],ce[1::2]))
 rec=torch.load(OUTPUT['RBC']/'recovery.pth',map_location='cpu');state=rec['state']
 assert rec['stage']==9 and rec['next_epoch']==100 and rec['history']==hist and rec['contract']==contract
 assert rec['steps']==state['step']==rec['retention_sampling_cursor']==EXPECTED and rec['physical_optimizer_calls']==PHYSICAL and rec['gate_blocks']==GATE_BLOCKS
 assert rec['probe_sha256']==sha(R/'PROBES_9.json') and rec['memory_bindings']==js(R/'TRAIN_INPUT_RBC_9.json')['memory']
 assert (OUTPUT['RBC']/'recovery.pth').stat().st_ino==model_path('RBC',9).stat().st_ino
 assert set(state)=={'model','optimizer','scheduler','grads','modes','requires','rng','step'} and set(state['rng'])=={'python','numpy','cpu','cuda'}
 assert equal(rec['state_dict'],state['model']) and equal(final_model.state_dict(),state['model'])
 finite(state['model']);finite(state['optimizer']);finite(state['grads'])
 assert set(state['grads'])==set(state['requires'])==set(dict(final_model.named_parameters()))
 assert set(state['modes'])==set(dict(final_model.named_modules()))
 for name,parameter in final_model.named_parameters():
  parameter.requires_grad_(state['requires'][name]);parameter.grad=None if state['grads'][name] is None else state['grads'][name].clone()
 for name,module in final_model.named_modules():module.training=state['modes'][name]
 opt=torch.optim.AdamW(final_model.parameters(),**dict(cfg.train.optimizer.kwargs))
 opt.load_state_dict(state['optimizer']);total9=(POP[9]+9)//10*100
 sched=torch.optim.lr_scheduler.LambdaLR(opt,lr_lambda=lambda step:linear(step,total9));sched.load_state_dict(state['scheduler']);opt.load_state_dict(state['optimizer'])
 assert equal(opt.state_dict(),state['optimizer']) and equal(sched.state_dict(),state['scheduler'])
 assert opt.state and all(float(v['step'])==total9 for v in opt.state.values()) and sched.last_epoch==total9
 assert len(state['rng']['cuda'])==1 and state['rng']['cuda'][0].dtype==torch.uint8
 assert all(equal(p.grad,state['grads'][n]) and p.requires_grad==state['requires'][n] for n,p in final_model.named_parameters())
 assert {n:m.training for n,m in final_model.named_modules()}==state['modes']
 random.setstate(state['rng']['python']);np.random.set_state(state['rng']['numpy']);torch.set_rng_state(state['rng']['cpu'])
 assert equal(random.getstate(),state['rng']['python']) and equal(np.random.get_state(),state['rng']['numpy']) and equal(torch.get_rng_state(),state['rng']['cpu'])
 assert CALLS==dict(production=0,admission=0) and not torch.cuda.is_initialized()
 events=[json.loads(l) for l in (R/'EVAL_EVENTS.jsonl').read_text().splitlines()]
 assert len(events)==40 and all(a['kind']=='start' and b['kind']=='complete' and a['run']==b['run'] for a,b in zip(events[::2],events[1::2]))
 records=js(R/'OUTCOMES.json');refrows=js(ref/'OUTCOMES.json');rr={(r['stage'],r['task'],r['initial_index']):r for r in refrows}
 seen=set()
 assert len(records)==len(refrows)==len(rr)==200
 for r in records:
  key=(r['stage'],r['task'],r['initial_index']);assert key not in seen;seen.add(key)
  assert r['arm']=='RBC' and 6<=r['task']<=r['stage']<=9 and r['initial_index'] in range(20) and r['attempt']==1 and r['env_seed']==SEED+r['initial_index']//10
  assert all(rr[key][k]==r[k] for k in ('env_seed','initial_file_sha256','initial_sha256','noise_sha256'))
  assert r['cp_sha256']==strict[str(r['stage'])]['sha256'] and r['initial_sha256']==actual_initial[r['task']][str(r['initial_index'])]
  assert 0<r['steps']<=600 and r['termination']==('success' if r['success'] else 'timeout600') and (r['success'] or r['steps']==600)
  noise=np.random.RandomState(20261024+SEED*1000+r['task']*100+r['initial_index']).standard_normal((600,7)).astype(np.float32);assert ah(noise)==r['noise_sha256']
 assert seen==set(rr)
 refhist=js(Q.parent/'debr_align_1224/reference.json')[SUITE+'_'+str(SEED)]
 expected={(x['stage'],x['task'],x['initial_index']):x for x in refhist}
 assert len(expected)==200 and seen==set(expected)
 for r in records:
  match=expected[(r['stage'],r['task'],r['initial_index'])]
  assert all(match[k]==r[k] for k in ('env_seed','initial_file_sha256','initial_sha256','noise_sha256'))
 assert js(R/'EVALUATION_COMPLETE.json')['episodes']==200
 evad=js(R/'EVAL_ADMISSION.json');assert evad['status']=='PASS' and evad['environments']==evad['updates']==0 and evad['official_cp_sha256']==sha(cfg.pretrain)
 assert len(evad['cache_parity'])==8
 receipt=dict(status='PASS_CPU_CASE_RECONSTRUCTION',case=CASE,contract=contract,committed_updates=EXPECTED,physical_optimizer_calls=PHYSICAL,admission_optimizer_calls=91,gate_audit=dict(blocks=GATE_BLOCKS,accepted_Q=accepted_q,recomputed=True),checkpoints=strict,stages=stages,memory=memory_evidence,action_windows=action_windows,collection_episodes=collection_rows,episodes=200,evaluation_pairing_exact=True,recovery_sha256=sha(OUTPUT['RBC']/'recovery.pth'),recovery_full_state=True,saved_cuda_rng_preserved_not_executed=True,optimizer_calls=0,environments=0,seconds=time.time()-tic)
 receipt['light_sha256']={n:sha(R/n) for n in ('INPUT.json','INITIAL_RBC.json','EPOCHS_RBC.json','TRAIN_RBC.json','OUTCOMES.json','LOCK.json','GATES.jsonl')}
 write(R/'FINAL_CPU.json',receipt)
 print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
