"""Create a new isolated queue using accepted aligned CADL inputs and the full-S initial-state split."""
import sys,hashlib,shutil,json,os,ast,time
from pathlib import Path
Q=Path(__file__).resolve().parent
BASE=Q.parent/'debr_align_1224'
CADL=Q.parent/'debr_ra_align_exec_1226'
def js(p):return json.loads(Path(p).read_bytes())
P=js(Q/'protocol.json')
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
def emit(p,data):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.part')
 tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
 tmp.replace(p)
def validate():
 assert sys.version_info[:3]==(3,8,20) and __debug__
 assert Q.name==P['root']
 for rel,h in P['assets'].items():assert sha(Q.parent/rel)==h,rel
 for rel,h in P['pre_sha'].items():assert sha(Q.parent/P['prerequisite']/rel)==h,rel
 for p,h in js(BASE/'frozen.json').items():assert sha(BASE/p)==h,p
 for p,h in js(Q/'package.json').items():assert sha(Q/p)==h,p
 assert (CADL/'verification.exit').read_text().strip()=='0'
 assert (BASE/'verification.exit').read_text().strip()=='0'
 assert not any((Q/n).exists() for n in ['CLAIM.json','STARTED.json','controller.exit','verified.json','failure.json'])
 assert not list(Q.glob('cases/*/TRAIN_STATUS.json'))
def build():
 validate()
 assert not (Q/'cases').exists()
 for n in ('logs','tmp','models','cases'):(Q/n).mkdir(mode=0o700)
 (Q/'openai').symlink_to(BASE/'openai',target_is_directory=True)
 reference=js(BASE/'reference.json')
 parents=js(CADL/'CASE_LOCKS.json')
 source=Q/'worker'
 cases={};evidence={}
 for name in P['order']:
  suite,seed,variant=name.split('_');key=suite+'_'+seed;seed=int(seed)
  args=P[suite]
  parent=CADL/'cases'/(key+'_RA')
  assert sha(parent/'LOCK.json')==parents[parent.name]
  for f,h in js(parent/'LOCK.json').items():assert sha(parent/f)==h,(key,f)
  cpu=js(parent/'FINAL_CPU.json')
  assert cpu['status']=='PASS_CPU_CASE_RECONSTRUCTION' and cpu['contract']==parents[parent.name]
  assert sha(CADL/'models'/parent.name/'stage6.pth')==cpu['checkpoints']['6']['sha256']
  assert all((parent/f).read_text().strip()=='0' for f in ['train_A.exit','evaluate.exit','verify.exit'])
  inp=js(parent/'INPUT.json')
  assert (inp['seed'],inp['suite'],inp['variant'],inp['selector'],inp['execution_expert'])==(seed,suite,'ALIGN','RA',True)
  assert inp['production_budget']==args['steps'] and inp['source_contract']==sha(BASE/'frozen.json')
  assert Path(inp['align_source'])==BASE/'refs'/key/'src' and Path(inp['parent'])==BASE/'shared'/key
  assert all(sha(Path(l['path']))==l['sha256'] for l in inp['labels'].values())
  dest=Q/'cases'/name;dest.mkdir()
  (dest/'openai').symlink_to(BASE/'openai',target_is_directory=True)
  for path in source.glob('*.py'):shutil.copyfile(path,dest/path.name)
  # These are the verified evaluator, EX path and per-seed both-modal bindings.
  for f in ('evaluate.py','losses.py','legacy_losses.py','resolved_random.json','resolved_eval.json'):
   shutil.copyfile(parent/f,dest/f)
  assert sha(dest/'evaluate.py')==P['evaluator_sha256']
  full=Q.parent/'debr_noalign_1225'/'source_original'/key
  # The archive contains the pre-change S layout. Only immutable assets come from it.
  snap=Q.parent/'debr_noalign_1225'/'source_original'/'GOAL_41'/'candidate.py'
  assert sha(snap)=='20d0a11047b1eeabc2c6963d0e86c289b64691ee9e8326ccc33dbcccef6f145d'
  shutil.copyfile(snap,dest/'candidate.py')
  for f in ('losses.py','legacy_losses.py'):assert sha(dest/f)==sha(full/f)
  split=js(full/'INITIAL_SPLIT.json')
  for stage,d in split.items():
   fn=Path(d['path']);d['path']=str(BASE/'scene'/'init_files'/fn.parent.name/fn.name)
   assert sha(d['path'])==d['file_sha256']
   assert sorted(map(int,d['training']))==list(range(20,30)) and sorted(map(int,d['evaluation']))==list(range(20))
   assert not set(d['training'].values()).intersection(d['evaluation'].values())
  emit(dest/'INITIAL_SPLIT.json',split)
  c=js(dest/'resolved_random.json');ev=js(dest/'resolved_eval.json')
  assert c['seed']==seed and c['gamma']==args['gamma'] and c['benchmark_name']=='LIBERO_'+suite
  assert c['train']['n_epochs']==100 and c['train']['batch_size']==10 and c['train']['optimizer']['kwargs']['lr']==.0001
  assert c['data']['demo_limit']==10 and c['data']['seq_len']==8 and c['data']['task_order_index']==0
  assert c['pretrain']==ev['pretrain'] and sha(c['pretrain'])==args['pretrain']
  out=js(parent/'OUTCOMES.json')
  idx=lambda r:(r['stage'],r['task'],r['initial_index'])
  sig=lambda r:(r['env_seed'],r['initial_sha256'],r['initial_file_sha256'],r['noise_sha256'])
  ref={idx(r):sig(r) for r in reference[key]}
  assert len(out)==len(ref)==200 and ref=={idx(r):sig(r) for r in out}
  pop={};valid={};old={};(dest/'manifests').mkdir()
  for t in P['tasks']:
   for f in ['manifests/task%d.json'%t,'ifa_task%d.json'%t]:shutil.copyfile(parent/f,dest/f)
   rows=js(dest/('manifests/task%d.json'%t))['rows']
   pop[t]=len(rows);valid[t]=sum(bool(r['bc_valid']) for r in rows);old[t]=sum(r['task']<t and r['bc_valid'] for r in rows)
   assert any(r['bc_valid'] for r in [r for r in rows if r['task']==t][:4])
   assert all(6<=r['task']<=t for r in rows)
   assert (pop[t]+9)//10==args['batches'][t-6]
  for tag,val in [('POP',pop),('VALID',valid),('OLD',old)]:
   match=next(l.split('=',1)[1] for l in (full/'layout.py').read_text().splitlines() if l.startswith(tag+'='))
   assert ast.literal_eval(match)==val,(key,tag)
  layout="""from pathlib import Path
ARMS=('RBC',)
WORKSPACE=Path(__file__).resolve().parents[2]
DATA_PRIVATE=WORKSPACE/'models'
OUTPUT={'RBC':DATA_PRIVATE/Path(__file__).parent.name}
def model_path(arm,stage):
 assert arm in ('A','RBC')
 return OUTPUT['RBC']/('stage%d.pth'%stage)
def memory_path(arm,task):return OUTPUT[arm]/'memory'/('task%d.pth'%task)
MEMORY_PER_TASK=128
ANCHOR_BATCH=4
RETAIN_WEIGHT=.1
"""
  specs=dict(SEED=seed,SUITE=suite,POP=pop,VALID=valid,OLD=old,EXPECTED=args['steps'],PHYSICAL=args['calls'],GATE_BLOCKS=args['gates'])
  (dest/'layout.py').write_text(layout+''.join(k+'='+repr(v)+'\n' for k,v in specs.items()))
  inp.update(case=name,method=P['variant'],parent_accepted_case=str(parent),parent_accepted_lock_sha256=parents[parent.name],
             admission_optimizer_calls=91,physical_optimizer_calls=args['calls'],gate_blocks=args['gates'],
             history_target=P['rollout_target'],history_loss=P['history_loss_and_probe'])
  emit(dest/'INPUT.json',inp)
  for f in dest.glob('*.py'):compile(f.read_text(),str(f),'exec')
  hashes={str(f.relative_to(dest)):sha(f) for f in sorted(dest.rglob('*')) if f.is_file() and not f.is_symlink()}
  emit(dest/'LOCK.json',hashes)
  cases[name]=dict(run_lock=sha(dest/'LOCK.json'),committed=args['steps'],physical=args['calls'],gate_blocks=args['gates'],admission=91,collection=40,evaluation=200)
  evidence[name]=dict(epochs=400,stage_windows=pop,valid=valid,old_valid=old,paired_eval=200,evaluator_sha256=sha(dest/'evaluate.py'),parent_lock=parents[parent.name],matched_original_S_counts=True)
 assert list(cases)==P['order']
 emit(Q/'CASES.json',cases)
 emit(Q/'BINDINGS.json',evidence)
 print('PREPARED',list(cases))
if __name__=='__main__':build()
