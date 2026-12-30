"""Finite continuation: stagger simulator jobs, preserve every completed epoch and original audit."""
from lane_sim import *
import controller as ctl
GOAL=P['order'][:3]
OBJ=P['order'][3:]
TOOLS=('stage_worker.py','stage_resume.py','lane_segment.py','lane_sim.py','lane_queue.py','release_once.py','start_two.py')
def case(n):return Q/'cases'/n
def state(n):return js(case(n)/'TRAIN_STATUS.json')
def done(p):return p.is_file() and p.read_text().strip()=='0'
def one(n,stage,skip,cases):
 c=cases[n];d=case(n)
 assert not (d/'EVALUATION_STARTED.json').exists() and not (d/'train_RBC.exit').exists()
 assert not (d/('COLLECTION_STARTED_RBC_%d.json'%stage)).exists()
 assert not (d/('STAGE_RBC_%d.json'%stage)).exists()
 if stage==6:
  assert n in OBJ and skip==0 and not (d/'START.json').exists() and not (Q/'models'/n).exists()
  create(d/'START.json',dict(time=stamp(),case=n,contract=c['run_lock'],mode='parallel_stagewise'))
 else:
  assert js(d/'START.json')['contract']==c['run_lock']
  if not skip:
   assert not (d/('TRAIN_INPUT_RBC_%d.json'%stage)).exists()
   assert done(d/('collect_RBC_%d.exit'%(stage-1))) and js(d/('COLLECTION_STATE_PARITY_RBC_%d.json'%(stage-1)))['parent_all_state_exact']
  else:
   assert state(n)['phase']=='yield_at_epoch' and state(n)['epoch_complete']==skip and state(n)['stage']==stage
   assert done(d/('train_RBC_%d_until_%d.exit'%(stage,skip)))
   assert js(d/('YIELD_%d_%d.json'%(stage,skip)))['recovery']==sha(Q/'models'/n/'recovery.pth')
 baseid=str(stage)+('_from_'+str(skip) if skip else '')
 if n in GOAL:
  assert n!=LEAD and stage>=7
  args=[str(Q/'lane_segment.py'),n,str(stage),str(skip)]
 else:
  assert not skip
  args=[str(Q/'stage_worker.py'),n,str(stage)]
 e=env(c);e.update(STAGE_RUNNER_SHA=sha(Q/'stage_worker.py'),RESUME_SHA=sha(Q/'stage_resume.py'),LANE_SHA=sha(Q/'lane_segment.py'))
 cmd=trainargs(d)[:-2]+args
 assert not (d/('LANE_'+baseid+'.json')).exists()
 log=Q/'logs'/('train_'+n+'_'+baseid+'.log')
 with log.open('x') as f:
  p=subprocess.Popen(cmd,cwd=Q,env=e,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 create(d/('LANE_'+baseid+'.json'),dict(pid=p.pid,case=n,launched=stamp(),contract=c['run_lock'],stage=stage,skip=skip,log=log.name,runner=sha(args[0])))
 print(stamp(),'TRAIN',n,stage,skip,p.pid,flush=True)
 return p
def train_receipt(n,t,c):
 assert t==9 and n!=LEAD
 d=case(n);dst=Q/'models'/n
 h=js(d/'EPOCHS_RBC.json');grads=js(d/'GRADIENTS_RBC.json')
 gates=[json.loads(row) for row in (d/'GATES.jsonl').read_text().splitlines()]
 assert len(h)==400 and [(e['stage'],e['epoch']) for e in h]==[(6+i//100,i%100) for i in range(400)]
 assert h[-1]['steps']==c['committed'] and h[-1]['physical_optimizer_calls']==c['physical'] and len(gates)==c['gate_blocks']
 assert h[-1]['physical_calls_observed']==dict(production=c['physical'],admission=91)
 assert all(done(d/('train_RBC_%d.exit'%u)) and done(d/('collect_RBC_%d.exit'%u)) for u in range(6,10))
 cps={str(u):sha(dst/('stage%d.pth'%u)) for u in range(6,10)}
 for u in range(6,10):
  assert cps[str(u)]==audit_col(n,u)['source_sha256']==js(d/('READY_FOR_COLLECTION_%d.json'%u))['checkpoint']
 create(d/'TRAIN_RBC.json',dict(status='PASS_EXECUTION_PENDING_FINAL',variant='GATED_ROLLOUT_BC',alignment=True,physical_calls_observed=h[-1]['physical_calls_observed'],epochs=400,steps=c['committed'],physical_optimizer_calls=c['physical'],gate_blocks=len(gates),Q_accepts=sum(g['accepted']=='Q' for g in gates),summed_epoch_seconds=sum(x['seconds'] for x in h),gradient_autograd_calls=sum(x['extra_autograd_calls'] for x in grads),training_collection_episodes=40,checkpoints=cps,execution='four_verified_stage_exits'))
 exitcode(d/'train_RBC.exit',0)
def train_ok(n,c):
 d=case(n);a=js(d/'TRAIN_RBC.json')
 assert done(d/'train_RBC.exit') and len(js(d/'EPOCHS_RBC.json'))==a['epochs']==400
 assert a['steps']==c['committed'] and a['gate_blocks']==c['gate_blocks'] and a['physical_calls_observed']==dict(production=c['physical'],admission=91)
 for t in range(6,10):assert audit_col(n,t)['source_sha256']==a['checkpoints'][str(t)]
 assert not any((d/f).exists() for f in ('EVALUATION_STARTED.json','OUTCOMES.json','EVALUATION_COMPLETE.json','evaluate.exit','verify.exit'))
class Pool:
 def __init__(self,seal):
  self.tools=seal;self.queue_fd=None;self.retired=False
  self.cases=verify_seal(CONTRACT)
  check_pre();not_held()
  ctl.read_predecessor=accepted_after_repair
  self.queue=ctl.Serial(CONTRACT,self.cases)
  self.queue.meta=js(Q/'STARTED.json')['predecessor']
  self.status_code=None
 def check(self):
  check_pre();not_held()
  assert self.tools=={k:sha(Q/k) for k in TOOLS}
  assert self.cases==verify_seal(CONTRACT)
 def update(self,phase,**fields):
  item=dict(phase=phase,contract=CONTRACT,time=stamp(),pid=os.getpid(),handoff_complete=self.retired,completed=self.queue.finished,**fields)
  emit(Q/'PARALLEL_STATUS.json',item)
  if self.status_code!=phase:print(stamp(),phase,fields,flush=True)
  self.status_code=phase
  if self.retired and phase not in ('VERIFIED_SERVER','EVALUATING'):self.queue.status(phase,parallel=fields)
 def init(self):
  self.check();x=js(Q/'TRIPLE_FIRST.json')
  assert js(Q/'STATUS.json')==x['first'] and js(Q/'CLAIM.json')['pid']==x['first']['pid']
  assert x['runner']==self.tools['stage_worker.py'] and x['manager']==self.tools['start_two.py']
  assert not any((case(n)/'START.json').exists() for n in OBJ)
  assert not any((Q/f).exists() for f in ('parallel.claim.json','parallel.exit','controller.exit','verified.json','serial_handoff'))
  create(Q/'parallel.claim.json',dict(pid=os.getpid(),time=stamp(),contract=CONTRACT,tools=self.tools,scope='continue GOAL 42/43 after Task 6, absorb GOAL 41 at first train exit, then OBJECT 41/42/43',max_trainers=3,max_simulators=1))
  self.update('WAIT_FIRST_COLLECTION')
  while not (Q/'head.exit').exists():
   not_held();time.sleep(4)
  assert done(Q/'head.exit') and js(Q/'head.completed.json')['tasks']==GOAL[1:]
  for n in GOAL[1:]:audit_col(n,6)
 def retire_after_training(self):
  # The waiting serial dispatcher honors its own HOLD at the next dispatch, *after* recording its child's training exit.
  assert not self.retired and not (Q/'HOLD').exists()
  original=js(Q/'TRIPLE_FIRST.json')['first']
  assert js(Q/'STATUS.json')==original and original['phase']=='TRAIN' and original['current']==LEAD
  assert state(LEAD)['stage']==9 and not (BASE_D/'EVALUATION_STARTED.json').exists()
  self.check();self.update('WAIT_SERIAL_TRAIN_EXIT')
  token=dict(action='handover_at_completed_original_train_exit',owner=os.getpid(),previous=original['pid'],time=stamp(),contract=CONTRACT)
  create(Q/'HOLD',token)
  while not (Q/'controller.exit').exists():
   assert js(Q/'HOLD')==token and not (BASE_D/'EVALUATION_STARTED.json').exists()
   assert Path('/proc/%d'%original['pid']).exists() or (Q/'controller.exit').exists()
   time.sleep(5)
  self.queue_fd=(Q/'queue.lock').open('r')
  fcntl.flock(self.queue_fd,fcntl.LOCK_EX)
  x=js(Q/'failure.json')
  assert js(Q/'HOLD')==token and (Q/'controller.exit').read_text().strip()=='1'
  assert x['case']==LEAD and x['phase']=='TRAIN' and x['reason']=="RuntimeError('manual hold')"
  assert js(Q/'STATUS.json')['phase']=='HOLD'
  train_ok(LEAD,self.cases[LEAD]);check_pre()
  arc=Q/'serial_handoff';arc.mkdir(mode=0o700)
  names=('CLAIM.json','STATUS.json','controller.exit','failure.json','HOLD')
  old={k:sha(Q/k) for k in names}
  create(arc/'handover.json',dict(time=stamp(),old=old,contract=CONTRACT,trigger=token,training_exit=0,evaluation_not_started=True))
  for k in names:
   (Q/k).rename(arc/k)
   assert sha(arc/k)==old[k]
  create(Q/'CLAIM.json',dict(time=stamp(),contract=CONTRACT,pid=os.getpid(),order=list(self.cases),prerequisite=P['prerequisite'],handover=sha(arc/'handover.json'),parallel=sha(Q/'parallel.claim.json')))
  self.retired=True;self.update('SERIAL_RETIRED');self.check()
 def await_window(self,after=None):
  if self.retired:return
  self.update('WAIT_GOAL41_WINDOW',after=after)
  while True:
   not_held()
   x=state(LEAD)
   if x['stage']==9 and ((x.get('epoch_complete',0)>=87) or x['phase']=='training_collection'):
    self.retire_after_training();return
   assert not (Q/'controller.exit').exists() and Path('/proc/%d'%x['pid']).exists()
   if x['phase']=='train' and x['epoch_complete']<75 and (after is None or x['stage']>after):return
   time.sleep(6)
 def train(self,names,t):
  pending={n:0 for n in names}
  while pending:
   self.await_window()
   self.check()
   resources=room(not self.retired)
   self.update('PARALLEL_TRAIN',lanes=pending,stage=t,resources=resources)
   ps={};remaining={};waiting=[];failures=[]
   try:
    for n,skip in pending.items():
     not_held();ps[n]=one(n,t,skip,self.cases)
     if n!=names[-1]:time.sleep(5)
   finally:
    while ps:
     for n,p in list(ps.items()):
      rc=p.poll()
      if rc is None:continue
      d=case(n);a=state(n)
      print(stamp(),'TRAIN_EXIT',n,t,rc,a,flush=True)
      if rc:
       exitcode(d/('train_RBC_%d_start_%d.error.exit'%(t,pending[n])),rc)
       failures.append((n,rc))
      elif a['phase']=='yield_at_epoch':
       y=a['epoch_complete'];j=js(d/('YIELD_%d_%d.json'%(t,y)))
       assert y>pending[n] and y<100 and not self.retired
       exitcode(d/('train_RBC_%d_until_%d.exit'%(t,y)),rc)
       remaining[n]=y;waiting.append(j['lead']['stage'])
      else:
       assert a['stage']==t and a['phase']=='awaiting_collection' and a['epoch_complete']==100
       assert js(d/('READY_FOR_COLLECTION_%d.json'%t))['exact_saved_state']
       exitcode(d/('train_RBC_%d.exit'%t),rc)
      del ps[n]
     if ps:time.sleep(4)
   assert not failures,failures
   if waiting:self.await_window(max(waiting))
   pending=remaining
  for n in names:
   self.await_window();self.check()
   self.update('SERIAL_COLLECTION',case=n,stage=t)
   collect(n,t,self.cases[n],not self.retired)
   if t==9:train_receipt(n,t,self.cases[n])
 def evaluate(self,names):
  assert self.retired and self.queue_fd
  self.check();self.update('EVALUATING',suite=names[0].split('_')[0])
  with (Q/'simulation.lock').open('a') as f:
   fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   for n in names:
    self.check()
    d=case(n);c=self.cases[n];train_ok(n,c)
    self.queue.current=n
    self.queue.dispatch('EVALUATE',[PY,'-Bu',str(d/'evaluate.py')],c,d,d/'evaluate.exit',Q/'logs'/('evaluate_'+n+'.log'))
    assert js(d/'EVALUATION_COMPLETE.json')['episodes']==len(js(d/'OUTCOMES.json'))==200
    self.queue.dispatch('RECONSTRUCT',[PY,'-Bu','final_cpu.py',n],c,d,d/'verify.exit',Q/'logs'/('verify_'+n+'.log'),True)
    assert js(d/'FINAL_CPU.json')['status']=='PASS_CPU_CASE_RECONSTRUCTION'
    self.queue.finished.append(n);self.queue.current=None
    self.update('EVALUATING',case_complete=n)
 def run(self):
  for t in (7,8,9):self.train(GOAL[1:],t)
  if not self.retired:
   while state(LEAD)['stage']!=9:time.sleep(6);not_held()
   self.retire_after_training()
  self.evaluate(GOAL)
  for t in (6,7,8,9):self.train(OBJ,t)
  self.evaluate(OBJ)
  self.check()
  assert self.queue.finished==P['order']
  self.queue.dispatch('VERIFY_ALL',[PY,'-Bu','verify.py',CONTRACT],self.cases[OBJ[-1]],Q,Q/'verification.exit',Q/'logs/verification.log',True)
  assert js(Q/'verified.json')['verified'] is True
  self.queue.status('VERIFIED_SERVER',evidence=sha(Q/'verified.json'))
  self.update('VERIFIED_SERVER',evidence=sha(Q/'verified.json'))
  exitcode(Q/'controller.exit',0)
if __name__=='__main__':
 os.umask(0o077)
 assert __debug__ and Q==Path.cwd() and Path(sys.executable).resolve()==Path(PY).resolve()
 files={k:sha(Q/k) for k in TOOLS}
 assert hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()==sys.argv[1]
 with (Q/'parallel_owner.lock').open('a') as owner:
  fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not (Q/'parallel.claim.json').exists()
  pool=Pool(files)
  try:
   pool.init()
   with (Q/'parallel.lock').open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX)
    pool.run()
  except BaseException as exc:
   create(Q/'parallel.error.json',dict(time=stamp(),phase=pool.status_code,reason=repr(exc),trace=traceback.format_exc()))
   exitcode(Q/'parallel.exit',1);raise
  exitcode(Q/'parallel.exit',0)
