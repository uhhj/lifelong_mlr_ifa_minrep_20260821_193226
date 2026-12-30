"""Serialized simulator for the staged lanes. Do not touch the original GOAL 41 process."""
from controller import *
from release_once import accepted_after_repair,CONTRACT
LEAD=P['order'][0]
BASE_D=Q/'cases'/LEAD
def check_pre():
 assert accepted_after_repair(PRE)==js(Q/'STARTED.json')['predecessor']
 assert sha(Q/'frozen.json')==CONTRACT
def not_held():
 for f in ('failure.json','HOLD','parallel.error.json','head.error.json'):
  if (Q/f).exists():raise RuntimeError('hold: '+f)
def idle_unless_lead(lead):
 ids=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],timeout=25,text=True).strip().splitlines()
 if not lead:return not ids
 a=js(BASE_D/'TRAIN_STATUS.json');s=js(Q/'STATUS.json')
 assert s['phase']=='TRAIN' and s['current']==LEAD and s['worker']==js(Q/'TRIPLE_FIRST.json')['first']['worker']
 assert Path('/proc/%s'%s['worker']).exists() and a['pid']==js(Q/'TRIPLE_FIRST.json')['lead_stage']['pid']
 return ids==[str(a['pid'])] and a['phase']=='train' and a.get('epoch_complete',100)<78
def room(lead):
 stable=0
 while True:
  not_held()
  v=available()
  ok=idle_unless_lead(lead) and v['available_ram']>=(21900 if lead else 21000) and v['free_vram']>=(19500 if lead else 21000) and v['temperature']<82 and v['disk_free']>14000
  stable=stable+1 if ok else 0
  if stable==2:return v
  if not ok:print(stamp(),'resource wait',v,flush=True)
  time.sleep(5 if ok else 20)
def audit_col(n,t):
 d=Q/'cases'/n;dst=Q/'models'/n
 tag='RBC_%d'%t
 assert (d/('collect_'+tag+'.exit')).read_text().strip()=='0'
 s=js(d/('COLLECTION_STARTED_'+tag+'.json'));ch=sha(dst/('stage%d.pth'%t))
 m=js(d/('MEMORY_'+tag+'.json'));r=js(d/('COLLECTION_OUTCOMES_'+tag+'.json'))
 assert s['cp_sha256']==m['source_sha256']==ch and m['cache_sha256']==sha(dst/'memory'/('task%d.pth'%t))
 assert m['collection_outcomes_sha256']==sha(d/('COLLECTION_OUTCOMES_'+tag+'.json'))
 assert m['training_attempts']==s['attempt_budget']==len(r)==10 and m['optimizer_updates']==0
 assert sorted(x['initial_index'] for x in r)==list(range(20,30)) and all(x['attempt']==1 and x['cp_sha256']==ch and x['task']==t for x in r)
 assert m['collection_successes']==sum(bool(x['success']) for x in r) and 0<=m['count']<=128
 return m
def collect(n,t,c,lead):
 assert n in P['order'][1:] and t in P['tasks']
 d=Q/'cases'/n;dst=Q/'models'/n;tag='RBC_%d'%t
 v=js(d/('READY_FOR_COLLECTION_%d.json'%t))
 assert v['case']==n and v['stage']==t and v['contract']==c['run_lock'] and v['exact_saved_state']
 assert v['checkpoint']==sha(dst/('stage%d.pth'%t))==js(d/('STAGE_'+tag+'.json'))['sha256']
 assert v['recovery']==sha(dst/'recovery.pth') and (d/('train_'+tag+'.exit')).read_text().strip()=='0'
 assert not (dst/'memory'/('task%d.pth'%t)).exists() and not (d/'EVALUATION_STARTED.json').exists()
 for k in ('COLLECTION_STARTED_','COLLECTION_OUTCOMES_','MEMORY_','COLLECTION_STATE_PARITY_','COLLECTION_ADMISSION_'):
  assert not (d/(k+tag+'.json')).exists()
 log=d/('collect_'+tag+'.log');receipt=d/('collect_'+tag+'.exit')
 assert not log.exists() and not receipt.exists()
 with (Q/'simulation.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  resources=room(lead);check_pre();not_held()
  assert idle_unless_lead(lead)
  print(stamp(),'COLLECT',n,t,resources,flush=True)
  with log.open('x') as out:
   proc=subprocess.Popen([PY,'-B',str(d/'collect.py'),'RBC',str(t)],cwd=d,env=env(c),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   create(d/('OFFLINE_COLLECT_%d.json'%t),dict(time=stamp(),pid=proc.pid,contract=c['run_lock'],resources=resources))
   rc=proc.wait()
  exitcode(receipt,rc)
  assert rc==0,(n,t,rc)
  m=audit_col(n,t)
  assert v['recovery']==sha(dst/'recovery.pth') and v['checkpoint']==m['source_sha256']
  create(d/('COLLECTION_STATE_PARITY_'+tag+'.json'),dict(status='PASS',parent_all_state_exact=True,memory_sha256=m['cache_sha256'],environments=10,method='staged_immutable_full_training_snapshot',recovery=v['recovery']))
  print(stamp(),'COLLECTED',n,t,m['collection_successes'],m['count'],flush=True)
def head():
 assert __debug__ and sha(Path(__file__))==sys.argv[1] and Q==Path.cwd()
 cases=verify_seal(CONTRACT);check_pre();not_held()
 assert js(Q/'TRIPLE_FIRST.json')['runner']==sha(Q/'stage_worker.py')
 create(Q/'head.claim.json',dict(time=stamp(),pid=os.getpid(),contract=CONTRACT,scope=P['order'][1:3],stage=6))
 while not (Q/'TRIPLE_T6_DONE.json').exists():
  not_held()
  for n in P['order'][1:3]:
   d=Q/'cases'/n
   if (d/'train_RBC_6.exit').exists():assert (d/'train_RBC_6.exit').read_text().strip()=='0'
  time.sleep(4)
 for n in P['order'][1:3]:
  assert js(BASE_D/'TRAIN_STATUS.json')['stage']==7
  collect(n,6,cases[n],True)
 create(Q/'head.completed.json',dict(time=stamp(),tasks=P['order'][1:3],stage=6))
if __name__=='__main__':
 os.umask(0o077)
 with (Q/'parallel.lock').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not (Q/'head.claim.json').exists()
  try:head()
  except BaseException as exc:
   create(Q/'head.error.json',dict(time=stamp(),reason=repr(exc),trace=traceback.format_exc()))
   exitcode(Q/'head.exit',1);raise
  exitcode(Q/'head.exit',0)
