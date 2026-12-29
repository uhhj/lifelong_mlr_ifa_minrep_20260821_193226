"""A single finite, fail-closed experiment queue. Never restart a previously claimed case."""
import datetime as dt,uuid,traceback
from seal import *
PRE=Q.parent/P['prerequisite']
PHASES=('check','preflight','sandbox','train','dryeval','evaluate','verify')
CST=dt.timezone(dt.timedelta(hours=8))
def stamp():return dt.datetime.now(CST).isoformat(timespec='seconds')
def create(p,data):
 with p.open('x') as f:
  f.write(json.dumps(data,indent=2,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def exitcode(path,rc):
 with path.open('x') as f:f.write(str(rc)+'\n')
def read_predecessor(path):
 """Only a verified outcome and clean exit chain release the next experiment."""
 lines=[line.split() for line in (path/'exit.log').read_text().splitlines() if line.strip()]
 if any(len(r)!=3 or r[-1]!='0' for r in lines):raise RuntimeError('predecessor failed, preserve exits')
 seen=tuple(r[1] for r in lines)
 if seen!=PHASES[:len(seen)]:raise RuntimeError('unexpected predecessor phase sequence')
 if seen!=PHASES:return dict(verified=False,awaiting=PHASES[len(seen)],passed=list(seen))
 with (path/'operation.lock').open('rb') as fd:
  try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return dict(verified=False,awaiting='release')
  for f in ('training_done.json','verified.json','index.csv','result.json'):assert (path/f).stat().st_size>0,f
  v=js(path/'verified.json');r=js(path/'result.json')
  assert v['verified'] is True and v['state']==r['state']
  assert v['outcome_sha']==sha(path/'result.json') and v['index_sha']==sha(path/'index.csv')
  assert v['episodes']==sum(v['counts'].values()) and v['episodes']>0 and v['stage']==6
  return dict(verified=True,passed=list(seen),receipt=sha(path/'verified.json'),outcome=v['outcome_sha'],index=v['index_sha'])
def available():
 def data(query):
  return subprocess.check_output(['nvidia-smi','--query-'+query,'--format=csv,noheader,nounits'],timeout=25,text=True).strip()
 procs=data('compute-apps=pid')
 smi=data('gpu=index,memory.free,temperature.gpu').splitlines();assert len(smi)==1
 index,vram,temp=map(int,smi[0].split(','));assert index==0
 ram=int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))//1024
 disk=shutil.disk_usage(Q).free//(1024**2)
 return dict(free_vram=vram,temperature=temp,available_ram=ram,disk_free=disk,compute_idle=not bool(procs),
             ready=not procs and vram>=21000 and ram>=21000 and temp<83 and disk>12288)
def trainargs(d):
 return [PY,'-Bu','-m','torch.distributed.run','--rdzv_backend=c10d','--rdzv_endpoint=127.0.0.1:0','--nproc_per_node=1',
         '--max_restarts=0','--rdzv_id='+uuid.uuid4().hex,str(d/'train.py'),'RBC']
class Serial:
 def __init__(self,digest,cases):
  self.cases=cases;self.digest=digest;self.finished=[];self.current=None;self.phase=None
 def status(self,phase,**info):
  row=dict(phase=phase,time=stamp(),pid=os.getpid(),contract=self.digest,current=self.current,completed=self.finished,
           pending=[n for n in self.cases if n not in self.finished and n!=self.current],**info)
  emit(Q/'STATUS.json',row)
  if phase!=self.phase:print(json.dumps(row,ensure_ascii=True),flush=True)
  self.phase=phase
 def holdcheck(self):
  if (Q/'HOLD').exists():raise RuntimeError('manual hold')
 def ready(self,kind):
  stable=0
  while True:
   self.holdcheck()
   r=available()
   stable=stable+1 if r['ready'] else 0
   if stable>=2:return r
   self.status('WAIT_RESOURCES',next_phase=kind,resources=r)
   time.sleep(5 if stable else 60)
 def await_predecessor(self):
  while True:
   self.holdcheck()
   meta=read_predecessor(PRE)
   if meta['verified']:return meta
   self.status('WAIT_PREDECESSOR',prerequisite=P['prerequisite'],predecessor=meta)
   time.sleep(45)
 def dispatch(self,stage,args,c,d,receipt,log,cpu=False):
  self.holdcheck()
  assert not receipt.exists() and not log.exists()
  if not cpu:
   self.ready(stage)
   assert read_predecessor(PRE)==self.meta and sha(Q/'frozen.json')==self.digest
  self.holdcheck()
  with log.open('x') as out:
   proc=subprocess.Popen(args,cwd=Q,env=env(c,cpu),stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
   self.status(stage,worker=proc.pid,log=log.name)
   print(stamp(),stage,self.current,proc.pid,flush=True)
   rc=proc.wait()
  exitcode(receipt,rc);print(stamp(),stage,self.current,'exit',rc,flush=True)
  if rc:raise RuntimeError('%s failed for %s with %d'%(stage,self.current,rc))
 def run(self):
  self.meta=self.await_predecessor()
  verify_seal(self.digest)
  self.ready('TRAIN')
  assert self.meta==read_predecessor(PRE)
  assert not list((Q/'models').iterdir())
  create(Q/'STARTED.json',dict(at=stamp(),contract=self.digest,predecessor=self.meta,order=list(self.cases)))
  for n,c in self.cases.items():
   self.current=n;d=Q/'cases'/n
   verify_seal(self.digest)
   assert not (Q/'models'/n).exists()
   for f in ('TRAIN_STATUS.json','EVALUATION_STARTED.json','TRAIN_RBC.json','GATES.jsonl','OUTCOMES.json','FINAL_CPU.json','START.json'):
    assert not (d/f).exists(),f
   create(d/'START.json',dict(time=stamp(),case=n,contract=c['run_lock']))
   self.dispatch('TRAIN',trainargs(d),c,d,d/'train_RBC.exit',Q/'logs'/('train_'+n+'.log'))
   a=js(d/'TRAIN_RBC.json')
   assert a['epochs']==len(js(d/'EPOCHS_RBC.json'))==400 and a['steps']==c['committed'] and a['gate_blocks']==c['gate_blocks']
   assert a['physical_calls_observed']==dict(production=c['physical'],admission=91)
   for t in P['tasks']:
    assert (d/('collect_RBC_%d.exit'%t)).read_text().strip()=='0'
    assert len(js(d/('COLLECTION_OUTCOMES_RBC_%d.json'%t)))==10
    assert sha(Q/'models'/n/('stage%d.pth'%t))==a['checkpoints'][str(t)]
   assert not (d/'EVALUATION_STARTED.json').exists() and not (d/'OUTCOMES.json').exists()
   self.dispatch('EVALUATE',[PY,'-Bu',str(d/'evaluate.py')],c,d,d/'evaluate.exit',Q/'logs'/('evaluate_'+n+'.log'))
   assert js(d/'EVALUATION_COMPLETE.json')['episodes']==len(js(d/'OUTCOMES.json'))==200
   self.dispatch('RECONSTRUCT',[PY,'-Bu','final_cpu.py',n],c,d,d/'verify.exit',Q/'logs'/('verify_'+n+'.log'),True)
   assert js(d/'FINAL_CPU.json')['status']=='PASS_CPU_CASE_RECONSTRUCTION'
   self.finished.append(n);self.current=None
  self.dispatch('VERIFY_ALL',[PY,'-Bu','verify.py',self.digest],c,Q,Q/'verification.exit',Q/'logs/verification.log',True)
  assert js(Q/'verified.json')['verified'] is True
  self.status('VERIFIED_SERVER',evidence=sha(Q/'verified.json'))
def main():
 os.umask(0o077)
 assert __debug__ and len(sys.argv)==2 and Q==Path.cwd() and Path(sys.executable).resolve()==Path(PY).resolve()
 with (Q/'queue.lock').open('x') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert not any((Q/n).exists() for n in ('CLAIM.json','STARTED.json','verified.json','controller.exit','failure.json'))
  digest=sys.argv[1];q=None
  try:
   cases=verify_seal(digest)
   create(Q/'CLAIM.json',dict(time=stamp(),contract=digest,pid=os.getpid(),order=list(cases),prerequisite=P['prerequisite']))
   q=Serial(digest,cases);q.run()
  except BaseException as exc:
   error=dict(at=stamp(),phase=getattr(q,'phase',None),case=getattr(q,'current',None),reason=repr(exc),trace=traceback.format_exc())
   emit(Q/'failure.json',error)
   if q:q.status('HOLD',failure=repr(exc))
   exitcode(Q/'controller.exit',1)
   raise
  exitcode(Q/'controller.exit',0)
if __name__=='__main__':main()
