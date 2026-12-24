"""Remote-only finite queue. No relaunch of claimed work or partial formal evaluation."""
import os,sys,subprocess,time,fcntl,statistics,traceback,collections
from prepare import *
py=str(ROOT/'env/bin/python')
logs=ROOT/'logs';lock=open(ROOT/'engine.lock','a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def emit(p,v):
 p=Path(p);q=p.with_suffix('.new');q.write_text(json.dumps(v,indent=1));q.replace(p)
def echo(s):print(time.strftime('%F %T'),s,flush=True)
def sample():
 row=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True).strip().split(',')
 mem=int(next(l.split()[1] for l in open('/proc/meminfo') if l.startswith('MemAvailable:')))//1024
 return int(row[0]),int(row[1]),mem
def launch(job,cmd,ret,envp):
 with (logs/(job+'.log')).open('x') as f:
  p=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=envp,start_new_session=True)
 echo('launched %s pid=%d'%(job,p.pid));emit(logs/(job+'.pid.json'),dict(pid=p.pid,time=time.time(),job=job))
 return (p,ret)
def run():
 check()
 assert sys.version_info[:3]==(3,8,20)
 assert sha('frozen.json')==sys.argv[1]
 for suite in protocol['suites']:
  for n in ('sim2','model'):
   assert (logs/(n+'_'+suite+'.exit')).read_text().strip()=='0'
 assert not Path('started.json').exists()
 seeds=protocol['seeds'];selectors=protocol['selectors']
 keys=[suite+'_'+str(seed) for suite in protocol['suites'] for seed in seeds]
 jobs=[k+'_'+s for k in keys for s in selectors];assert len(set(jobs))==18
 emit('started.json',dict(pid=os.getpid(),time=time.time(),jobs=jobs,contract=sha('frozen.json')))
 envp=dict(os.environ,PYTHONUNBUFFERED='1',CUDA_VISIBLE_DEVICES='0',PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONHASHSEED='0',TOKENIZERS_PARALLELISM='false',TMPDIR=str(ROOT/'tmp'),WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONNOUSERSITE='1')
 torch=[py,'-Bu','-m','torch.distributed.run','--standalone','--nproc_per_node=1']
 active={};completed=set();errors={};prepared=set();train=set();evaluated=set();ready=set()
 def spawn(tag,kind,name):
  args=envp.copy()
  if kind=='prep':
   cmd=torch+['prepare.py',name];ret=logs/(tag+'.exit')
  else:
   d=ROOT/'cases'/name;key,sel=name.rsplit('_',1)
   args['RUN_LOCK']=js(ROOT/'shared'/key/'READY.json')[sel]
   assert args['RUN_LOCK']==sha(d/'LOCK.json')
   if kind=='train':
    ret=d/'train_A.exit';cmd=torch+[str(d/'train.py'),'A']
   elif kind=='eval':
    assert not (d/'EVALUATION_STARTED.json').exists()
    ret=d/'evaluate.exit';cmd=[py,'-Bu',str(d/'evaluate.py')]
   else:
    args['CUDA_VISIBLE_DEVICES']='';ret=d/'verify.exit';cmd=[py,'-Bu','final_cpu.py',name]
  active[tag]=launch(tag,cmd,ret,args)
 t0=time.time();last=0;hist=collections.deque(maxlen=12)
 while len(evaluated)<18:
  for tag,(p,ret) in list(active.items()):
   rc=p.poll()
   if rc is None:continue
   ret.write_text(str(rc)+'\n');del active[tag];kind,name=tag.split('-',1)
   echo('exit %s %d'%(tag,rc))
   if rc!=0:errors[tag]=rc;continue
   completed.add(tag)
   if kind=='prep':prepared.add(name)
   elif kind=='train':train.add(name)
   elif kind=='eval':evaluated.add(name)
  if errors and not active:raise RuntimeError(errors)
  gpu,free,ram=sample();hist.append(gpu)
  now=time.time();avg=round(statistics.mean(hist),1)
  with open('gpu.csv','a') as f:f.write('%d,%d,%d,%d,%s\n'%(now,gpu,free,ram,'+'.join(active)))
  for suite in protocol['suites']:
   if suite in ready:continue
   inputs=js(ROOT/'refs'/(suite+'_41')/'INPUT.json')
   assets=[(ROOT/'inputs'/Path(x['hdf5']).name,x['hdf5_sha256']) for x in inputs['labels'].values()]+[(ROOT/'inputs/pytorch_model.bin',protocol['clip'])]
   if not all(p.is_file() for p,h in assets):continue
   for p,h in assets:assert sha(p)==h,p
   ready.add(suite);echo('input hashes verified '+suite)
  status=dict(time=time.time(),pid=os.getpid(),ready=sorted(ready),prepared=sorted(prepared),active={k:v[0].pid for k,v in active.items()},trained=sorted(train),evaluated=sorted(evaluated),errors=errors,gpu=gpu,average_last_12=avg,free_MiB=free,available_RAM_MiB=ram)
  emit('STATUS.json',status)
  if len(evaluated)==18:break
  if errors:time.sleep(10);continue
  ntrain=sum(k.startswith('train-') for k in active)
  nexport=sum(k.startswith('prep-') for k in active)
  neval=sum(k.startswith('eval-') for k in active)
  def pending(kind,names):return [n for n in names if kind+'-'+n not in completed and kind+'-'+n not in active]
  exports=pending('prep',[k for k in keys if k.split('_')[0] in ready])
  tr=pending('train',[n for n in jobs if n.rsplit('_',1)[0] in prepared])
  ev=pending('eval',[n for n in jobs if n in train])
  # Respect memory headroom of 10 simultaneous MuJoCo renderers; keep one evaluation wave.
  if now-last>=15:
   kind=None
   if tr and ntrain<(2 if neval else protocol['parallel_train_max']) and free>5700 and ram>(15500 if neval else 6100) and (ntrain<2 or avg<protocol['gpu_target']):
    kind,name='train',tr[0]
   elif exports and not nexport and not neval and ntrain<=3 and free>9300 and ram>9000:
    kind,name='prep',exports[0]
   elif ev and not neval and not nexport and ntrain<=2 and ram>21000 and free>11000:
    kind,name='eval',ev[0]
   if kind:
    spawn(kind+'-'+name,kind,name);last=time.time()
  time.sleep(5 if active else 15)
 assert not active and not errors and len(train)==len(evaluated)==18
 check()
 echo('science complete')
if __name__=='__main__':
 try:run()
 except BaseException:
  traceback.print_exc();emit('FAILURE.json',dict(time=time.time(),log='logs/controller.log'));raise
