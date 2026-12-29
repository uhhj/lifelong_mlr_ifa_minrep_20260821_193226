"""Offline check and launch environment for the six pre-bound cases."""
from prepare import *
import subprocess,fcntl
PY=str(BASE/'env/bin/python')
def env(run,cpu=False):
 e=os.environ.copy()
 for key in ('PYTHONPATH','PYTHONHOME','PYTHONOPTIMIZE','LD_PRELOAD','RANK','WORLD_SIZE','LOCAL_RANK','MASTER_PORT','MASTER_ADDR'):
  e.pop(key,None)
 e.update(PATH=str(BASE/'env/bin')+':'+e['PATH'],PYTHONNOUSERSITE='1',PYTHONUNBUFFERED='1',
          PYTHONDONTWRITEBYTECODE='1',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
          PYTHONHASHSEED='0',CUDA_VISIBLE_DEVICES='' if cpu else '0',TOKENIZERS_PARALLELISM='false',
          TMPDIR=str(Q/'tmp'),WANDB_MODE='disabled',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
          MUJOCO_EGL_DEVICE_ID='0',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',RUN_LOCK=run['run_lock'])
 return e
def checkcases():
 cases=js(Q/'CASES.json');assert list(cases)==P['order']
 assert len(cases)==6 and sum(row['physical'] for row in cases.values())==P['calls']
 assert sum(row['committed'] for row in cases.values())==P['commits']
 for name,row in cases.items():
  d=Q/'cases'/name
  assert sha(d/'LOCK.json')==row['run_lock']
  for f,h in js(d/'LOCK.json').items():assert sha(d/f)==h,(name,f)
  for f in (Q/'worker').glob('*.py'):assert sha(d/f.name)==sha(f),(name,f)
  assert (d/'openai').resolve()==(BASE/'openai').resolve()
  assert sha(d/'evaluate.py')==P['evaluator_sha256']
 return cases
def check():
 validate();cases=checkcases();checks={}
 assert not (Q/'READY.json').exists()
 for name,c in cases.items():
  print('checking',name,flush=True)
  log=Q/'logs'/('cpu_'+name+'_'+str(time.time_ns())+'.log')
  with log.open('xb') as f:
   r=subprocess.run([PY,'-Bu','smoke.py',name],cwd=Q,env=env(c,True),stdout=f,stderr=subprocess.STDOUT)
  if r.returncode:
   print(log.read_text(errors='replace')[-1900:]);raise RuntimeError('CPU preflight failed '+name)
  out=json.loads(log.read_text().splitlines()[-1])
  assert out['case']==name and out['contract']==c['run_lock'] and out['status']=='PASS_CPU_PRECHECK'
  assert out['optimizer_calls']==out['environments']==out['formal_episodes']==0 and out['variable_lengths']==8
  checks[name]=out
 emit(Q/'PREFLIGHT.json',dict(verified=True,tests=checks,dependencies={f:sha(Q/f) for f in ('preflight.py','smoke.py','final_cpu.py','prepare.py','CASES.json','BINDINGS.json','protocol.json')}))
 print('PASS_CPU_6',flush=True)
if __name__=='__main__':
 os.umask(0o077)
 with (Q/'cpu.lock').open('a') as fd:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  check()
