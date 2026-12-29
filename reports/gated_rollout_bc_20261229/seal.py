"""Seal immutable staging files only after all six offline tests succeed."""
from preflight import *
def verify_seal(expected):
 assert __debug__ and sys.version_info[:3]==(3,8,20)
 assert Q.name==P['root'] and sha(Q/'frozen.json')==expected==js(Q/'READY.json')['frozen_sha256']
 for f,h in js(Q/'frozen.json').items():assert sha(Q/f)==h,f
 for f,h in P['assets'].items():assert sha(Q.parent/f)==h,f
 for f,h in P['pre_sha'].items():assert sha(Q.parent/P['prerequisite']/f)==h,f
 assert list(js(Q/'CASES.json'))==P['order']==js(Q/'READY.json')['order']
 return checkcases()
def seal(package):
 assert sha(Q/'package.json')==package
 validate();cases=checkcases()
 v=js(Q/'PREFLIGHT.json')
 assert v['verified'] and list(v['tests'])==P['order']
 for name,c in cases.items():
  t=v['tests'][name]
  assert t['contract']==c['run_lock'] and t['case']==name and t['status']=='PASS_CPU_PRECHECK'
  assert t['optimizer_calls']==t['environments']==t['formal_episodes']==0 and t['variable_lengths']==8
  assert not (Q/'models'/name).exists()
  assert not any((Q/'cases'/name/f).exists() for f in ('EVALUATION_STARTED.json','train_RBC.exit','TRAIN_STATUS.json','OUTCOMES.json'))
 for f,h in v['dependencies'].items():assert sha(Q/f)==h,f
 files=js(Q/'package.json')
 assert {'controller.py','verify.py','seal.py','preflight.py','final_cpu.py','protocol.json'} <= set(files)
 for f in ['CASES.json','BINDINGS.json','PREFLIGHT.json','package.json']+['cases/'+n+'/LOCK.json' for n in cases]:
  files[f]=sha(Q/f)
 assert not any((Q/n).exists() for n in ['READY.json','frozen.json','queue.lock','STARTED.json','CLAIM.json'])
 emit(Q/'frozen.json',files)
 h=sha(Q/'frozen.json')
 emit(Q/'READY.json',dict(frozen_sha256=h,order=list(cases),package_sha256=package,offline_checks=6))
 verify_seal(h)
 print(h)
if __name__=='__main__':
 os.umask(0o077)
 with (Q/'cpu.lock').open('a') as fd:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  seal(sys.argv[1])
