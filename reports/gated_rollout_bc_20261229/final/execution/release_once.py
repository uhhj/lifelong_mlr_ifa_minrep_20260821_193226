"""Single-use release for a documented, zero-rollout predecessor interruption.
This file is separate from the sealed scientific inputs and never edits the predecessor.
"""
import os,sys,traceback,fcntl,csv,hashlib
from pathlib import Path
from collections import Counter
import controller as ctl
from controller import Q,PRE,P,stamp,create,emit,exitcode,verify_seal,js,sha
CONTRACT='31d1e695cabdf063582f26eecd8a27458a458cbbdb927ac360fcf63a69cc3fb5'
OLD={'CLAIM.json':'2b7c55077c7510a7c3fcc068de9f3c8b41c12623d07dbb0e459cc480db810a6b',
     'STATUS.json':'bc1bf01bd3699c5f063255559816c7779470a05fea7af8337ee6370e6c5fcdfd',
     'controller.exit':'4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865',
     'failure.json':'91e6a42eeab64558b65813b01fef6681c476b824a1987d92a2c89045ffe66cdb',
     'queue.log':'68ef4b67b4791273f69965bf435142d259b47f47f8f18db1ab8187c74589577f'}
PRIOR={'exit.log':'189ce1ebe28dd4d938b8f3f1ab18de2ee9096393ebde25d09d6381d125cae85b',
       'verified.json':'08ffa00eb026bc8305ae406816b7db23e83c0241e1d5f7db25d2f299e4343d16',
       'training_done.json':'325304f47c97f8bdfce5f67a3a4ea657daa7b1d20d49aa2de807c530074ac8f4',
       'incident_01/receipt.json':'099a5f3319d38d67a40f6bb1c684c6b38a021b2f91c57a39d550ce7c74fe0e6e',
       'status.json':'261d4214144086157debda498e7af31d62b9729da3de30cba28de28de66b397b'}
def accepted_after_repair(path):
 assert path==PRE and __debug__ and sha(Q/'frozen.json')==CONTRACT
 with (path/'operation.lock').open('rb') as fd:
  fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for f,h in {**PRIOR,**P['pre_sha']}.items():assert sha(path/f)==h,f
  log=[r.split()[1:] for r in (path/'exit.log').read_text().splitlines() if r.strip()]
  assert log==[[x,'0'] for x in ctl.PHASES[:5]]+[['evaluate','1'],['dryeval','0'],['evaluate','0'],['verify','0']]
  inc=path/'incident_01';rec=js(inc/'receipt.json')
  assert rec['physical']==rec['roots_started']==0 and rec['attempt']=='evaluate'
  assert all(sha(inc/f)==h for f,h in rec['previous'].items())
  assert (path/'exit.log').read_bytes().startswith((inc/'exit.log').read_bytes())
  assert (inc/'evaluate_d.py').read_bytes().replace(b'folder.mkdir(exist_ok=True)',b'folder.mkdir(parents=True,exist_ok=True)')==(path/'src/evaluate_d.py').read_bytes()
  v=js(path/'verified.json');r=js(path/'result.json');s=js(path/'status.json')
  assert s['phase']=='COMPLETE' and v['verified'] is True and v['state']==r['state']==s['state']
  assert v['stage']==6 and v['outcome_sha']==sha(path/'result.json') and v['index_sha']==sha(path/'index.csv')
  assert r['lock_sha']==sha(path/'evaluation_lock.json') and v['episodes']==sum(v['counts'].values())==s['runs']
  with (path/'index.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
  assert len(rows)==len(set((a['panel'],a['uid']) for a in rows))==v['episodes']
  assert Counter(a['panel'] for a in rows)==v['counts']
  assert sum(int(a['physical']) for a in rows)+v['interruptions']==v['physical']==r['paid']==s['paid']
  return dict(verified=True,passed=list(ctl.PHASES),receipt=sha(path/'verified.json'),outcome=v['outcome_sha'],index=v['index_sha'],
              exit_log=sha(path/'exit.log'),previous_attempt=sha(inc/'receipt.json'),zero_episode_interruption=True)
def check():
 assert __debug__ and Path.cwd()==Q and Q.name==P['root'] and Path(sys.executable).resolve()==Path(ctl.PY).resolve()
 cases=verify_seal(CONTRACT)
 for f,h in OLD.items():assert (Q/f).is_file() and not (Q/f).is_symlink() and sha(Q/f)==h,f
 prev=js(Q/'CLAIM.json');st=js(Q/'STATUS.json');er=js(Q/'failure.json')
 assert prev['contract']==st['contract']==CONTRACT and prev['pid']==st['pid']
 assert st['phase']=='HOLD' and st['current'] is None and not st['completed'] and st['pending']==list(cases)
 assert er['phase']=='WAIT_PREDECESSOR' and er['case'] is None and not Path('/proc/'+str(prev['pid'])).exists()
 assert not any((Q/f).exists() for f in ('STARTED.json','verified.json','verification.exit','HOLD','handoff_01','RELEASE.json'))
 assert not list((Q/'models').iterdir())
 for n in cases:
  d=Q/'cases'/n
  assert {str(x.relative_to(d)) for x in d.rglob('*') if x.is_file() and not x.is_symlink()}==set(js(d/'LOCK.json'))|{'LOCK.json'}
 assert all(f.name.startswith(('cpu_','preflight_')) for f in (Q/'logs').iterdir())
 before=accepted_after_repair(PRE);assert ctl.available()['ready']
 return before,cases
def main():
 os.umask(0o077)
 assert len(sys.argv)==3 and sys.argv[1] in ('check','release') and sys.argv[2]==sha(Path(__file__).resolve())
 with (Q/'queue.lock').open('r') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  before,cases=check()
  print('Verified handoff. No existing scientific attempts.',len(cases),stamp(),flush=True)
  if sys.argv[1]=='check':return
  target=Q/'handoff_01';target.mkdir(mode=0o700)
  for name in OLD:
   os.link(Q/name,target/name)
   assert sha(target/name)==OLD[name]
  create(Q/'RELEASE.json',dict(time=stamp(),predecessor=before,original_failure=OLD,contract=CONTRACT,
                               code_sha256=sha(Path(__file__).resolve()),training_attempts_before_release=0))
  # Preserve the failed controller's original files intact under handoff_01.
  for name in ('failure.json','controller.exit'):
   (Q/name).rename(target/('original_'+name))
  emit(Q/'CLAIM.json',dict(time=stamp(),contract=CONTRACT,pid=os.getpid(),order=list(cases),prerequisite=P['prerequisite'],
                          prior_failed_claim=OLD['CLAIM.json'],release=sha(Q/'RELEASE.json')))
  assert all(sha(target/name)==h for name,h in OLD.items())
  ctl.read_predecessor=accepted_after_repair
  queue=ctl.Serial(CONTRACT,cases)
  try:
   queue.status('RELEASED',prerequisite=P['prerequisite'],predecessor=before)
   queue.run()
  except BaseException as ex:
   emit(Q/'failure.json',dict(at=stamp(),phase=queue.phase,case=queue.current,reason=repr(ex),trace=traceback.format_exc()))
   queue.status('HOLD',failure=repr(ex));exitcode(Q/'controller.exit',1)
   raise
  exitcode(Q/'controller.exit',0)
if __name__=='__main__':main()
