"""Launch the two previously unclaimed GOAL Task 6 lanes, without entering the simulator."""
from controller import *
from release_once import accepted_after_repair,CONTRACT
def process(n,c):
 d=Q/'cases'/n;h=sha(Q/'stage_worker.py')
 assert n in P['order'][1:3] and not (d/'START.json').exists() and not (d/'TRAIN_STATUS.json').exists()
 assert not (Q/'models'/n).exists() and not (d/'EVALUATION_STARTED.json').exists()
 create(d/'START.json',dict(time=stamp(),case=n,contract=c['run_lock'],mode='parallel_stagewise'))
 cmd=trainargs(d)[:-2]+[str(Q/'stage_worker.py'),n,'6']
 log=Q/'logs'/('train_'+n+'_6.log')
 e=env(c);e['STAGE_RUNNER_SHA']=h
 with log.open('x') as f:
  proc=subprocess.Popen(cmd,cwd=Q,env=e,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 create(d/'LANE_6.json',dict(pid=proc.pid,case=n,launched=stamp(),runner=h,contract=c['run_lock']))
 return proc
def main():
 os.umask(0o077)
 assert __debug__ and sys.argv[1]==sha(Q/'stage_worker.py') and sys.argv[2]==sha(Q/'start_two.py')
 cases=verify_seal(CONTRACT);s=js(Q/'STATUS.json');d=Q/'cases'/P['order'][0];x=js(d/'TRAIN_STATUS.json')
 assert s['phase']=='TRAIN' and s['current']==d.name and x['stage']==7 and x['phase']=='train' and x['epoch_complete']<47
 assert accepted_after_repair(PRE)==js(Q/'STARTED.json')['predecessor']
 assert not any((Q/f).exists() for f in ['failure.json','HOLD','controller.exit','TRIPLE_FIRST.json'])
 assert not any((d/n).exists() for n in ('STAGE_RBC_7.json','COLLECTION_STARTED_RBC_7.json'))
 gpu=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip().splitlines()
 assert gpu==[str(x['pid'])] and Path('/proc/%s'%s['worker']).exists()
 r=available();assert r['free_vram']>18500 and r['available_ram']>20500 and r['temperature']<81 and r['disk_free']>20480
 for n in P['order'][1:]:
  z=Q/'cases'/n
  assert not (z/'START.json').exists() and not (Q/'models'/n).exists()
 create(Q/'TRIPLE_FIRST.json',dict(time=stamp(),first=s,lead_stage=x,contract=CONTRACT,runner=sha(Q/'stage_worker.py'),manager=sha(Q/'start_two.py'),plan='GOAL 42 and 43 Task 6 train only, no collection'))
 ps={}
 try:
  for n in P['order'][1:3]:
   ps[n]=process(n,cases[n]);print(stamp(),n,ps[n].pid,flush=True)
   time.sleep(4)
 finally:
  while ps:
   for n,proc in list(ps.items()):
    rc=proc.poll()
    if rc is not None:
     exitcode(Q/'cases'/n/'train_RBC_6.exit',rc);print(stamp(),n,rc,flush=True);del ps[n]
   if ps:time.sleep(4)
 for n in P['order'][1:3]:
  d=Q/'cases'/n
  assert (d/'train_RBC_6.exit').read_text().strip()=='0' and js(d/'READY_FOR_COLLECTION_6.json')['exact_saved_state']
 create(Q/'TRIPLE_T6_DONE.json',dict(time=stamp(),cases=P['order'][1:3]))
if __name__=='__main__':main()
