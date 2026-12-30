"""Three independent seed lanes. Training stage boundaries use the original atomic recovery payload."""
import os,sys,time,hashlib,json
from pathlib import Path
Q=Path(__file__).resolve().parent
N=sys.argv[1]
STAGE=int(sys.argv[2])
D=Q/'cases'/N
assert __debug__ and N in json.loads((Q/'CASES.json').read_text()) and 6<=STAGE<=9
assert hashlib.sha256((D/'train.py').read_bytes()).hexdigest()=='ebed6e7283b2734ac0ef6a48c423caf189da57c7beae2c2db11c70d2807dc22d'
assert hashlib.sha256(Path(__file__).read_bytes()).hexdigest()==os.environ['STAGE_RUNNER_SHA']
sys.path.insert(0,str(D))
import train as original
from train import *
import case_runtime as rt
ARM='RBC'
assert R==D and tuple(ARMS)==(ARM,)
def source():
 raw=(D/'train.py').read_text()
 start=raw.index("            write(R/'TRAIN_STATUS.json',dict(arm=arm,stage=stage,phase='prepare'")
 stop=raw.index("            before=capture(a);subenv=dict(os.environ)")
 body=raw[start:stop]
 assert body.count("for ep in range(100):")==1
 body=body.replace('for ep in range(100):','for ep in range(100):')
 return body
def advance(a,arm,stage,dest):
 history=[];gradients=[];gates=[];physical=0
 if stage==6:
  assert not (dest/'recovery.pth').exists() and not (R/'INITIAL_RBC.json').exists()
  initialization(a,arm)
 else:
  import stage_resume
  history,gradients,gates,physical=stage_resume.restore_previous(a,arm,stage,dest)
 return history,gradients,gates,physical
def generate():
 entry="""def runstage():
    assert verify()==os.environ['RUN_LOCK']
    capacity()
    arm=ARM;stage=STAGE;dest=OUTPUT[arm]
    assert not (R/('STAGE_RBC_%d.json'%stage)).exists()
    assert not (R/('TRAIN_INPUT_RBC_%d.json'%stage)).exists()
    if stage==6:assert not (dest/'recovery.pth').exists()
    dest.mkdir(parents=True,exist_ok=True)
    dist.init_process_group('nccl');torch.cuda.set_device(0)
    try:
        a=make(arm)
        history,gradients,gates,physical=advance(a,arm,stage,dest)
        for stage in [STAGE]:
"""
 return entry+source()+"""        assert len(history)==100*(stage-5)
        assert len(gates)==sum(100*((((POP[t]+9)//10)+9)//10) for t in range(7,stage+1))
        assert CALLS['production']==physical and CALLS['admission']==4+29*(stage-6)
        assert equal(state,capture(a))
        write(R/('READY_FOR_COLLECTION_%d.json'%stage),dict(arm=arm,case=N,stage=stage,time=time.time(),contract=verify(),count=dict(CALLS),recovery=sha(dest/'recovery.pth'),exact_saved_state=True,checkpoint=sha(target)))
        write(R/'TRAIN_STATUS.json',dict(arm=arm,stage=stage,phase='awaiting_collection',epoch_complete=100,steps=a.step,physical_optimizer_calls=physical,time=time.time(),pid=os.getpid()))
    finally:dist.destroy_process_group()
"""
if __name__=='__main__':
 exec(compile(generate(),str(D/'train.py')+':single_stage','exec'),globals())
 runstage()
