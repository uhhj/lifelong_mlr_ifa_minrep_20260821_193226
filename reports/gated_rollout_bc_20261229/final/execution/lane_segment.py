"""Disjoint epoch ranges for 42/43. Yield only at a committed checkpoint before the legacy lane enters a simulator."""
from stage_worker import *
import stage_resume as sr
SKIP=int(sys.argv[3])
assert N in ('GOAL_42_RBC','GOAL_43_RBC') and STAGE in (7,8,9) and 0<=SKIP<100
assert os.environ['RESUME_SHA']==sha(Q/'stage_resume.py') and os.environ['LANE_SHA']==sha(Path(__file__))
def preserve_input(path,data):
 if SKIP:
  assert js(path)==json.loads(json.dumps(data)),'resumed input differs'
 else:write(path,data)
def rebuild(a,arm,stage,dest):
 if not SKIP:return advance(a,arm,stage,dest)
 global payload,marker
 marker=js(R/('YIELD_%d_%d.json'%(stage,SKIP)))
 assert marker['epoch']==SKIP
 payload,gradients,gates=sr.history_data(dest,stage,SKIP,marker)
 return payload['history'],gradients,gates,payload['physical_optimizer_calls']
def prepare(a,ds):
 if not SKIP:return setup(a,ds)
 original_write=rt.write
 rt.write=preserve_input
 try:return setup(a,ds)
 finally:rt.write=original_write
def close_to_sim():
 lead=Q/'cases'/'GOAL_41_RBC'
 x=js(lead/'TRAIN_STATUS.json')
 if (lead/'train_RBC.exit').exists():
  assert (lead/'train_RBC.exit').read_text().strip()=='0'
  return None
 if x['phase']=='training_collection' or (x['phase']=='train' and x.get('epoch_complete',0)>=91 and not (lead/('COLLECTION_STATE_PARITY_RBC_%d.json'%x['stage'])).exists()):return x
 return None
def script():
 src=generate()
 def rep(a,b):
  nonlocal src
  assert src.count(a)==1,a
  src=src.replace(a,b)
 rep("    assert not (R/('TRAIN_INPUT_RBC_%d.json'%stage)).exists()","    assert (R/('TRAIN_INPUT_RBC_%d.json'%stage)).exists()==bool(SKIP)")
 rep('=advance(a,arm,stage,dest)','=rebuild(a,arm,stage,dest)')
 rep('loader,sampler=setup(a,ds)','loader,sampler=prepare(a,ds)')
 rep("write(R/('TRAIN_INPUT_%s_%d.json'","preserve_input(R/('TRAIN_INPUT_%s_%d.json'")
 begin=src.index("            set_count_mode('admission')")
 end=src.index("            set_count_mode('production')",begin)
 admissions=src[begin:end]
 src=src[:begin]+"""            if SKIP:
                assert js(R/('PROBES_%d.json'%stage))==json.loads(json.dumps(pr['metadata']))
                assert payload['memory_bindings']==binding
                assert js(R/('ADMISSION_RBC_%d.json'%stage))['status']=='PASS_OWN_GPU_ADMISSION'
                sr.resume(a,payload,marker,stage,SKIP)
                globals().pop('payload')
            else:
"""+''.join('    '+line for line in admissions.splitlines(True))+src[end:]
 rep('for ep in range(100):','for ep in range(SKIP,100):')
 rep('            target=model_path(arm,stage);',"""                near=close_to_sim() if ep<99 else None
                if near:
                    assert equal(state,capture(a))
                    notice=R/('YIELD_%d_%d.json'%(stage,ep+1))
                    assert not notice.exists()
                    write(notice,dict(stage=stage,epoch=ep+1,arm=arm,case=N,time=time.time(),contract=verify(),count=dict(CALLS),recovery=sha(dest/'recovery.pth'),exact_saved_state=True,lead=near))
                    write(R/'TRAIN_STATUS.json',dict(arm=arm,stage=stage,phase='yield_at_epoch',epoch_complete=ep+1,steps=a.step,physical_optimizer_calls=physical,time=time.time(),pid=os.getpid()))
                    return
            target=model_path(arm,stage);""")
 return src
if __name__=='__main__':
 exec(compile(script(),str(D/'train.py')+':epoch_segment','exec'),globals())
 runstage()
