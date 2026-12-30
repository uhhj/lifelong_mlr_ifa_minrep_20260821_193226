"""Verify the whole training state before returning control to the sealed training body."""
from runtime import *
import case_runtime as rt
def key(t):return 'RBC_%d'%t
def history_data(dest,task,epoch,marker):
 assert 6<=task<=9 and 0<epoch<=100
 path=dest/'recovery.pth'
 assert marker['recovery']==sha(path) and marker['contract']==verify()
 assert marker['stage']==task and marker['exact_saved_state'] and marker['case']==R.name
 payload=torch.load(path,map_location='cpu')
 assert payload['contract']==verify() and payload['stage']==task and payload['next_epoch']==epoch
 assert payload['ifa_sha256']==sha(R/('ifa_task%d.json'%task)) and payload['manifest_sha256']==sha(R/('manifests/task%d.json'%task))
 if task>6:assert payload['probe_sha256']==sha(R/('PROBES_%d.json'%task))
 assert payload['memory_bindings']==js(R/('TRAIN_INPUT_'+key(task)+'.json'))['memory']
 for r,b in payload['memory_bindings'].items():
  assert sha(memory_path('RBC',int(r)))==b['cache_sha256'] and sha(model_path('RBC',int(r)))==b['source_sha256']
 h=payload['history']
 assert equal(h,js(R/'EPOCHS_RBC.json')) and len(h)==(task-6)*100+epoch
 assert [(e['stage'],e['epoch']) for e in h]==[(6+i//100,i%100) for i in range(len(h))]
 assert payload['state']['step']==payload['steps']==h[-1]['steps']==payload['retention_sampling_cursor']==sum(e['batches'] for e in h)
 assert payload['state']['scheduler']['last_epoch']==epoch*((POP[task]+9)//10)
 assert payload['physical_optimizer_calls']==h[-1]['physical_optimizer_calls']==sum(e['batches']*(1 if e['stage']==6 else 2) for e in h)
 assert marker['count']==h[-1]['physical_calls_observed']==dict(production=payload['physical_optimizer_calls'],admission=4+29*(task-6))
 gradients=js(R/'GRADIENTS_RBC.json') if (R/'GRADIENTS_RBC.json').exists() else []
 gates=[json.loads(x) for x in (R/'GATES.jsonl').read_text().splitlines()] if (R/'GATES.jsonl').exists() else []
 assert len(gates)==payload['gate_blocks']==h[-1]['gate_blocks']==sum((e['batches']+9)//10 for e in h if e['stage']>6)
 assert len(gradients)==sum(e['stage']>6 and e['epoch'] in [0,9,49,99] for e in h)
 observed=js(R/'COPY_EQ.json')
 assert observed['candidate_sha256']==sha(R/'candidate.py') and len(observed['checked'])==task-5
 assert all(x['all_state_exact'] for x in observed['checked'].values())
 rt._copy_checked.update(observed['checked'])
 assert CALLS==dict(production=0,admission=0)
 CALLS.update(marker['count'])
 return payload,gradients,gates
def resume(a,payload,marker,next_stage,from_epoch):
 restore(a,payload['state'])
 assert equal(payload['state'],capture(a)), 'restored state mismatch'
 assert a.step==payload['steps'] and CALLS==marker['count']
 f=R/('RESTORE_RBC_%d_%d.json'%(next_stage,from_epoch))
 assert not f.exists()
 write(f,dict(time=time.time(),stage=next_stage,from_epoch=from_epoch,previous_stage=payload['stage'],saved_epoch=payload['next_epoch'],status='PASS',full_state_exact=True,original_recovery_sha256=marker['recovery'],steps=a.step,counters=dict(CALLS),optimizer_updates_added=0))
def restore_previous(a,arm,stage,dest):
 last=stage-1;assert arm=='RBC' and 6<=last<=8
 marker=js(R/('READY_FOR_COLLECTION_%d.json'%last))
 assert (R/('collect_'+key(last)+'.exit')).read_text().strip()=='0'
 s=js(R/('COLLECTION_STATE_PARITY_'+key(last)+'.json'))
 assert s['status']=='PASS' and s['parent_all_state_exact'] and s['recovery']==marker['recovery']
 assert s['memory_sha256']==sha(memory_path(arm,last))==js(R/('MEMORY_'+key(last)+'.json'))['cache_sha256']
 assert marker['checkpoint']==sha(model_path(arm,last))
 payload,gradients,gates=history_data(dest,last,100,marker)
 assert equal(payload['state']['model'],torch.load(model_path(arm,last),map_location='cpu')['state_dict'])
 a.start_task(-1,range((POP[last]+9)//10))
 resume(a,payload,marker,stage,0)
 return payload['history'],gradients,gates,payload['physical_optimizer_calls']
