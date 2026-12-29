"""Isolated read-only CPU preflight. No simulators, optimizer steps or training writes."""
import os,sys,contextlib,io,math
from pathlib import Path
os.environ.update(CUDA_VISIBLE_DEVICES='',MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MUJOCO_EGL_DEVICE_ID='0')
import mujoco
W=Path(__file__).resolve().parent
case=sys.argv[1]
sys.path.insert(0,str(W/'cases'/case))
from runtime import *
from libero.lifelong.models.brief import BriefPolicy
import train,collect,evaluate,updates,legacy_updates,gate_admission,final_cpu
import support_memory as sm
import memory as unweighted
from fork_tools import choose
def cpucheck():
 assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
 assert tuple(ARMS)==('RBC',) and INPUT['method']=='GATED_ROLLOUT_BC'
 assert INPUT['variant']=='ALIGN' and INPUT['selector']=='RA'
 assert model_path('A',6)==model_path('RBC',6)
 assert not (R/'TRAIN_STATUS.json').exists() and not (R/'EVALUATION_STARTED.json').exists()
 assert not (OUTPUT['RBC']/'recovery.pth').exists()
 assert sha(R/'LOCK.json')==os.environ['RUN_LOCK']
 for f,h in js(R/'LOCK.json').items():assert sha(R/f)==h,f
 assert sha(R/'evaluate.py')==js(W/'protocol.json')['evaluator_sha256']
 assert sys.modules['runtime'].CALLS is sys.modules['case_runtime'].CALLS
 assert train.initialization is initialization and update_source_correct()
 ref=Path(INPUT['parent_accepted_case'])
 cfg=EasyDict(js(R/'resolved_random.json'));cfg.device='cpu'
 split=js(R/'INITIAL_SPLIT.json')
 counts=[]; nll_checks=0
 for t in range(6,10):
  sp=split[str(t)]; arr=torch.load(sp['path'],map_location='cpu')
  assert sha(sp['path'])==sp['file_sha256']
  for i in range(30):
   assert evaluate.ah(np.asarray(arr[i]))==sp['training' if i>=20 else 'evaluation'][str(i)]
  ds=Dataset(t);assert len(ds.ids)==OLD[t] and len(ds)==POP[t]
  ids=ds.ids[:6]+[i for i,r in enumerate(ds.rows) if r['task']==t][:4] if ds.ids else list(range(10))
  assert any(ds.rows[i]['task']==t and ds.rows[i]['bc_valid'] for i in ids)
  for ix,row in enumerate(ds.rows):
   assert row['task']==ds.man[ix]['task'] and row['bc_valid']==ds.man[ix]['bc_valid']
  counts.append([len(ds),VALID[t],len(ds.ids)])
  if t==6:
   sample=torch.utils.data.default_collate([ds[i] for i in ids])[0]
   assert sample['feature'].shape==(10,1,8,4,512) and sample['next_action'].shape==(10,7)
  del ds
 p=ref.parents[1]/'models'/ref.name/'stage6.pth'
 assert sha(p)==js(ref/'FINAL_CPU.json')['checkpoints']['6']['sha256']
 with contextlib.redirect_stdout(io.StringIO()):wrapper=final_cpu.construct(cfg)
 wrapper.load_state_dict(torch.load(p,map_location='cpu')['state_dict'],strict=True)
 model=wrapper.module.eval()
 assert model.policy_head.loss_coef==1.0 and not model.policy_head.low_eval_noise
 h=hidden(model,sample['feature'])
 loss,valid=masked_bc(model,h,sample,True)
 assert torch.isfinite(loss) and torch.equal(valid,sample['causal_bc_valid'])
 assert torch.allclose(loss,(-model.policy_head(h).log_prob(sample['next_action']))[valid].mean())
 feats=sample['feature'][:,0]
 for length in range(1,9):
  feature=feats[0,:length].clone()
  u=sample['next_action'][0].clone()
  one=dict(feature=feature,action=u,trajectory=0)
  mem={6:dict(rows=[one],support=.1),7:dict(rows=[],support=0.)}
  selection=[(6,0),(7,None),(6,0),(7,None)]
  nll,rt,data=sm.from_selection(model,mem,selection,sm.weights(mem,'Q'),4)
  assert data['actual']==2 and data['empty_slots']==2 and float(rt)==0
  with torch.no_grad():
   mu,sigma,z=model.policy_head.forward_fn(model.temporal_encode(feature[None])[:,-1])
   assert mu.shape==(1,5,7)
   # Closed-form logsumexp, independent of MixtureSameFamily.
   lp=-(torch.log(sigma)+.5*math.log(2*math.pi)+.5*((u-mu)/sigma).square()).sum(-1)
   expected=-torch.logsumexp(torch.log_softmax(z,-1)+lp,-1)[0]*.1*2/4
   assert torch.allclose(nll.detach(),expected,atol=5e-5,rtol=1e-5),(nll,expected)
  grads=torch.autograd.grad(nll,[p for p in model.parameters() if p.requires_grad],allow_unused=True)
  assert all(g is None or torch.isfinite(g).all() for g in grads) and any(g is not None and g.abs().max()>0 for g in grads)
  unit={6:dict(rows=[one],support=1.)}
  primary=sm.retention(model,unit,7,31,'Q')[0]
  check=unweighted.retention(model,unit,7,31)[0]
  assert torch.equal(primary,check)
  nll_checks+=1
 z1,z2,meta=sm.retention(model,{6:dict(rows=[],support=0.)},7,0,'Q')
 assert float(z1)==float(z2)==0 and meta['empty_slots']==4
 c=dict(bc_new=1.,exec_new=2.,retain_support=-3.)
 assert choose(c,c)[0]=='C'
 for b,e,o,expected in [(1.,2.,-4.,'Q'),(1.,2.,-3.,'C'),(2.,1.,-4.,'C'),(.5,3.,-4.,'C')]:
  assert choose(c,dict(bc_new=b,exec_new=e,retain_support=o))[0]==expected
 assert CALLS==dict(production=0,admission=0)
 assert not torch.cuda.is_initialized()
 payload=dict(case=case,contract=os.environ['RUN_LOCK'],status='PASS_CPU_PRECHECK',stages=counts,
              variable_lengths=nll_checks,fixed_denominator=True,negative_nll_gate=True,
              accepted_parent_weights_read_only=True,optimizer_calls=0,environments=0,formal_episodes=0)
 print(json.dumps(payload),flush=True)
def update_source_correct():
 return (train.update is updates.update and gate_admission.update is updates.update and
         updates.retention is sm.retention and legacy_updates.retention is unweighted.retention and
         sys.modules['fork_tools'].from_selection is sm.from_selection)
if __name__=='__main__':cpucheck()
