"""Complete-S runtime with fixed selector membership and valid next-action targets and independent counters."""
import os,sys,json,hashlib,time,copy,pickle
from pathlib import Path
R=Path(__file__).resolve().parent
def js(p):return json.loads(Path(p).read_text())
INPUT=js(R/'INPUT.json')
O=Path(INPUT['align_parent']);S=Path(INPUT['align_source'])
from layout import *
os.environ.update(CORESET_OUT=str(O),CORESET_SEED=str(SEED),CAET_VARIANT='ALIGN',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',LIBERO_CONFIG_PATH=str(WORKSPACE.parent/'debr_align_1224/config'),HF_HOME=str(WORKSPACE.parent/'debr_align_1224/cache/huggingface'),MUJOCO_GL='egl',MPLBACKEND='Agg',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
sys.path.insert(0,str(S))
import numpy as np
import torch
from easydict import EasyDict
from coreset_exp.common import sha,write,save,rng,restore_rng
from caet_v3_exp.train import cpu,build
from caet_v3_exp.model import hidden,masked_bc,params
from coreset_exp.model import angular_mean
from libero.lifelong.algos.mlr import FileTrajectoryDataset
from libero.lifelong.utils import control_seed
torch.set_num_threads(1);torch.backends.cudnn.benchmark=False
CALLS={'production':0,'admission':0}
COUNT_MODE='admission'
_STEP=torch.optim.AdamW.step
def counted_step(self,*args,**kw):
 result=_STEP(self,*args,**kw);CALLS[COUNT_MODE]+=1;return result
torch.optim.AdamW.step=counted_step
def set_count_mode(mode):
 global COUNT_MODE
 assert mode in CALLS;COUNT_MODE=mode
def verify():
 h=sha(R/'LOCK.json')
 assert h==os.environ['RUN_LOCK']
 if not getattr(verify,'ok',False):
  for n,v in js(R/'LOCK.json').items():assert sha(R/n)==v,n
  for n,v in js(WORKSPACE/'frozen.json').items():assert sha(WORKSPACE/n)==v,n
  src=WORKSPACE.parent/'debr_align_1224'
  assert (R/'openai').resolve()==(src/'openai').resolve()
  assert sha(src/'frozen.json')==INPUT['source_contract']
  for n,v in js(src/'frozen.json').items():assert sha(src/n)==v,n
  verify.ok=True
 return h
def capacity():
 s=os.statvfs(WORKSPACE);assert s.f_bavail*s.f_frsize>12*1024**3,'low disk space'
 return s.f_bavail*s.f_frsize
class Dataset(torch.utils.data.Dataset):
 def __init__(self,stage):
  self.stage=stage;m=js(R/'manifests'/('task%d.json'%stage));self.man=m['rows'];assert len(self.man)==POP[stage]
  parent=Path(INPUT['parent']);paths=[str(parent/r['relative_path']) for r in self.man]
  self.native=FileTrajectoryDataset(paths);labels={}
  for t in range(6,stage+1):
   meta=INPUT['labels'][str(t)];p=Path(meta['path']);assert sha(p)==meta['sha256']
   labels[t]=torch.load(p,map_location='cpu')
  self.rows=[labels[r['task']][r['sample']] for r in self.man]
  for p,r,v in zip(paths,self.man,self.rows):
   assert sha(p)==r['sha256']==v['sample_sha256'],p
   assert all(r[k]==v[k] for k in ['task','demo','u','bc_valid']),p
  assert sum(bool(r['bc_valid']) for r in self.rows)==VALID[stage]
  self.ids=[i for i,r in enumerate(self.rows) if r['task']<stage and r['bc_valid']]
  assert len(self.ids)==OLD[stage]
  self.cache=[self.native[i] for i in range(len(self.rows))]
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  x,t=self.cache[i];x=dict(x);r=self.rows[i]
  assert int(t)==int(r['task']),'Dataset task/path binding mismatch'
  x.update(next_action=torch.as_tensor(r['next_action'],dtype=torch.float32),causal_bc_valid=bool(r['bc_valid']),v3_index=i)
  return x,t
def make(arm):
 c=EasyDict(js(R/'resolved_random.json'));c.experiment_dir=str(OUTPUT[arm]/'models');c.run_root=str(OUTPUT[arm]);c.buffer_dir=str(OUTPUT[arm]/'logical_buffer_empty')
 a,b=build(c);a.refs={};a.caet_epoch_statistics=[];a.disable_all=False
 assert a.step==0
 return a
def setup(a,ds):
 sampler=torch.utils.data.DistributedSampler(ds,num_replicas=1,rank=0,shuffle=True,seed=0)
 loader=torch.utils.data.DataLoader(ds,batch_size=10,sampler=sampler,num_workers=0,persistent_workers=False)
 a.start_task(-1,loader);a.refs={}
 for t in range(6,ds.stage+1):
  i=next(i for i,r in enumerate(ds.rows) if r['task']==t)
  f=ds.native[i][0]['feature'][0,:,0,:];a.refs[t]=f[0].cuda()
 # Read the exact LambdaLR closure instead of assuming library attributes.
 fn=a.scheduler.lr_lambdas[0];closure=dict(zip(fn.__code__.co_freevars,[x.cell_contents for x in (fn.__closure__ or [])]))
 steps=100*len(loader)
 assert a.cfg.train.n_epochs==100 and a.cfg.train.batch_size==10 and a.cfg.train.scheduler.kwargs.warmup_steps==500
 assert closure['total_steps']==steps and closure['warmup_steps']==500,('schedule total steps',steps,closure)
 write(R/('SCHEDULE_RBC_%d.json'%ds.stage),dict(status='PASS',stage=ds.stage,total_updates=steps,warmup=500,closure={k:v for k,v in closure.items() if isinstance(v,(int,float,str,bool))}))
 return loader,sampler
def capture(a):
 return dict(model=cpu(a.policy.state_dict()),optimizer=cpu(a.optimizer.state_dict()),scheduler=cpu(a.scheduler.state_dict()),grads={n:cpu(p.grad) if p.grad is not None else None for n,p in a.policy.named_parameters()},modes={n:m.training for n,m in a.policy.named_modules()},requires={n:p.requires_grad for n,p in a.policy.named_parameters()},rng=cpu(rng()),step=a.step)
def restore(a,x):
 a.policy.load_state_dict(x['model'],strict=True);a.optimizer.load_state_dict(x['optimizer']);a.scheduler.load_state_dict(x['scheduler']);a.step=x['step']
 for n,p in a.policy.named_parameters():p.grad=None if x['grads'][n] is None else x['grads'][n].to(p.device);p.requires_grad_(x['requires'][n])
 for n,m in a.policy.named_modules():m.training=x['modes'][n]
 restore_rng(x['rng'])
def equal(a,b):
 if torch.is_tensor(a):return torch.equal(a,b)
 if isinstance(a,np.ndarray):return np.array_equal(a,b)
 if isinstance(a,dict):return a.keys()==b.keys() and all(equal(a[k],b[k]) for k in a)
 if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
 return a==b
def initialization(a,arm):
 r=rng();digest={k:hashlib.sha256(pickle.dumps(v) if k in ('python','numpy') else b''.join(x.cpu().numpy().tobytes() for x in (v if isinstance(v,list) else [v]))).hexdigest() for k,v in r.items()}
 tensor={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in a.policy.state_dict().items()}
 expected=INPUT['initial_state'];assert tensor==expected['tensors'] and all(digest[k]==expected['rng'][k] for k in digest if k!='cuda'),'Official initialization/non-CUDA RNG mismatch'
 props=torch.cuda.get_device_properties(0)
 hardware=dict(device=props.name,capability=[props.major,props.minor],total_memory=props.total_memory,torch_version=torch.__version__,cuda_version=torch.version.cuda,cudnn_version=torch.backends.cudnn.version(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32)
 write(R/('INITIAL_'+arm+'.json'),dict(status='PASS_OFFICIAL_INITIALIZATION',tensors=tensor,rng=digest,hardware=hardware,historical_cuda_rng_equal=digest['cuda']==expected['rng']['cuda'],historical_cuda_rng_gate=False,official_cp_sha256=sha(a.cfg.pretrain)))

from candidate import cpu_snapshot
_reference_cpu=cpu
_reference_capture=capture
_copy_checked={}
cpu=cpu_snapshot
def capture(a):
 result=_reference_capture(a)
 key=str(a.step)
 starts=[0]+[sum((POP[t]+9)//10*100 for t in range(6,s)) for s in (7,8,9)]
 if a.step in starts and a.scheduler.last_epoch==0 and key not in _copy_checked:
  global cpu
  try:
   cpu=_reference_cpu;oracle=_reference_capture(a)
  finally:cpu=cpu_snapshot
  assert equal(result,oracle),'actual stage initial full state copy mismatch'
  _copy_checked[key]=dict(all_state_exact=True,optimizer_calls_added=0,environments_added=0,time=time.time())
  write(R/'COPY_EQ.json',dict(status='PASS_OBSERVED_STAGE_STARTS',checked=_copy_checked,candidate_sha256=sha(R/'candidate.py')))
 return result
