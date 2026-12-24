"""Reconstruct one common feature set per suite/seed, then bind the three samplers."""
import os,sys,json,time,hashlib,random,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
def js(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**22),b''):h.update(b)
 return h.hexdigest()
protocol=js(ROOT/'protocol.json')
def check():
 for p,h in js(ROOT/'frozen.json').items():assert sha(ROOT/p)==h,p
def env(key):
 base=ROOT/'refs'/key
 os.environ.update(CORESET_OUT=str(ROOT/'shared'/key),CORESET_SEED=key.split('_')[1],CAET_VARIANT='ALIGN',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',LIBERO_CONFIG_PATH=str(ROOT/'config'),HF_HOME=str(ROOT/'cache/huggingface'),MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',MPLBACKEND='Agg',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',TMPDIR=str(ROOT/'tmp'))
 sys.path.insert(0,str(base/'src'))
 return base
def cfg(base,kind,o):
 x=js(base/('resolved_'+kind+'.json'))
 x.update(folder=str(ROOT/'datasets'),bddl_folder=str(ROOT/'scene/bddl_files'),init_states_folder=str(ROOT/'scene/init_files'),pretrain=str(ROOT/'inputs'/Path(x['pretrain']).name),feature_dir=str(o/'features'),buffer_dir=str(o/'buffer'),experiment_dir=str(o/'models'),run_root=str(o),contract=str(ROOT/'frozen.json'))
 assert x['data']['seq_len']==8 and x['data']['demo_limit']==10 and x['data']['task_order_index']==0
 return x
def runtime(d,base,sel,old):
 for n in ('admission.py','updates.py','evaluate.py'):shutil.copyfile(base/n,d/n)
 tr=(base/'train.py').read_text()
 tr=tr[:tr.index('            if stage == 6:')]+tr[tr.index('        expected = sum('):]
 tr=tr.replace('PASS_FROZEN_RANDOM_INPUT','PASS_FROZEN_INPUT').replace('random_members_and_order=True',"selector=INPUT['selector']").replace("sampling='frozen Random members and order'","sampling=INPUT['selector']")
 (d/'train.py').write_text(tr)
 s=(base/'case_runtime.py').read_text().replace('/data/mlr_ifa',str(ROOT)).replace('frozen Random membership','fixed selector membership')
 s=s[:s.index('def verify():')]+'''def verify():
 h=sha(R/'LOCK.json')
 assert h==os.environ['RUN_LOCK']
 if not getattr(verify,'ok',False):
  for n,v in js(R/'LOCK.json').items():assert sha(R/n)==v,n
  for n,v in js(WORKSPACE/'frozen.json').items():assert sha(WORKSPACE/n)==v,n
  verify.ok=True
 return h
def capacity():
 s=os.statvfs(WORKSPACE);assert s.f_bavail*s.f_frsize>12*1024**3,'low disk space'
 return s.f_bavail*s.f_frsize
'''+s[s.index('class Dataset('):]
 # Load the identical immutable tensors once per stage. Default collate stacks independent copies.
 s=s.replace(' def __len__(self):return len(self.rows)','  self.cache=[self.native[i] for i in range(len(self.rows))]\n def __len__(self):return len(self.rows)').replace('x,t=self.native[i];r=self.rows[i]','x,t=self.cache[i];x=dict(x);r=self.rows[i]')
 (d/'case_runtime.py').write_text(s)
def main(key):
 check();base=env(key);suite,seed=key.split('_');seed=int(seed);o=ROOT/'shared'/key
 assert not o.exists()
 import torch,h5py,numpy as np
 import torch.distributed as dist
 from torch.nn.parallel import DistributedDataParallel as DDP
 from coreset_exp.common import write,save,jsonable
 from coreset_exp.model import data_setup,complete
 from coreset_exp.configure import make_config
 from libero.lifelong.algos.basic import Basic
 from libero.lifelong.algos.mlr import build_ifa_similarity_matrix
 from libero.lifelong.utils import control_seed
 from easydict import EasyDict
 from ra_exp.storage import select
 from caet_v3_exp.bc_labels import derive
 torch.backends.cudnn.benchmark=False;torch.set_num_threads(1)
 old=js(base/'INPUT.json');assert old['seed']==seed and old['suite']==suite
 c=cfg(base,'eval',o);assert sha(c['pretrain'])==protocol['pretrain'][suite]
 for v in old['labels'].values():assert sha(ROOT/'inputs'/Path(v['hdf5']).name)==v['hdf5_sha256']
 ex,_=make_config('export')
 for k in ('benchmark_name','gamma','pretrain','feature_dir','buffer_dir','experiment_dir','run_root','contract','folder','bddl_folder','init_states_folder'):ex[k]=c[k]
 assert ex['train']['batch_size']==1 and ex['training']==False and ex['aug'] and ex['seed']==seed
 c=EasyDict(ex);control_seed(seed);b,ds,shape=data_setup(c,True);c.shape_meta=shape
 o.mkdir(parents=True);write(o/'export_cfg.json',jsonable(c));control_seed(seed)
 dist.init_process_group('nccl');torch.cuda.set_device(0)
 try:
  a=Basic(10,c).cuda();strict=complete(c,shape);del strict,a
  control_seed(seed);a=Basic(10,c).cuda();a.policy=DDP(a.policy,device_ids=[0],output_device=0);a.train()
  for t in range(6,10):
   print('export',key,t,flush=True)
   assert list(ds[t].sequence_dataset.demos)==['demo_%d'%i for i in range(10)]
   a.learn_one_task(ds[t],t,b,{},save_feature=True,saving_dir=str(o/'features'))
   assert len(list((o/'features'/str(t)).glob('*.pt')))==len(ds[t])==old['labels'][str(t)]['total']
  del a
 finally:dist.destroy_process_group()
 torch.cuda.empty_cache()
 labels={};members={};pop={};audit={};catalog={}
 for t in range(6,10):
  spec=old['labels'][str(t)];hp=ROOT/'inputs'/Path(spec['hdf5']).name
  with h5py.File(hp) as f:raw={'demo_%d'%i:f['data']['demo_%d'%i]['actions'][:] for i in range(10)}
  arrays={k:v.astype(np.float32) for k,v in raw.items()};population=np.concatenate(list(raw.values()))
  windows={};lookup={}
  for demo,x in arrays.items():
   for i in range(len(x)):
    seq=x[np.minimum(np.arange(i,i+8),len(x)-1)]
    lookup.setdefault(seq.tobytes(),[]).append((demo,i))
  prev={r['sample']:r for r in js(base/('manifest%d.json'%t)) if r['task']==t}
  paths=sorted((o/'features'/str(t)).glob('*.pt'));assert len(prev)==len(paths)
  matches=0
  for p in paths:
   x=torch.load(p,map_location='cpu');r=prev[p.name];digest=sha(p);matches+=int(r['sha256']==digest)
   assert x['feature'].shape==(1,8,4,512) and torch.isfinite(x['feature']).all()
   aa=x['actions'][0].numpy();pairs=lookup[aa.tobytes()]
   targets={(demo,min(i+7,len(arrays[demo])-1)) for demo,i in pairs}
   unique=len(targets)==1;demo,u=next(iter(targets)) if unique else ('INVALID',-1)
   assert (demo,u)==(r['demo'],r['u']),(t,p.name,demo,u,r)
   windows[p.name]=dict(sha256=digest,identity_unique=unique,demo_id=demo,target=u,possible_starts=[i for _,i in pairs],length=len(arrays[demo]) if unique else 0,last_action=aa[-1].tolist())
  write(o/'bindings'/('task%d.json'%t),dict(hdf5=str(hp),hdf5_sha256=spec['hdf5_sha256'],windows=windows))
  valid,proof=derive(o,t)
  assert len(valid)==spec['valid'] and set(valid)=={n for n,v in prev.items() if v['bc_valid']}
  for n,v in valid.items():assert hashlib.sha256(v['next_action'].tobytes()).hexdigest()==prev[n]['expected_label']
  for n,r in prev.items():
   if n not in valid:valid[n]=dict(task=t,sample=n,demo=r['demo'],u=r['u'],bc_valid=False,next_action=np.zeros(7,dtype=np.float32),sample_sha256=windows[n]['sha256'])
   catalog[t,n]=dict(task=t,sample=n,demo=r['demo'],u=r['u'],bc_valid=r['bc_valid'],sha256=windows[n]['sha256'],relative_path='features/%s/%s'%(t,n))
  lp=o/('labels%d.pth'%t);save(lp,valid);labels[str(t)]=dict(path=str(lp),sha256=sha(lp))
  audit[t]=dict(valid=spec['valid'],total=len(paths),historical_file_sha_matches=matches,label_sha_matches=spec['valid'],invalid=proof['invalid'])
  if t<9:
   k=(len(paths)+1)//2
   _,report=select(list(map(str,paths)),k,population,windows)
   fixed=js(base/'selectors.json')[str(t)]
   members[t]={'Random':random.Random(seed).sample(sorted(prev),k),'RA':fixed['selected_ids'],'KCenter':fixed['original_ids']}
   assert members[t]['Random']==fixed['random_draw_ids'] and fixed['anchor_ids']==report['anchor_ids']
   audit[t].update(recomputed_RA_intersection=len(set(report['selected_ids'])&set(fixed['selected_ids'])),recomputed_K_intersection=len(set(report['original_ids'])&set(fixed['original_ids'])),frozen_swaps=fixed['swap_count'])
   assert all(set(v)<=set(prev) for v in members[t].values())
   assert all(len(set(v))==len(v)==k for v in members[t].values())
   assert set(report['anchor_ids'])<=set(members[t]['RA'])
   audit[t].update(quota=k,anchors=len(report['anchor_ids']),exchanges=report['swap_count'])
   write(o/('selection%d.json'%t),jsonable(report))
  print('verified',t,audit[t],flush=True)
 write(o/'INPUT_AUDIT.json',audit)
 for sel in protocol['selectors']:
  d=ROOT/'cases'/(key+'_'+sel);d.mkdir(parents=True)
  runtime(d,base,sel,old);buf=d/'members';buf.mkdir()
  for kind in ('eval','random'):
   conf=cfg(base,kind,o);conf['selector']=sel;conf['buffer_dir']=str(buf);write(d/('resolved_'+kind+'.json'),conf)
  valids={}
  for t in range(6,10):
   rows=sorted([v for (j,n),v in catalog.items() if j==t or (j<t and n in members[j][sel])],key=lambda r:(r['task'],r['sample']))
   random.Random(seed).shuffle(rows)
   pop[t]=len(rows);valids[t]=sum(r['bc_valid'] for r in rows)
   historic=js(base/('manifest%d.json'%t))
   assert [v['task'] for v in rows]==[v['task'] for v in historic]
   if sel=='RA':assert valids[t]==js(base/'DEBR_VALID.json')[str(t)]
   if sel=='Random':assert [v['sample'] for v in rows]==[v['sample'] for v in historic]
   info=jsonable(build_ifa_similarity_matrix(t,str(o/'features'),str(buf)))
   write(d/('ifa_task%d.json'%t),dict(info=info,reference_pairs_random=js(base/('ifa%d.json'%t))['info']['selected_pairs']))
   write(d/'manifests'/('task%d.json'%t),dict(rows=rows,bc_valid=valids[t],population=pop[t]))
   if t<9:
    for n in members[t][sel]:os.link(o/'features'/str(t)/n,buf/('t%d__%s'%(t,n)))
  assert sum((n+9)//10 for n in pop.values())*100==protocol['steps'][suite]
  inp=dict(production_budget=protocol['steps'][suite],admission_optimizer_calls=20,case=d.name,variant='ALIGN',seed=seed,suite=suite,selector=sel,labels=labels,initial_state=old['initial_state'],parent=str(o),align_parent=str(o),align_source=str(base/'src'),contract=sha(ROOT/'frozen.json'))
  write(d/'INPUT.json',inp)
  (d/'layout.py').write_text("from pathlib import Path\nARMS='A'\nWORKSPACE=Path(__file__).resolve().parents[2]\nDATA_PRIVATE=WORKSPACE/'models'\nOUTPUT={'A':DATA_PRIVATE/Path(__file__).parent.name}\ndef model_path(arm,stage):return OUTPUT[arm]/('stage%d.pth'%stage)\n"+'SUITE=%r\nSEED=%d\nPOP=%r\nVALID=%r\n'%(suite,seed,pop,valids))
  write(d/'LOCK.json',{str(p.relative_to(d)):sha(p) for p in d.rglob('*') if p.suffix in ('.py','.json')})
 write(o/'READY.json',{s:sha(ROOT/'cases'/(key+'_'+s)/'LOCK.json') for s in protocol['selectors']})
if __name__=='__main__':main(sys.argv[1])

