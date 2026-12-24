"""Read-only input checks, isolated simulation resets, no evaluation or training attempts."""
from prepare import *
def setup():
 check()
 import yaml
 (ROOT/'datasets').mkdir(exist_ok=True)
 for suite in protocol['suites']:
  for q in js(ROOT/'refs'/(suite+'_41')/'INPUT.json')['labels'].values():
   dst=ROOT/'datasets'/('libero_'+suite.lower())/Path(q['hdf5']).name
   dst.parent.mkdir(exist_ok=True)
   if not dst.is_symlink():dst.symlink_to(ROOT/'inputs'/dst.name)
 (ROOT/'config').mkdir(exist_ok=True)
 scene=ROOT/'scene'
 cfg=dict(benchmark_root=str(scene),datasets=str(ROOT/'datasets'),bddl_files=str(scene/'bddl_files'),init_states=str(scene/'init_files'),assets=str(scene/'assets'))
 (ROOT/'config/config_adaptation.yaml').write_text(yaml.safe_dump(cfg))
 d=ROOT/'openai/clip-vit-base-patch16';d.mkdir(parents=True,exist_ok=True)
 for n in ['config.json','merges.txt','preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json','pytorch_model.bin']:
  if not (d/n).is_symlink():(d/n).symlink_to(ROOT/'inputs'/n)
def test(suite,mode):
 key=suite+'_41';base=env(key)
 import torch,numpy as np
 from coreset_exp.model import get_benchmark,get_task_embs,control_seed
 from coreset_exp.configure import make_config
 from libero.lifelong.metric import OffScreenRenderEnv,SubprocVectorEnv
 from easydict import EasyDict
 from caet_v3_exp.train import build
 from ra_exp.storage import select
 c=EasyDict(cfg(base,'random',ROOT/'tmp'/('preflight_'+suite)))
 c.experiment_dir=str(ROOT/'tmp'/('test_'+suite));control_seed(41)
 b=get_benchmark(c.benchmark_name)(0);b.set_task_embs(get_task_embs(c,[b.get_task(i).language for i in range(10)]))
 x,_=make_config('export');assert x['train']['batch_size']==1
 assert sha(c.pretrain)==protocol['pretrain'][suite]
 for t in range(6,10):
  task=b.get_task(t);initial=Path(c.init_states_folder)/task.problem_folder/task.init_states_file;bd=Path(c.bddl_folder)/task.problem_folder/task.bddl_file
  assert bd.is_file();arr=torch.load(initial);assert len(arr)>=20
  for seed in protocol['seeds']:
   ref=js('reference.json')[suite+'_'+str(seed)]
   ih=sha(initial)
   for r in ref:
    if r['task']!=t:continue
    i=r['initial_index'];z=np.random.RandomState(20261024+seed*1000+t*100+i).standard_normal((600,7)).astype(np.float32)
    assert r['noise_sha256']==hashlib.sha256(z.tobytes()).hexdigest() and r['initial_file_sha256']==ih and r['initial_sha256']==hashlib.sha256(np.asarray(arr[i]).tobytes()).hexdigest()
  print(suite,t,task.name,'reference pairing PASS',flush=True)
  if mode=='sim':
   args=dict(bddl_file_name=str(bd),camera_heights=c.data.img_h,camera_widths=c.data.img_w)
   v=SubprocVectorEnv([lambda:OffScreenRenderEnv(**args) for _ in range(10)])
   try:
    v.seed(41);ob=v.reset();assert len(ob)==10 and len(ob[0]['agentview_image'])==c.data.img_h
    print('EGL reset OK',t,flush=True)
   finally:v.close()
 if mode=='model':
  import torch.distributed as dist
  dist.init_process_group('nccl');torch.cuda.set_device(0)
  try:
   a,b=build(c)
   expected=js(base/'INPUT.json')['initial_state']
   hashes={k:hashlib.sha256(v.detach().cpu().numpy().tobytes()).hexdigest() for k,v in a.policy.state_dict().items()}
   assert hashes==expected['tensors']
   print('strict downstream PASS',suite,len(hashes))
  finally:dist.destroy_process_group()
if __name__=='__main__':
 setup();test(*sys.argv[1:])
