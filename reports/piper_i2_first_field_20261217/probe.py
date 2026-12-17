from pathlib import Path
import json,sys
s=Path(sys.argv[1]).resolve()
logs=s.parent/'policy_runs'
i2=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216'
def rd(f):return json.loads(f.read_bytes())
import numpy as np,collections,math
files=[logs/x for x in ["20261217_130225_3119052_I2-Drawer-J35-Wrist-E03-5-20261217.jsonl","20261217_130717_3120173_I2-Drawer-J35-Wrist-E03-5-20261217.jsonl"]]
def rows(f):return list(map(json.loads,f.read_bytes().splitlines()))
def get(f):
 r=rows(f); start=next(e for e in r if e['event']=='start')
 a=[e for e in r if e.get('mode')=='execute' and e['event']=='prediction']
 rec={x['stamp']:x for x in rows(f.with_suffix('')/'inputs.jsonl')if x['mode_at_query']=='execute'}
 return r,start,a,[rec[x['stamp']]for x in a]
sys.path.insert(0,str(s))
from i1_eef_ik import fk
def calc(f):
 r,start,a,h=get(f)
 st=start['mono_ns']
 t=(np.array([e['send_started_ns'] for e in a])-st)*1e-9
 q,p,sent=[np.array([e[k] for e in a]) for k in ['q','p','sent']]
 x=fk(q[:,:6])[0]
 curr=np.array([e['gripper_at_image']['current_ma']for e in a])
 changes=np.flatnonzero([e['pika_write_sent']for e in a])
 return t,q,p,x,curr,changes,a,h
meta=rd(i2/'cache/metadata.json')['episodes']
marks=rd(i2/'variants/J/phase_marks.json')
train=[y for y in marks if y['split']=='train']
state,images,times,cmds=[np.load(i2/'cache'/f'{n}.npy',mmap_mode='r')for n in ['state','images','stamps_ns','command']]
def positions(ids):return fk(state[ids,:6].astype(float))[0]
def field(z):return np.asarray(z).round(2).tolist()
def stat(z):return field(np.percentile(z,[0,10,50,90,100],axis=0))
cl=[y['close']for y in train]
starts=[y['start'] for y in train]
cp=positions(cl)
sp=positions(starts)
pick=next(y for y in train if y['rank']==4)
import cv2,torch
import runner
torch.set_num_threads(2)
torch.cuda.set_per_process_memory_fraction(.14)
obj=runner.load_policy(runner.PROFILES['I2-Drawer-J35-Wrist-E03-5-20261217'])
def infer(x,w=None):
 obj.rows=np.array(h[j]['plan']['state_rows'],dtype=np.float32)
 if w is not None:
  obj.rows[:,6]=w
 obs=q[j].copy()
 b=obj._rollout(x.copy()[None],obs,obs)
 y=obj.static_outputs[1].float().softmax(-1).cpu().numpy()
 return [int(sum(b[:,6]==5)),round(float((y[:,1]+y[:,2]).max()),4)]
def demo(m):
 j=m['close']
 return images[j-7:j+1]
out=[]
for f in files:
 t,q,p,x,c,g,a,h=calc(f)
 res=[]
 for j in range(48,129,8):
  assert h[j]['plan']['recomputed']
  stack=np.stack([np.stack(np.split(cv2.imread(str(f.with_suffix('')/r['images']['model']))[:,:,::-1],2,axis=1)).transpose(0,3,1,2) for r in h[j]['window']])
  raw=infer(stack)
  assert obj.intents==h[j]['plan']['jaw_plan']
  assert raw[0]==sum(item in ('CLOSE','HOLD')for item in h[j]['plan']['jaw_plan'])
  trials=[]
  for m in train:
   block=demo(m)
   if np.load(i2/'cache/gap_after.npy',mmap_mode='r')[m['close']-7:m['close']].any():continue
   trials.append([infer(np.stack((stack[:,0],block[:,1]),1))[0]>0,
                  infer(np.stack((block[:,0],stack[:,1]),1))[0]>0,
                  infer(block)[0]>0])
  res.append([j,raw,[infer(stack,w)for w in (50,62,69.6)],len(trials),np.sum(trials,axis=0).tolist()])
 out.append(res)
 print('verified',len(out),flush=True)
print(json.dumps(out))
