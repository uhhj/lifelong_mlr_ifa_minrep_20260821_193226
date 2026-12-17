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

def summary(f):
 t,q,p,x,c,g,a,h=calc(f)
 xp=fk(p[:,:6])[0]
 xs=fk(np.array([y['sent'] for y in a])[:,:6])[0]
 dist=np.linalg.norm(x[:130,None,:]-cp[None,:,:],axis=2)
 i,k=np.unravel_index(dist.argmin(),dist.shape)
 def point(j):
  return [int(j),round(float(t[j]),3),field(x[j]),field(q[j,6])]
 plans=[]
 for j in [48,72,80,88,96,104,112,120,128]:
  v=h[j]['plan']
  assert v['recomputed']
  before=xp[j+7]-fk(q[j:j+1,:6])[1][0]@np.array(v['wrist_delta_mm'])
  plans.append([point(j),field([before[2],xp[j+7,2],xs[j+7,2],x[j+8,2]]),dict(collections.Counter(v['jaw_plan']))])
 post=[j for j,e in enumerate(h) if e['plan']['policy_stage']=='post']
 return dict(n=len(t),start=point(0),end=point(-1),stop=rows(f)[-1]['detail'],
  send_interval_ms_first130=stat(np.diff(t[:130])*1000),send_interval_ms_full=stat(np.diff(t)*1000),
  nearest=[point(i),field(cp[k]),field(dist[i,k])],
  stages=dict(collections.Counter(y['plan']['policy_stage']for y in h)),
  post_start=point(post[0]) if post else None,plans=plans,
  usb=[[point(j),a[j]['pika_17_dispatch']['sent_mm']]for j in g],
  width_mm=stat(q[:,6]),closure=[point(j)for j in [144,152,168,184]])
out=dict(train=len(train),close_xyz=stat(cp),close_elapsed_s=stat((times[cl]-times[starts])*1e-9),
 held=stat(state[[y['hold']for y in train],6].astype(float)),
 source_demo=field(positions([pick['start'],pick['start']+48,pick['close']])),
 trials=[summary(f)for f in files])
print(json.dumps(out))
