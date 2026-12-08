"""Reproduce P0 block offsets with candidate-local target histories. No device I/O."""
from field_v1 import *
from arm_adapter import solve, velocity, arm_observation
from evaluate_v3 import wrist_left

@torch.inference_mode()
def compare(g,m,lock,p):
 fit=lock['fit']
 a,s,streams=getcase(p)
 q=np.array([x['q'] for x in a])
 ts=np.array([x['stamp'] for x in a],dtype=np.int64)
 t=(ts-ts[0])/1e9
 ref=meta['episodes'][51];lo=ref['start']
 rows=np.rint(t*30).astype(int)
 goals=T[lo+rows].astype(float)
 hist={i:enc(m,x[None]) for i,x in streams}
 cases={'base':('original',0,False),'decoupled':(lock['config'][0],0,False),'anchor':('original',*lock['config'][1:]),'both':lock['config']}
 result={}
 def tn(x):return torch.as_tensor(np.asarray(x)[None],device=device,dtype=torch.float32)
 for name,cfg in cases.items():
  prev=np.array(s['initial']);raw=[];sent=[];fault=None;numdiff=0.;gripdiff=0.;widths=[];predicted=[]
  for i,x in enumerate(a):
   if i in hist:
    speed=velocity(q[:i+1],t[:i+1]) if i else np.zeros(6)
    def get(prev,jaw):
     obs=tn(np.r_[q[i,:6],jaw])
     with amp():
      arm,w=solve(m,hist[i],obs,tn(prev),tn(speed),cfg,fit,i==0)
     return torch.cat((arm,w[:,:,None]),2).cpu().numpy()[0]
    free=get(raw[-1] if i else prev,q[i,6])
    if fault is None:bound_block=get(prev,q[i,6])
    wa=arm_observation(m,hist[i],tn(q[i]),cfg[0],fit)[0,6]*m.state_scale[6]+m.state_center[6]
    widths.append(num(wa.item()))
    if name=='both':
     alt=get(raw[-1] if i else prev,30.)
     numdiff=max(numdiff,float(abs(free[:,:6]-alt[:,:6]).max()))
     original=step(m,hist[i],q[i:i+1],prev[None])[0]
     gripdiff=max(gripdiff,float(abs(free[:,6]-original[:,6]).max()))
   k=x['i1_plan']['offset'];raw.append(free[k].copy())
   if fault is None:
    try:prev=bound(a,s,i,bound_block[k],prev)
    except ValueError as e:
     fault=[i,str(e)[:120]];continue
    sent.append(prev.copy());predicted.append(bound_block[k])
  def stats(path):
   n=len(path);path=np.asarray(path);arm=path[:,:6]
   d=np.linalg.norm(ev.pose_mm(arm.astype(float))-ev.pose_mm(goals[:n,:6]),axis=1)
   j=np.degrees(arm);jaw=path[:,6]
   return dict(n=n,mean40=num(np.mean(d[:40])),mae40=num(abs(j[:40]-np.degrees(goals[:min(n,40),:6])).mean(0)),j6_last=num(j[-1,5]),j6_at_39=num(j[39,5]) if n>=40 else None,min_width=num(min(jaw)),closes=int((jaw<50).sum()),trajectory=num(path))
  if name=='both':assert numdiff==0 and gripdiff==0
  if name=='base' and g=='C':
   assert len(sent)==len(a) and np.max(abs(np.array(sent)-np.stack([v['sent'] for v in a])))<1e-5
  result[name]=dict(own=stats(raw),bounded=stats(sent),fault=fault,arm_input_mm=widths,arm_invariance=numdiff,grip_max_delta=gripdiff)
 return result
if __name__=='__main__':
 output={}
 for g in ('C','B'):
  m=load(g);lock=read(Path('validate_v1_'+g+'_lock.json'))
  assert sha(run/g/'ema_015.pt')==lock['weight']
  output[g]=[compare(g,m,lock,p) for p in files]
  print(g,'complete')
  del m
 save(output)
