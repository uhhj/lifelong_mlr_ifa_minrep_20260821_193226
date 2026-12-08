from field_v1 import *
from arm_adapter import solve,velocity,arm_observation
from evaluate_v3 import binary_events
import os
C=Cache(cache)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def tensor(x):return torch.as_tensor(x,device=device,dtype=torch.float32)
def durations(indices):
 return (TS[indices]-TS[indices-3])*1e-9
def vels(indices):
 return (Q[indices,:6]-Q[indices-3,:6])/durations(indices)[:,None]
@torch.inference_mode()
def features(m, windows):
 out=[]
 for i in range(0,len(windows),12):
  pixels=np.stack([fn() for fn in windows[i:i+12]])
  x=torch.as_tensor(pixels,device=device).flatten(0,1)
  out.append(m.encode(x,torch.arange(len(pixels)*8,device=device).reshape(-1,8)))
 return torch.cat(out)
def fit_arm(m):
 valid=arr('gripper_valid');gap=arr('gap_after')
 train=[e for e in meta['episodes'] if e['split']=='train']
 assert len(train)==61
 starts=np.array([e['start'] for e in train])
 rows=np.array([i for e in train for i in range(e['start']+3,e['stop']) if not gap[i-3:i].any()])
 vel=vels(rows)
 delta=T[rows-1,:6]-Q[rows,:6]
 tau=(vel*delta).sum(0)/(vel*vel).sum(0)
 idx=np.array([i for e in train for i in range(e['start']+7,e['stop'],8) if not gap[i-7:i].any() and valid[i]])
 z=features(m,[lambda i=i:I[i-7:i+1] for i in idx])
 x=torch.cat([z,m.state_normalized(tensor(Q[idx]))[:,:6]],dim=1).cpu().double().numpy()
 y=Q[idx,6].astype(float)
 xc=x-x.mean(0)
 # Fixed ridge strength, set before viewing validation; no test features.
 coef=np.linalg.solve(xc.T@xc+10*np.eye(x.shape[1]),xc.T@(y-y.mean()))
 return dict(coef=np.r_[coef,y.mean()-x.mean(0)@coef].tolist(),tau=tau.tolist(),open=float(np.median(Q[starts[valid[starts]],6])),center=float(meta['state_center'][6]),n=len(idx))
def configs():
 cases={'original':('original',0,False),'open':('open',0,False),'center':('center',0,False),'visual':('visual',0,False)}
 for key in ['original','open','visual']:
  for suffix,beta,lag in [('feedback',1.,False),('half',.5,True),('lag',1.,True)]:
   cases[key+'_'+suffix]=(key,beta,lag)
 return cases
def summary(records):
 def med(k):return num(np.median([x[k] for x in records if x.get(k) is not None]))
 values=[x['five'] for x in records if x['five'] is not None]
 return dict(count=len(records),covered=sum(x['covered'] for x in records),n5=len(values),five=med('five'),worst=num(max(values)),first=med('first'),pickup=med('pickup'),carry=med('carry'),release=med('release'),joint=med('joint'),seam=med('seam'),p95=med('p95'),final=med('final'),per=records)
def metrics(plan,arm,jaw):
 l,h=plan['lo'],plan['hi'];t=T[l:h]
 mask=np.isfinite(arm[:,0])
 assert np.array_equal(mask,np.isfinite(jaw))
 target=ev.pose_mm(t[:,:6].astype(float));dist=np.linalg.norm(ev.pose_mm(arm.astype(float))-target,axis=1)
 valid=C.gripper_valid[l:h];g=C.gap_after[l:h]
 gr=binary_events(t[:,6],valid,g,3)
 pred=binary_events(jaw,valid&mask,g,3)
 c,r=gr['close'],gr['release']
 seams=[i for seq in plan['sections'] for i in seq[1:]]
 jump=np.degrees(np.abs(arm[seams]-arm[np.array(seams)-1])).max(1)
 def phase(u,v):
  s=dist[u:v];return num(np.nanmedian(s)) if np.isfinite(s).any() else None
 return dict(id=plan['id'],covered=int(mask.sum()),five=num(dist[15:40:8].mean()) if plan['n']==5 else None,
   first=num(dist[7]) if plan['n'] else None,final=num(dist[39]) if plan['n']==5 else None,
   joint=num(np.abs(np.degrees(arm[mask]-t[mask,:6])).mean()),seam=num(np.percentile(jump,95)),p95=num(np.percentile(dist[mask],95)),
   pickup=phase(0,c+1) if c is not None else None,carry=phase(c+1,r) if c is not None and r is not None else None,
   release=phase(r,None) if r is not None else None,grip=pred)
@torch.inference_mode()
def evaluate(m,fit,split,cases):
 plans=C.plan(split);seqs=[];rows=[];windows=[]
 for j,p in enumerate(plans):
  for sec in p['sections']:
   seq=[]
   for i in sec:
    seq.append(len(rows));rows.append((j,i,p['lo']+i))
    windows.append(lambda p=p,i=i:C.history(p,i))
   seqs.append(seq)
 z=features(m,windows)
 feedback=tensor(np.stack([Q[v] for j,i,v in rows]))
 jaw=m.gripper(torch.cat([z,m.state_normalized(feedback)],1)).float()*m.command_scale[6]+m.command_center[6]
 names=list(cases);K=len(names);raws=m.state_normalized(feedback)
 st=torch.stack([arm_observation(m,z,feedback,cases[name][0],fit) for name in names],1)
 alt=feedback.clone();alt[:,6]=30.
 for kind in set(c[0] for c in cases.values())-{'original'}:
  assert torch.equal(arm_observation(m,z,feedback,kind,fit),arm_observation(m,z,alt,kind,fit))
 bb=tensor([cases[n][1] for n in names])[None,:,None]
 lag=tensor([cases[n][2] for n in names])[None,:,None]
 kappa=tensor(fit['tau'])
 decay=.7**torch.arange(1,9,device=device,dtype=torch.float32)
 all_arms=torch.empty((len(rows),K,8,6),device=device)
 center,scale=m.command_center[:6],m.command_scale[:6]
 for b in range(max(map(len,seqs))):
  active=[s for s in seqs if b<len(s)]
  ix=[s[b] for s in active];q=feedback[ix,:6]
  if b==0:
   prev=tensor(np.stack([T[r-1,:6] if i else Q[r,:6] for j,i,r in (rows[v] for v in ix)]))[:,None].expand(-1,K,-1)
   origin=prev
  else:
   prev=all_arms[[s[b-1] for s in active],:,-1]
   vel=tensor(vels(np.array([rows[v][2] for v in ix])))
   estimate=q[:,None]+lag*(vel*kappa)[:,None]
   origin=prev+bb*(estimate-prev)
  n=len(ix)
  trajectories=m.integrate(((origin-center)/scale).reshape(-1,6),st[ix].reshape(-1,7),z[ix].repeat_interleave(K,0)).reshape(n,K,8,6)*scale+center
  all_arms[ix]=trajectories+(prev-origin)[:,:,None,:]*decay[None,None,:,None]
 assert torch.isfinite(all_arms).all() and torch.isfinite(jaw).all()
 arms=all_arms.cpu().numpy();width=jaw.cpu().numpy()
 paths=[(np.full((K,p['hi']-p['lo'],6),np.nan),np.full(p['hi']-p['lo'],np.nan)) for p in plans]
 for u,(j,i,v) in enumerate(rows):paths[j][0][:,i:i+8]=arms[u];paths[j][1][i:i+8]=width[u]
 # Compare the reusable single-block solver to each vectorized path on a non-initial block.
 seq=next(s for s in seqs if len(s)>=5);i=seq[2]
 for a,name in enumerate(names):
  ar,gr=solve(m,z[i:i+1],feedback[i:i+1],all_arms[seq[1],a,-1][None],tensor(vels(np.array([rows[i][2]]))),cases[name],fit)
  torch.testing.assert_close(ar[0],all_arms[i,a],atol=1e-5,rtol=1e-5)
  torch.testing.assert_close(gr[0],jaw[i],atol=1e-4,rtol=1e-5)
 result={name:summary([metrics(p,paths[j][0][k],paths[j][1]) for j,p in enumerate(plans)]) for k,name in enumerate(names)}
 for row in result.values():assert [x['grip'] for x in row['per']]==[x['grip'] for x in result['original']['per']]
 return result
def choose(val):
 # Dimensionless relative validation errors; main metric 50%, then pickup, carry, release, seams and tail.
 base=val['original']; weights=dict(five=.5,pickup=.15,carry=.1,release=.1,seam=.05,p95=.1)
 score={k:sum(w*v[a]/base[a] for a,w in weights.items()) for k,v in val.items()}
 eligible=[k for k in val if k.startswith(('visual_','open_'))]
 return dict(score=score,weights=weights,chosen=min(eligible,key=score.get))
if __name__=='__main__':
 results={}
 for g in ['C','B']:
  m=load(g);fit=fit_arm(m);print('fitted',g,fit['tau'],fit['open'])
  val=evaluate(m,fit,'val',configs());selection=choose(val);winner=selection['chosen']
  lock=dict(config=configs()[winner],fit=fit,selection=selection,weight=sha(run/g/'ema_015.pt'))
  lockfile=Path(__file__).with_name(Path(__file__).stem+'_'+g+'_lock.json')
  lockfile.open('x').write(json.dumps(lock,allow_nan=False))
  print('locked',g,winner,selection['score'])
  testnames=dict.fromkeys(['original','open','center','visual','original_lag','original_feedback',winner,winner.split('_')[0],'original_'+winner.split('_')[1]])
  test=evaluate(m,fit,'test',{k:configs()[k] for k in testnames})
  results[g]=dict(val=val,test=test,selection=selection,params={k:v for k,v in fit.items() if k!='coef'},lock_sha=sha(lockfile))
  print('test',g,[(k,v['five']) for k,v in test.items()])
  del m
 save(results)
