"""Read-only survey of two executed trials and five M7 references.

Arguments after the console directory are seven local log paths in
the order documented in README.md. Scope is limited to archived data.
"""
import sys,json,hashlib,math,collections
from pathlib import Path
import numpy as np
s=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(s))
from i1_eef_ik import fk
def sources():
    if len(sys.argv)!=9:
        raise SystemExit('Expected console directory and seven local JSONL paths')
    files=[Path(x).resolve()for x in sys.argv[2:]]
    tags=['20261220_133503','20261220_134807','20261217_205040',
          '20261217_204039','20261217_204232','20261217_204546','20261217_204811']
    if [f.stem[:15]for f in files]!=tags:
        raise ValueError('Unexpected archive IDs or order')
    # Keep the original replay IDs. Slots 2-4 are unrelated and always unused.
    return files[:2]+[None]*3+files[2:]
paths=sources()
def records(n):
 f=paths[n]
 z=[json.loads(q)for q in f.open('rb')if b'"start"'in q or b'"sent":'in q or b'"event": "end"' in q]
 st=next(r for r in z if r['event']=='start')
 t=st['mono_ns']
 a=[w for w in z if w.get('sent')]
 return a,t
def parse(n):
 a,t=records(n)
 ts=np.array([(p['mono_ns']-t)/1e9 for p in a])
 q,p,u,m=[np.array([l[x]for l in a])for x in ['q','p','sent','measured_at_send']]
 w=q[:,6];intents=u[:,6]
 xyz,R=fk(q[:,:6])
 c=int(np.flatnonzero(intents==5)[0])
 return a,t,ts,q,p,u,m,w,intents,xyz,R,c
def n1(z,d=1):return np.asarray(z).round(d).tolist()
def show(z):print(json.dumps(z,default=lambda v:v.tolist()))
def get_train():
 root=s.parent/'offline_training'
 cache=s.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
 inc=root/'incremental_i2_original_20261217'
 meta=json.loads((cache/'metadata.json').read_bytes())['episodes']
 q=np.load(cache/'state.npy')
 u=np.load(cache/'command.npy')
 v=np.load(cache/'gripper_valid.npy').astype(bool)
 stamps=np.load(cache/'stamps_ns.npy')
 idx=np.load(inc/'windows.npz')['I2_train']
 spec=json.loads((inc/'index.json').read_bytes())['splits']['I2']['train']
 assert hashlib.sha256(idx.astype('<i8').tobytes()).hexdigest()==spec['windows_sha']
 X=fk(q[:,:6])[0]
 starts=[];ev=[];tr=[]
 for e in meta:
  if e['split']!='train':continue
  a,b=e['start'],e['stop']
  ids=np.flatnonzero(v[a:b])+a
  edges=ids[1:][np.diff(u[ids,6]>=50)]
  assert len(edges)>=5 and (u[edges[:5],6]>=50).tolist()==[False,True,False,True,False]
  starts.append(a);ev.append(edges[:5]);tr.append(e)
 assert len(tr)==spec['episodes']==50
 return q,X,np.array(starts),np.stack(ev),stamps
def metrics():
 q0,x0,starts,marks,stamps=get_train()
 cluster=x0[marks[:,0]]
 def stat(a):
  return n1(np.percentile(a,[0,10,50,90,100],axis=0),2)
 def brief(i,arr,ts):
  return dict(index=int(i),seconds=round(ts[i],4),xyz=n1(arr[i],2))
 planes=[70,90,110,120,130,140,150,160]
 result=dict(train_close_percentiles=stat(cluster),train_n=len(cluster),at_y={},samples=[])
 for y in planes:
  comp=[a+np.argmin(abs(x0[a:b+1,1]-y))for a,b in zip(starts,marks[:,0])]
  result['at_y'][y]=stat(x0[comp])
 for n in [0,1,5,6,7,8,9]:
  f=paths[n]
  events=[json.loads(line)for line in f.open('rb') if b'"event": "prediction"'not in line]
  a,t,ts,q,p,u,m,w,intents,xyz,R,c=parse(n)
  xp=fk(p[:,:6])[0]
  xu=fk(u[:,:6])[0]
  xm=fk(m[:,:6])[0]
  tip=np.linalg.norm(xyz[:c+1,None]-cluster[None],axis=-1).min(1)
  near=int(tip.argmin())
  def plane(y):return int(np.argmin(abs(xyz[:c+1,1]-y)))
  def pos(j):return brief(j,xyz,ts)
  phase=[z['i1_plan']['m6_stage']for z in a]
  route=[(j,round(ts[j],4),int(v))for j,v in enumerate(phase) if not j or v!=phase[j-1]]
  b=int(np.argmin(abs(ts-ts[c]-.70)))
  # Delay based on the first actual sub-10 mm feedback and the successful write timestamp.
  usb=a[c]['pika_17_dispatch']
  assert usb['sent_mm']==5 and a[c]['pika_write_sent']
  ii=next((k for k in range(c,len(a)) if w[k]<10),None)
  end=events[-1]
  lag=[(z['mono_ns']-z['stamp'])/1e6 for z in a]
  res=dict(log=f.stem[:15],sha256=hashlib.sha256(f.read_bytes()).hexdigest(),steps=len(a),start=pos(0),
           closure=pos(c),at_send_xyz=n1(xm[c],2),near=pos(near),min_mm=round(tip[near],2),close_mm=round(tip[c],2),
           at_depth={y:pos(plane(y))for y in planes},width_at_command=round(w[c],2),width_700=round(w[b],2),
           first_below_10_s=None if ii is None else round((a[ii]['feedback_ns']['gripper_ns']-usb['usb_written_ns'])/1e9,4),
           write_s=round((usb['usb_written_ns']-t)/1e9,4),stages=route[:8])
  if n<2:
   table={}
   for line in (f.with_suffix('')/'inputs.jsonl').open('rb'):
    if b'"mode_at_query": "execute"'in line:
     r=json.loads(line)
     table[r['stamp']]=r['plan']
   plans=[table[z['stamp']]for z in a]
   modes=[z['component']for z in plans]
   i=next(k for k in range(1,c)if modes[k-1]==1 and modes[k]==2 and xp[k,2]-xyz[k,2]>5)
   j=next(k for k in range(i+1,c)if modes[k]!=2)
   raw=next((k for k in range(c+1)if plans[k]['jaw_source_mm']<50),None)
   def first(v):return next(x for x in events if x['event']==v)
   prev=first('preview')
   from datetime import datetime,timezone,timedelta
   wall=datetime.fromtimestamp((prev['wall_ns']+t-prev['mono_ns'])/1e9,timezone(timedelta(hours=8)))
   cmd=u[:,6]
   assert np.all(cmd[:c]==55) and np.all(cmd[c:]==5)
   res.update(start_time=wall.isoformat(timespec='seconds'),outcome=end['outcome'],
              stop_confirmed='STOP' in end['detail'] and '\u5df2\u6536\u5230' in end['detail'],
              duration=round((end['mono_ns']-t)/1e9,4),
              confirm_ms=round((t-first('start_confirmed')['mono_ns'])/1e6,2),
              event_age_ms=n1([np.median(lag),max(lag)],2),
              gap_max_ms=round(max(np.diff(ts))*1000,2),full=sum(bool(z['full'])for z in a),
              missing_state=sum(bool(z['missing_state_indices'])for z in plans),
              last_width=round(w[-1],3),switch=pos(i),last_in_span=pos(j-1),rise_preclose=round(xyz[c,2]-xyz[i,2],2),
              before_closure=round(ts[c]-ts[i],4),lift_sent_above_5=int(np.sum((xu-xyz)[i:j,2]>5)),
              predicted_z=stat((xp-xyz)[i:j,2]),sent_z=stat((xu-xyz)[i:j,2]),
              max_target_change_mm=round(np.linalg.norm((xp-xu)[i:j],axis=1).max(),3),
              max_pre_switch_change_mm=round(np.linalg.norm((xp-xu)[:i],axis=1).max(),3),
              limited_axes_before_switch=np.sum(abs((p-u)[:i,:6])>1e-6,axis=0).tolist(),
              first_raw_sub50=pos(raw) if raw is not None else None,
              raw_at_close=round(plans[c]['jaw_source_mm'],2),stage_at_close=phase[c])
  result['samples'].append(res)
 result['initial_two_joint_max_deg']=round(float(np.rad2deg(abs(parse(0)[3][0,:6]-parse(1)[3][0,:6])).max()),3)
 result['fk_sha256']=hashlib.sha256((s/'i1_eef_ik.py').read_bytes()).hexdigest()
 return result

if __name__=='__main__':show(metrics())
