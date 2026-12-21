"""Read archived prediction, command and camera records only. Episode order is Sync then Quiet."""
from pathlib import Path
import sys,json,hashlib,datetime
import numpy as np,cv2
cv2.setNumThreads(1)
KEYS='230058 230203 230829 231031 231151 231306 231515 192801 193320 193412 193533 193634 193733 193858 193947 194057 194226 194449 194550'.split()
def read(p):
 return [json.loads(b)for b in p.open('rb')if b.strip()]
def roi(src,target,rect,search):
 x,y,w,h=rect;x0,y0,x1,y1=search
 res=cv2.matchTemplate(target[y0:y1,x0:x1],src[y:y+h,x:x+w],cv2.TM_CCOEFF_NORMED)
 _,v,_,(x2,y2)=cv2.minMaxLoc(res)
 return [x2+x0-x,y2+y0-y,round(v,3)]
def stamp(t):return datetime.datetime.fromtimestamp(t*1e-9,datetime.timezone(datetime.timedelta(hours=8))).strftime('%H:%M:%S')
def run(folder,station):
 sys.path.insert(0,str(station))
 from i1_eef_ik import fk
 def path(k):
    p,=folder.glob('20261221_'+k+'_*I2-*.jsonl')
    return p
 old=path(KEYS[7]);ref=cv2.imread(str(old.with_suffix('')/next(u['images']['scene']for u in read(old)if u.get('sent'))))
 result=[]
 for i,k in enumerate(KEYS,1):
    p=path(k);d=p.with_suffix('')
    rows=read(p);first=rows[0];assert sum(x['event']=='start' for x in rows)==1
    start=next(x['mono_ns']for x in rows if x['event']=='start')
    def sec(v):return (v-start)*1.e-9
    end=sec(rows[-1]['mono_ns']);y=[x for x in rows if x.get('sent')]
    meta={u['stamp']:u for b in (d/'inputs.jsonl').open('rb')if b'"execute"' in b and (u:=json.loads(b))['mode_at_query']=='execute'}
    z=[meta[r['stamp']]for r in y];plans=[r['plan']for r in z]
    t=np.array([sec(r['mono_ns'])for r in y])
    age=np.array([(r['mono_ns']-r['stamp'])*1e-6 for r in y])
    raw=np.array([r['measured_at_send']for r in y])
    xyz=fk(raw[:,:6])[0];w=raw[:,6]
    goals=np.array([r['sent'][6]for r in y]);steps=np.r_[0,np.flatnonzero(np.diff(goals))+1]
    a=cv2.imread(str(d/y[0]['images']['scene']));b=cv2.imread(str(d/y[-1]['images']['scene']))
    mix=np.array([r.get('sync_mix',0.)for r in plans])
    block=[]
    for j,l in zip(steps,list(steps[1:])+[len(t)]):
        block.append([int(j),round(t[j],3),int(goals[j]),round(w[j],2),round(min(w[j:l]),2),round(w[l-1],2),round(float(np.linalg.norm(xyz[l-1]-xyz[j])),1)])
    cues=[roi(ref,a,r,f) for r,f in [((720,127,84,160),(640,46,960,380)),((230,78,122,78),(170,40,425,200)),((827,35,150,135),(640,0,1200,320))]]
    changes=[roi(a,b,r,(225,0,412,243)) for r in [(290,102,40,46),(302,116,28,28),(307,87,50,60)]]
    last=next(reversed(meta.values()))
    entry=dict(idx=i if i<8 else i-7,model='Sync'if i<8 else 'Quiet',start=stamp(first['wall_ns']+start-first['mono_ns']),budget=first['policy']['duration'],
       end=round(end,3),reason=rows[-1]['detail'].split('；')[0],n=len(t),Hz=round(len(t)/end,2),age=np.percentile(age,[50,95]).round(1).tolist(),
       transitions=block,align=int((mix>0).sum()),weight=round(float(np.mean(mix)),3),reconcile=sum(int(r.get('sync_reconciled',0))for r in plans),
       parent_close=sum(r['pick4_parent_goal']==5 for r in plans),repairs=sum(r.get('sync_repairs',0) for r in plans),
       initial=cues,final=changes,tail_span=np.ptp(xyz[t>end-5],axis=0).round(1).tolist(),tail_history=len(last['window']),
       rejected=sum(r['event']=='start_rejected' for r in rows),log_sha=hashlib.sha256(p.read_bytes()).hexdigest())
    if i<8:
        m=json.loads((d/'pika_motor_history.json').read_bytes())['rows']
        neg=[r for r in m if start<=r[0]and r[1]<0]
        entry['negative']=[len(neg),round(min([x[1]for x in neg]or [0]),2)]
        entry['bad_send']=[round(r['width_mm'],2)for r in rows if r['event']=='pika_feedback_range']
        entry['close5']=int(np.sum((goals==5)&(np.arange(len(t))<next((j for j in steps if goals[j]==30),len(t)))))
        entry['tail_align']=int((mix[t>end-5]>0).sum())
        entry['tail_n']=int((t>end-5).sum())
        entry['align_span']=np.ptp(xyz[t>min(12,end-3)],axis=0).round(1).tolist()
        entry['raw_parent5_align']=sum(bool(r['pick4_parent_goal']==5 and r['sync_mix']>0)for r in plans)
    result.append(entry)
 return result
def extra(folder,station,frames):
 sys.path.insert(0,str(station))
 from i1_eef_ik import fk
 dtype=np.dtype([('w','<u8'),('t','<u8'),('id','<u4'),('a','u1'),('n','u1'),('b','<u2'),('v','V8')])
 def j5(start,end):
    chunks=[]
    for f in sorted(frames.glob('frames-*.bin'),reverse=True):
        n=f.stat().st_size//dtype.itemsize
        if not n:continue
        data=np.memmap(f,dtype,mode='r',shape=(n,))
        if int(data['t'][-1])<start:break
        if int(data['t'][0])>end:continue
        a,b=data['t'].searchsorted([start,end])
        chunks.append(data[a:b].copy())
    if not chunks:return None
    arr=np.concatenate(chunks[::-1]);r=arr[arr['id']==0x255];g=arr[arr['id']==0x265]
    v=np.frombuffer(r['v'].tobytes(),dtype='>i2').reshape(-1,4)[:,1].astype(float)
    flags=np.frombuffer(g['v'].tobytes(),dtype='u1').reshape(-1,8)[:,5]
    return [len(v),round(max(abs(v))/1000,2),int(np.sum(abs(v)>=10000)),int(np.sum(flags==164)),int(np.sum((arr['id']&0x20000000)!=0))]
 out=[]
 for i,k in enumerate(KEYS,1):
    p,=folder.glob('20261221_'+k+'_*I2-*.jsonl');d=p.with_suffix('')
    rows=read(p);start=next(x['mono_ns']for x in rows if x['event']=='start')
    y=[x for x in rows if x.get('sent')]
    xyz=fk(np.array([r['measured_at_send'][:6]for r in y]))[0]
    age=np.array([(r['mono_ns']-r['stamp'])*1.e-6 for r in y])
    ts=np.array([(r['mono_ns']-start)*1.e-9 for r in y])
    ids=[j for j,r in enumerate(y)if j and r['sent'][6]!=y[j-1]['sent'][6]]
    z=dict(start_deg=np.rad2deg(y[0]['measured_at_send'][:6]).round(2).tolist(),xyz=xyz[ids+[len(y)-1]].round(1).tolist(),first4=int(sum(ts<=4)),
           changes=[round(float(ts[j]),2)for j in ids],late=int(sum(age>=150)),p95_interval=round(float(np.percentile(np.diff(ts),95)*1000),1))
    if i<=7:
        z['j5']=j5(start,rows[-1]['mono_ns'])
        m=json.loads((d/'pika_motor_history.json').read_bytes())['rows']
        z['negative_ms']=round(sum((u[0]-v[0])*1.e-6 for u,v in zip(m[1:],m) if v[1]<0 and v[0]>=start),1)
        z['motor_range']=[round(x,2)for x in [min(r[2]for r in m),max(r[2]for r in m)]]
        z['raw_current_max']=max(abs(r[4])for r in m)
        z['release']=next((round((r[0]-start)*1.e-9,3)for r in m if k=='230829' and (r[0]-start)*1.e-9>37.52 and r[1]>=50),None)
        z['camera']={}
        for role in ('external','wrist'):
            g=[r for r in read(d/f'camera_timing_{role}.jsonl')if r['kind']=='frame'and start<=r['host_monotonic_ns']<=rows[-1]['mono_ns']]
            z['camera'][role]=[[r['device_frame_counter'],u['device_frame_counter'],round((u['host_monotonic_ns']-r['host_monotonic_ns'])*1e-6,2)]for r,u in zip(g,g[1:]) if u['device_frame_counter']-r['device_frame_counter']!=1]
        z['tracking']=np.percentile(np.linalg.norm(xyz-fk(np.array([r['sent'][:6]for r in y]))[0],axis=1)[ts>ts[-1]-5],[50,95]).round(2).tolist()
    out.append(z)
 return out
def diagnostics(folder):
 out=[]
 for k in KEYS[:7]:
    p,=folder.glob('20261221_'+k+'_*I2-*.jsonl')
    d=p.with_suffix('')
    a=read(p);y=[r for r in a if r.get('sent')];start=next(r['mono_ns']for r in a if r['event']=='start')
    t=[(r['mono_ns']-start)*1e-9 for r in y]
    m={u['stamp']:u for b in (d/'inputs.jsonl').open('rb')if b'"execute"'in b and (u:=json.loads(b))['mode_at_query']=='execute'}
    pred=[m[r['stamp']]for r in y];pl=[r['plan']for r in pred]
    image_age=[(r['predicted_ns']-r['stamp'])*1e-6 for r in pred]
    post=[(r['mono_ns']-u['predicted_ns'])*1e-6 for r,u in zip(y,pred)]
    row=dict(pred_ms=round(float(np.median(image_age)),2),post_ms=round(float(np.median(post)),2),
       query_motor_rows=[int(v)for v in np.percentile([r['sync_motor_rows']for r in pl],[0,50,100])])
    if k=='230829':
        base=cv2.imread(str(d/y[0]['images']['scene']))
        def panel(j):
            img=cv2.imread(str(d/y[j]['images']['scene']))
            return [round(t[j],3),[roi(base,img,rect,(225,0,412,243))for rect in [(290,102,40,46),(302,116,28,28),(307,87,50,60)]]]
        row['panel']=[panel(j)for j in [292,595,608,635,647,662,670,690,740]]
        row['reopen50']=round(next(u for u,r in zip(t,y) if u>37.52 and r['measured_at_send'][6]>=50),3)
        row['width50_on_image']=round(next((r['gripper_at_image']['stamp_ns']-start)*1e-9 for r in y if (r['stamp']-start)*1e-9>37.52 and r['gripper_at_image']['width_mm']>=50),3)
    if k=='231031':
        row['last_window']=len(list(m.values())[-1]['window'])
    if k in ('230058','231515'):
        xs=json.loads((d/'pika_motor_history.json').read_bytes())['rows']
        row['negative_excerpt']=[[round((r[0]-start)*1e-9,3),round(r[1],2),r[2],r[3],r[4],r[5]]for r in xs if r[1]<0]
    if k in ('231151','231306'):
        row['last5_parent']=sorted(set(r['pick4_parent_goal'] for u,r in zip(t,pl)if u>t[-1]-5))
        row['last5_mix']=np.percentile([r['sync_mix'] for u,r in zip(t,pl)if u>t[-1]-5],[0,50,100]).round(3).tolist()
    out.append(row)
 return out
def packet(folder):
 result=[]
 for k in ('230058','231515'):
    p,=folder.glob('20261221_'+k+'_*I2-*.jsonl')
    a=read(p);d=p.with_suffix('')
    start=next(r['mono_ns']for r in a if r['event']=='start')
    y=[r for r in a if r.get('sent')]
    db={u['stamp']:u for b in (d/'inputs.jsonl').open('rb') if b'"execute"' in b and (u:=json.loads(b))['mode_at_query']=='execute'}
    motor=json.loads((d/'pika_motor_history.json').read_bytes())['rows']
    trials=[]
    for j,r in enumerate(y):
        u=db[r['stamp']];plan=u['plan']
        lo=plan['state_feedback_ns'][0]['gripper_ns']-100000000
        group=[v for v in motor if v[0]>lo][:plan['sync_motor_rows']]
        if j==0 or lo<motor[0][0]or len(group)!=plan['sync_motor_rows']:continue
        q=dict(q=u['q'],feedback_ns=u['feedback_ns'],mode_at_query='execute',state_rows=plan['state_rows'],state_feedback_ns=plan['state_feedback_ns'],execution=start,previous_sent=y[j-1]['sent'],previous_stamp=y[j-1]['stamp'],gripper_feedback=r['gripper_at_image'])
        trials.append([len(json.dumps(q)),len(json.dumps(dict(q,sync_motor=group)))])
    result.append(dict(n=len(trials),typical=np.median(trials,axis=0).tolist(),max=np.max(trials,axis=0).tolist()))
 return result
if __name__=='__main__':
    logs,station,frames=map(Path,sys.argv[1:])
    print(json.dumps(run(logs,station)))
    print(json.dumps(extra(logs,station,frames)))
    print(json.dumps([{k:v for k,v in r.items() if k!='negative_excerpt'}for r in diagnostics(logs)]))
    print(json.dumps(packet(logs)))
