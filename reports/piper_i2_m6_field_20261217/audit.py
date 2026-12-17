import sys,json,hashlib,time
from pathlib import Path
sys.path.insert(0,sys.argv[2])
from inputs import *
N='I2-Drawer-J35-E03-M6-5-30-20261217'
F=[f for f in sorted(logs.glob('20261217_*'+N+'.jsonl')) if f.name[9:15] in '191634 191741 191910 192359 192500 192626 192759 192946 193053'.split()]
def load(f):
 r=rows(f); st=next(e for e in r if e['event']=='start')
 a=[e for e in r if e.get('mode')=='execute' and e['event']=='prediction']
 t=np.array([e['send_started_ns']-st['mono_ns']for e in a])*1e-9
 tm=time.strftime('%H:%M:%S',time.localtime((r[0]['wall_ns']+st['mono_ns']-r[0]['mono_ns'])*1e-9))
 q,p,y=[np.array([v[k]for v in a])for k in ('q','sent','p')]
 x=fk(q[:,:6])[0]
 return r,a,t,q,x,p,y,tm
def pic(f,e):
 return cv2.imread(str(f.with_suffix('')/e['images']['scene']))
def rr(z):return round(float(z),3)
def analyze(f):
 r,a,t,q,x,p,y,tm=load(f)
 w=q[:,6]
 c=np.array([m['gripper_at_image']['current_ma'] for m in a])
 stamp=np.array([m['gripper_at_image']['stamp_ns'] for m in a])
 st=next(e for e in r if e['event']=='start')['mono_ns']
 ti=(stamp-st)*1e-9
 s=np.array([e['i1_plan']['m6_stage'] for e in a])
 edges=np.flatnonzero(np.r_[1,np.diff(p[:,6])])
 e=r[-1]
 out=dict(time=tm,sha=hashlib.sha256(f.read_bytes()).hexdigest(),n=len(t),end=rr(t[-1]),budget=r[0]['policy']['duration'],stop='STOP' in e['detail'],reason='J5'if 'J5'in e['detail']else 'manual'if '现场结束执行'in e['detail']else 'timer')
 def first(cond,i,j):
    val=np.flatnonzero(cond[i:j-1]&cond[i+1:j]&(stamp[i+1:j]>stamp[i:j-1]))
    return int(i+val[0]) if len(val) else None
 j0=0
 out['reversals']=[]
 for i,j in zip(edges,np.r_[edges[1:],len(t)]):
    if p[i,6]==55 and i:
        width=float(np.median(w[i-2:i+1]))
        tx=(a[i]['pika_17_dispatch']['usb_written_ns']-st)*1e-9
        one=first((w>width+1)&(w<80),i,j)
        fifty=first((w>=50)&(w<80),i,j)
        row=[int(p[j0,6]),rr(t[j0]),rr(tx),rr(width),int(np.median(c[i-4:i])),rr(ti[one]-tx) if one else None,rr(ti[fifty]-tx)if fifty else None,rr(ti[fifty]) if fifty else None, int(sum(m['pika_write_sent']for m in a[i:j])),field(x[j0]),field(x[i])]
        if t[i]-t[j0]>.45:out['reversals'].append(row)
    j0=i
 out['switch']=[[rr(t[i]),int(p[i,6]),int(s[i])]for i in edges]
 out['stage']=[[int(n),rr(t[ids[0]]),rr(t[ids[-1]]),rr(len(ids)/30.)]for n in [5,6,7,8]if len(ids:=np.flatnonzero(s==n))]
 out['pull']=[field(x[np.argmin(abs(t-v))])for v in [0,1,4,6,8,12]]
 out['post']=[[rr(t[i]),int(s[i]),field(x[i]),field(fk(y[i,:6])[0]-x[i]),rr(np.rad2deg(q[i,4])),rr(np.rad2deg(p[i,4]))]for i in [np.argmin(abs(t-v)) for v in range(17,int(t[-1])+1)]+[len(t)-1]]
 out['invalid']=int(np.sum((w<0)|(w>90)))
 out['J5']=field([np.rad2deg(z[:,4]).max()for z in (q,p,y)])
 out['fault']=[k['axes']for k in r if k['event']=='target_guard_fault']
 return out
def demo():
 ans=[]
 for m in train:
    group=[m['start'],m['close'],m['release'],m['second'][0],m['second'][-1],m['push'],m['stop']-1]
    z=state[group,:6].astype(float)
    x=fk(z)[0]
    tr=fk(state[m['push']:m['stop'],:6].astype(float))[0]
    ans.append([*x.flatten(),tr[:,1].max(),tr[:,2].min(),tr[:,0].min(),tr[:,0].max(),(m['stop']-m['push'])/30.,(m['push']-m['second'][-1])/30.])
 return field(np.percentile(ans,[10,50,90],axis=0))

def rise(x,k,end):
 a=x[k:end,1]
 j=int(np.argmax(a-np.minimum.accumulate(a)))
 i=int(np.argmin(a[:j+1]))
 return [i+k,j+k,round(float(a[j]-a[i]),1)]
def moves():
 out=[]
 for i,f in enumerate(F):
    r,a,t,q,x,p,y,tm=load(f)
    js=np.array([v['i1_plan']['m6_stage']for v in a])
    seg=np.flatnonzero((t>16)&(js==7))
    dp=np.flatnonzero((t>10)&(p[:,6]==30))
    opens=np.flatnonzero((np.arange(len(t))>dp[0])&(p[:,6]==55)) if len(dp) else []
    z=dict(time=tm)
    if len(opens):
        k=opens[0]
        u,v,dy=rise(x,k,len(t))
        z.update(max_rise=[round(float(t[u]),2),round(float(t[v]),2),dy,field(x[u]),field(x[v])],lowest=field(x[k:,2].min()))
        if t[-1]>=23:
            l=np.searchsorted(t,23)
            z.update(after23=field(x[-1]-x[l]),rise23=rise(x,l,len(t))[2])
        ids=np.where((t>t[k])&(js==7))[0]
        if len(ids):
            pre=fk(y[ids,:6])[0]-x[ids]
            z.update(push_steps=len(ids),posY_pct=round(float(np.mean(pre[:,1]>0))*100,2),medY=field(np.median(pre[:,1])))
    v=np.argmax(y[:,4])
    z['peak']=[round(float(t[v]),2),field(np.rad2deg([q[v,4],p[v,4],y[v,4]]))]
    z['at4']=field(fk(p[np.argmin(abs(t-4)),:6])[0])
    z['postclose']=[[field(t[u]),int(js[u]),field(q[u,6])]for u in np.flatnonzero((p[:,6]==30)&(np.r_[55,p[:-1,6]]==55))]
    out.append(z)
 dist=[]
 for m in train:
    b=m['second'][-1];e=m['stop']
    x=fk(state[b:e,:6].astype(float))[0]
    i,j,d=rise(x,0,len(x))
    dist.append([d,*x[i],*x[j]])
 return dict(runs=out,reference=field(np.percentile(dist,[10,50,90],axis=0)))
def track(f):
 r,a,t,q,x,p,y,tm=load(f)
 def handle(im):
    # Black bottom rail, longest dark line through the handle's central span.
    b=cv2.cvtColor(im[:235,:640],cv2.COLOR_BGR2GRAY).astype(float)
    scores=[]
    for k in range(3,14):
        dx=np.arange(-12,13)
        c=np.arange(86,209)[:,None]
        u=np.round(293-.39*(c-116)+dx).astype(int)
        v=(c+np.rint(k*dx/50)).astype(int)
        dark=sum(b[v+j,u] for j in [-2,0,2])/3
        light=(b[v-9,u]+b[v+9,u])/2
        score=np.median(light-dark,axis=1)
        i=np.argmax(score)
        scores.append((round(float(score[i]),1),int(c[i,0])))
    return max(scores)
 out=[]
 for sec in [0,9,11,15,18,19,20,21,22,23,24,25,26,27,28,29,30]:
    j=int(np.argmin(abs(t-sec)))
    if t[j]-sec<-.25 and sec!=30:continue
    out.append([sec,*handle(pic(f,a[j]))])
 return out

# Visual labels from the synchronized views. 1-based chronological indices.
outcomes=['missed_handle','partial','near_closed_gap','approach_ended',
          'no_effective_push','partial_then_j5','empty_grasp','closed_at_handle','small_push']
def report():
    motions=moves()
    result=[]
    for k,f in enumerate(F):
        val=analyze(f)
        m=motions['runs'][k]
        metrics={l:val[l]for l in ('time','sha','n','end','budget','stop','reason','invalid','J5')}
        metrics.update(visual_outcome=outcomes[k],drawer_open=k not in (0,3),block_inside=k in (1,2,4,5,8),closed=False,
            xyz4=val['pull'][2],peak_command=m['peak'],events=val['switch'])
        if k==5:metrics['fault']=val['fault'][0][0]
        if metrics['block_inside']:
            d=next(z for z in val['reversals'] if z[0]==30)
            metrics.update(close_s=d[1],open_s=d[2],held_mm=d[3],current_ma=d[4],plus1_s=d[5],
                    to50_s=d[6],at50_s=d[7],writes55=d[8],place_xyz=d[10],rise=m['max_rise'])
            r,a,t,q,x,p,y,tm=load(f)
            mask=(np.array([z['i1_plan']['m6_stage']for z in a])==7)&(t>d[7])
            kx=np.flatnonzero(mask)
            metrics.update(stage7_start=rr(t[kx[0]]),stage7_positive_fraction=rr(np.mean(fk(y[mask,:6])[0][:,1]>x[mask,1])))
            if 'after23'in m:metrics.update(after23=m['after23'],rise23=m['rise23'])
            metrics['rail_px']={str(z):v for z,sc,v in track(f)if z in (0,11,23,30)}
        result.append(metrics)
    return dict(reference_50_rise_start_end_p10_median_p90=motions['reference'],runs=result)
if __name__=='__main__':
    output=report()
    Path('evidence.json').write_text(json.dumps(output,ensure_ascii=False,allow_nan=False)+'\n')
    print('done')
