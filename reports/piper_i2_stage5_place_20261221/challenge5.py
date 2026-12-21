"""Ablations and conditional drift/release tests. No training or updates.
Movement uses an intentionally simple actuator model. No object, contacts or new image generation."""
from plant5 import *
from observed5 import HASH
def curves():
    result=[]
    for g in ['M6','M7']:
        for p in sorted(LOGS.glob('202612*_I2-Drawer-J35-E03-'+g+'-5-30-*.jsonl')):
            y=[r for b in p.open('rb')if b'"sent"'in b and (r:=json.loads(b)).get('sent')]
            for j in range(1,len(y)):
                if (y[j-1]['sent'][6],y[j]['sent'][6])!=(30,55):continue
                w=y[j]['measured_at_send'][6]
                if not 32<=w<=42:continue
                t=y[j].get('pika_17_dispatch',{}).get('usb_written_ns')
                if not t:continue
                end=next((i for i in range(j+1,len(y))if y[i]['sent'][6]!=55),len(y))
                u=np.asarray([((r['measured_at_send_ns']['gripper_ns']-t)*1.e-9,r['measured_at_send'][6])for r in y[j:end]])
                assert np.all(np.diff(u[:,0])>=0.)
                u=u[np.r_[np.diff(u[:,0])>0,True]]
                reached=np.flatnonzero(u[:,1]>=50.)
                assert len(reached)
                result.append(dict(name=g+'_'+str(len(result)),duration=u[reached[0],0],source=sha(p),series=(u[:,0],u[:,1]),
                      reference=sha(p)==HASH[2],edge=j))
    assert len(result)==10 and sum(s['reference']for s in result)==1
    return result
def group(rows,index):
    return {str(t):summary([r for r in rows if index(r)==t])for t in sorted(set(index(r)for r in rows))}
def detail(samples,data,fail):
    rows=[]
    for j,(s,z)in enumerate(zip(samples,data)):
        a=analyze(s,z,fail.get(j))
        a.update(servo=s['servo'],lag=s['lag'],base=s['v']['t'][s['start']])
        act=z[:,7]
        pick=np.flatnonzero(act==1)
        if len(pick):
            k=pick[0]
            q=np.flatnonzero((np.arange(len(z))>=k)&(z[:,6]>=50))
            if len(q):
                a['clear_s']=a['base']+q[0]*s['dt']
                a['up_s']=a['clear_s']+16*s['dt']
                a['up_budget']=a['up_s']<=30.
                a['xy_clear']=np.linalg.norm(z[q[0],:2]-s['x']['goal'][0,:2])
                a['z_clear']=z[q[0],2]-s['x']['goal'][0,2]
                a['up_first']=z[q[0],2]-z[k,2]
            lh=np.flatnonzero((np.arange(len(z))>k)&(act!=1))
            a['other_s']=None if not len(lh)else a['base']+lh[0]*s['dt']
        rows.append(a)
    return dict(rows=rows,total=summary(rows),per_episode=group(rows,lambda r:r['e']),
                per_servo=group(rows,lambda r:r['servo']),due=sum(r.get('up_budget',False)and(r.get('up')or 0)>7. for r in rows))
def rollout():
    init();state()
    src=curves()
    net=restore()
    rows=[]
    for k in src:rows.append({a:v for a,v in k.items() if a!='series'})
    powers=[(.30,2),(.46,1),(.63,1)]
    variants=[(s['name'],a,b,s['series'])for s in src for a,b in powers]
    variants+=[('stuck',a,b,None)for a,b in powers]
    result={}
    for offset in ('terminal','air','blend','lift'):
        samples=collect('field',variants,offset)
        y,fail=integrate(net,samples,260)
        subsets={}
        for label,f in [('donor',lambda s:s['name']!='stuck'),('stuck',lambda s:s['name']=='stuck')]:
            a=[j for j,s in enumerate(samples)if f(s)]
            sub=detail([samples[j]for j in a],y[a],{r:fail[j] for r,j in enumerate(a)if j in fail})
            subsets[label]=sub
            v=sub['total']
            emit(offset,label,[int(v.get(k,0))for k in ['n','opened','centered','fault','drift','raised','reclose']],sub['due'],
                [round(float(v[k][1]),2) if k in v else None for k in ['xy','z','at','wait_xy','up']])
        result[offset]=subsets
        solo=next(s['name']for s in src if s['reference'])
        one=[j for j,s in enumerate(samples)if s['name']==solo and s['servo']==.46]
        np.savez(D/f'illustration_{offset}.npz',hypothesis=y[one],initial=[samples[j]['start']for j in one])
    out('sensitivity',dict(frozen=sha(D/'choice.json'),curves=rows,scenarios=result))
    emit('DONE')
if __name__=='__main__':rollout()
