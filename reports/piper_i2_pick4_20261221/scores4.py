"""Paired replay measures. Cutoffs here score results only. They are not part of inference."""
from examples4 import *
def measure(err):
    return dict(n=len(err),toward=int((err>0).sum()),gain=round(float(np.mean(err)),4))if len(err)else dict(n=0,toward=0,gain=0)
def timing(d,a,code):
    events=[]
    for j in phase_episodes(d['ep']):
        hold=code[j]==1
        m=np.flatnonzero(hold)
        if len(m):
            close=m[0]
            err=int(a['offset'][j[close]])
            ends=np.flatnonzero(~hold & (np.arange(len(j))>close))
            end=int(ends[0]) if len(ends)else len(j)
            n=int((np.diff(hold.astype(int))==1).sum())
            events.append(dict(close=err,duration=end-int(close),count=n,opening=int(a['offset'][j[end]])if end<len(j)else None))
        else:events.append(dict(close=None,duration=0,count=0,opening=None))
    offs=[e['close']for e in events if e['close']is not None]
    return dict(total=len(events),found=len(offs),on_time=sum(-5<=k<=8 for k in offs),
       mae=float(np.mean(np.abs(offs)))if offs else 120.,repeat=sum(e['count']>1 for e in events),
       early=sum(k< -5 for k in offs),premature=sum(e['count']>0 and e['duration']<20 for e in events),episodes=events)
def accuracy(d,a,out):
    x=d['x'];c=a['offset'];before=c<0;pk=a['relative_peak'];mask=a['clean']
    p=pose(out['axes']);y=p-x[:,:6];u=a['future']
    r=radius(x[:,:2]-a['goal'][:,:2])
    gain=r-radius(p[:,:2]-a['goal'][:,:2])
    l=mask&before&(pk>=0)&(x[:,2]>20)
    h=l&(r>=20)
    reach=mask&before&(pk<0)
    low=mask&before&(x[:,2]<20)&(pk>=0)
    lift=mask&(c>=14)&(c<26)
    c0=mask&(c>=1)&(c<10)
    def e(v):return round(float(np.mean(v)),4)
    return dict(pre=measure(gain[l]),far=measure(gain[h]),near=measure(gain[low]),
     enter_mm=e(radius(y[reach,:3]-u[reach,:3])),down_mm=e(radius(y[l,:3]-u[l,:3])),
     low_mm=e(radius(y[low,:3]-u[low,:3])),attitude=e(radius(y[l,3:]-u[l,3:])*.572957795),
     rise=int(sum(y[lift,2]>0)),rise_n=int(sum(lift)),rise_mm=e(radius(y[lift,:3]-u[lift,:3])),
     settle_mm=e(radius(y[c0,:3])),settle_n=int(c0.sum()),events=timing(d,a,out['code']),
     arm_cmd_p99_deg=float(np.percentile(np.max(abs(out['axes'][mask]-d['q'][mask]),axis=1)*180/np.pi,99)),
     arm_cmd_max_deg=float(np.max(abs(out['axes'][mask]-d['q'][mask]))*180/np.pi))
def offsets(m,d,a):
    # Deliberately different from the training sampler. Evaluate at 8 headings, 3 radii, and 2 heights.
    contact=[];wrong=[];move=[];up=[];ages=[];late=[];heights=[];held=[];wrist=[]
    for r in phase_episodes(d['ep']):
        i0=r[np.argmin(abs(a['offset'][r]))]
        i1=r[np.argmin(abs(a['offset'][r]-11))]
        seed=d['x'][i0]
        contact.append(seed)
        for dz in [-6.,38.]:
            for dist in (32.,54.,78.):
                for theta in np.arange(8)*.25*np.pi:
                    err=np.array([np.cos(theta),np.sin(theta)])*dist
                    p=seed.copy();p[:2]+=err;p[2]+=dz
                    for j in [17,23]:p[j:j+2]+=err[::-1]/(1.+max(0,dz)/140.)
                    p[35:43]=55.
                    p[25:35]*=.18
                    wrong.append(p);heights.append(dz);move.append(err)
                    ph=seed.copy()
                    for j in [17,23]:ph[j:j+2]+=err[::-1]
                    ph[35:43]=55.
                    wrist.append(ph)
                    for age in (.12,.65):
                        q=p.copy()
                        q[35:43]=30.+25.*np.clip(1.-(age-np.arange(7,-1,-1)/30.)/.35,0.,1.)
                        ages.append(age);late.append(q)
                    h=d['x'][i1].copy();h[35:43]=[36.,35.,34.1,34.,33.9,33.8,33.7,33.9]
                    held.append(h)
    v=np.stack(wrong);t=run_logits(m,v,np.zeros(len(v)))
    h=run_logits(m,np.stack(late),np.array(ages))
    g=run_logits(m,np.stack(held),np.full(len(held),.65))
    j=run_logits(m,np.stack(wrist),np.zeros(len(wrist)))
    err=np.stack(move);towards=radius(err)-radius(err+t[:,:2]);low=np.array(heights)<0
    return dict(n=len(v),wrong_close=int(sum(t[:,13]>0)),eye_only_wrong=int(sum(j[:,13]>0)),
       toward=int(sum(towards>0)),low_up=int(sum(t[low,2]>0)),low_n=sum(low),near_mean=float(towards.mean()),
       early_empty=int(sum(h[::2,14]>0)),empty_open=int(sum(h[1::2,14]>0)),loaded_open=int(sum(g[:,14]>0)))
def sweep(m,d,a):
    pred=infer(m,d)
    pre=accuracy(d,a,pred)
    offs=offsets(m,d,a)
    # Aperture normalization is a separate counterfactual, never applied to normal inference.
    x=d['x'].copy();take=(a['offset']<=0)&(a['relative_peak']>=-4)
    x[take,35:43]=55.
    dl=dict(d,x=x)
    events=timing(dl,a,infer(m,dl)['code'])
    return dict(natural=pre,offsets=offs,width55=events)
def score(v):
    p,o=v['natural'],v['offsets']
    def event(e):
        return (e['on_time']-.85*e['repeat']-.8*e['early']-e['premature']-.75*(e['total']-e['found']))/e['total']-.025*min(e['mae'],20)
    return round(float(21*event(p['events'])+13*event(v['width55'])+
        16*p['far']['toward']/max(p['far']['n'],1)+6*p['pre']['toward']/max(p['pre']['n'],1)+
        10*p['rise']/max(p['rise_n'],1)-.65*p['down_mm']-.3*p['enter_mm']-.65*p['low_mm']-.2*p['rise_mm']-.5*p['settle_mm']+
        (14*o['toward']-12*o['wrong_close']-8*o['eye_only_wrong']+10*o['empty_open']-16*o['early_empty']-19*o['loaded_open'])/o['n']+
        8*o['low_up']/o['low_n']),6)
def report_one(k,v):
    a,b,j=v['natural'],v['width55'],v['offsets'];t=a['events']
    return [k,score(v),[a['far']['toward'],a['far']['n'],a['pre']['toward'],a['pre']['n']],
        [a['down_mm'],a['enter_mm'],a['low_mm'],a['settle_mm'],a['rise_mm']],
        [z['close']for z in t['episodes']],[z['close']for z in b['episodes']],t['repeat'],t['premature'],
        [j[p]for p in ('wrong_close','eye_only_wrong','toward','low_up','early_empty','empty_open','loaded_open')]]
def judge(candidates,label='validation'):
    seed(8200,False)
    d,a=bank('val');res={}
    baseline=accuracy(d,a,dict(axes=d['base'],code=d['goal']))
    for name in candidates:
        for info in readj('trained_'+name)['weights']:
            k=info['name']
            assert info['digest']==sha(D/(k+'.pt'))
            m=restore(k);v=sweep(m,d,a);res[k]=dict(score=score(v),metrics=v,sha=info['digest'])
            log(report_one(k,v))
    winner=max(res,key=lambda k:res[k]['score'])
    save(label,dict(baseline=baseline,split='val',candidates=res,best=winner))
    log('winner',winner)
if __name__=='__main__':judge(sys.argv[1:])
