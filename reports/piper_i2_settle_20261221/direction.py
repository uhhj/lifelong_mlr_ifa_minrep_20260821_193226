"""Aggregate measurement review for the archived attempts. No images or histories exported."""
from fixed_eval import *
def rnd(x):return np.round(x,5).tolist()
def corrected(p,ref,idx,candidates):
    nearest=np.argmin(abs(p[idx,None,1]-ref[None,:,1]),1)
    gap=p[idx,0]-ref[nearest,0]
    roi={}
    for key,m in [('plus',gap>5.),('minus',gap< -5.)]:
        def score(x):
            after=x[idx,0]-ref[nearest,0]
            return int(sum(m&(abs(after)<abs(gap))))
        roi[key]=[int(sum(m))]+[score(y)for y in candidates]
    roi['mae']=rnd([np.mean(abs(u[idx,0]-ref[nearest,0])) for u in (p,*candidates)])
    return roi
def side(i,ref,pre='held_'):
    b=field(i);info=decisions(i,pre)
    p=pos(arr(b['q'][:,:6]));g=regions(i,b)
    c,t=g['closing'];temp=np.where((p[:c,1]>130)&(p[:c,1]<=170))[0]
    targets=[pos(arr(info['directions'][name]))for name in ['immediate','contact']]
    return dict(before=corrected(p,ref,temp,targets),during=corrected(p,ref,np.arange(c,t),targets))
def dispatch(i,b,info):
    span=regions(i,b)
    t=arr(b['send_ns']);g=arr(b['q'][:,6])
    results={}
    for key,cmd in info['directions'].items():
        code=arr(info['model']['code']if key=='contact' else b['code'])
        loop,failed=project_all(b,arr(cmd),WIDTH[code],True)
        p=positioned(loop)
        c,h=span['closing'];j=first(code==2,h,len(g))
        d=pos(arr(cmd))-pos(arr(b['q'][:,:6]))
        anchor=140 if i in (2,4) else h
        a=(t-t[anchor])*1.e-6
        change=[float(np.interp(100.,a,z)-z[anchor])for z in p.T]
        subset=slice(h,span['low'][1])
        q=dict(change100ms=rnd(change),zero=anchor,
             max_out=round(float(-np.min(d[subset,1])),4),
             open=j,open_at_obs=round(float(g[j]),3)if j else None,
             open_at_send=round(float(b['meas'][j,6]),3)if j else None,
             later=int((code[h:]==1).sum()),pending_issues=failed)
        if i<4:
            lost=span['loss'][0]
            q.update(relative_ms=round(float((t[j]-t[lost])*1.e-6),2)if j else None)
        results[key]=q
    return results
def projection():
    out=[]
    ref=pos(arr(field(4)['q'][:126,:6]))
    for i in range(5):
        info=decisions(i,'held_');b=field(i);g=regions(i,b)
        result=dict(i=i,events=dispatch(i,b,info),lateral=side(i,ref) if i<4 else None)
        out.append(result)
    save('held_direction.json',out)
    log('PASS')
if __name__=='__main__':seed(cuda=False);projection()
