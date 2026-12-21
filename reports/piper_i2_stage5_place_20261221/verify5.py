"""End-state checks for the sealed adapter. All statistics are offline."""
from final5 import *
from replay5 import compare
from heldout5 import assess as score,stats as compute
from challenge5 import detail,curves,collect,integrate
from rank5 import VALID
from transport5 import sent_rows
def equipment():
    v=get('sealed')
    assert v['package']==sha(D/(KEY+'.pt'))
    assert all(sha(D/k)==x for k,x in v['source'].items())
    return v
def test(subset,net,compose=final_output):
    b=bank(subset);rows=[]
    for e,u,x,ix in variant(subset):
        v=compose(u,x,net)
        p=v['smoothed']
        assert np.array_equal(p[:x['pick']+1,6],u['p'][:x['pick']+1,6])
        start=int(np.flatnonzero(u['jointview'])[0])
        assert np.array_equal(p[:start],u['p'][:start])
        cur=score(b,u,x,ix,p,net)
        old=score(b,u,x,ix,u['p'],net)
        q=pose(u['q'][:,:6]);j=b['j'][ix]
        if cur['request']:
            h,o,k,intent,l,clear,r,end=b['landmarks'][e]
            f=np.flatnonzero((j>k)&(np.arange(len(j))>x['pick'])&(p[:,6]==55))[0]
            z=np.flatnonzero((j>=j[f])&(j<clear)&b['valid'][ix])
            d=pose(p[z,:6])-q[z]
            w=u['q'][z,6]
            a=np.flatnonzero((j>=clear)&(p[:,6]==5))
            first=int(a[0])if len(a)else None
            cur.update(wait_peak_up=np.max(d[:,2])if len(z)else None,wait_peak_xy=np.max(np.linalg.norm(d[:,:2],axis=1))if len(z)else None,
                      wait_peak_down=np.min(d[:,2])if len(z)else None,
                      early_evidence=[[int(j[k]-clear),float(w[a1]),float(d[a1,2])]for a1,k in enumerate(z)if d[a1,2]>2.],
                      push_width=u['q'][first,6]if first!=None else None,
                      push_height=q[first,2]-q[np.argmin(abs(j-clear)),2]if first!=None else None)
        rows.append(dict(e=e,parent=old,new=cur))
    stats={v:compute([w[v]for w in rows])for v in ['parent','new']}
    before=get('independent_'+subset)['full']
    assert all(v['new']['open_rel_l']==prev['new']['open_rel_l']and v['new']['after_push']==prev['new']['after_push']for v,prev in zip(rows,before))
    emit(subset,stats['new'])
    return dict(rows=rows,stats=stats)
def visual(net,compose=final_output):
    b=cached(2);x=field_data(b);v=compose(b,x,net)
    idx=v['ix'];p=v['smoothed'];t=b['t']
    edge=next(j for j in idx if p[j,6]==55)
    leave=next(j for j,k in zip(idx,v['probs'])if j>=edge and np.argmax(k)==2)
    clear=next(j for j in idx if j>=edge and b['q'][j,6]>=50.)
    stop=next(j for j in idx if j>=edge and p[j,6]!=55.)
    z=pose(p[:,:6])[:,2]-pose(b['q'][:,:6])[:,2]
    ref=pose(b['p'][:,:6])[:,2]-pose(b['q'][:,:6])[:,2]
    def rise(a):
        return next((k for k in range(edge,stop) if np.all(a[k:k+3]>2)),None)
    r=rise(z)
    rows,folder=sent_rows(2)
    photos={k:sha(folder/rows[k]['images']['scene'])for k in [489,493,496,499,503,510]}
    return dict(source=photos,request=edge,clear=clear,leave=leave,stop=stop,observed_release_by=499,up3=r,old_up3=rise(ref),
       since_request=[t[k]-t[edge] for k in (clear,leave,r,stop)],since_image=t[leave]-t[499],start_mm=b['q'][edge,6],
       leave_mm=b['q'][leave,6],before_clear_up=np.max(z[edge:clear]),before_clear_down=np.min(z[edge:clear]),
       after_clear=np.mean(z[clear:clear+15]),pre_3d_rms=np.sqrt(np.mean(np.sum((pose(p[edge:clear,:6])[:,:3]-pose(b['q'][edge:clear,:6])[:,:3])**2,axis=1))),
       observed_width_at_499=b['q'][499,6],secs_499=t[499],secs_start=t[edge],secs_leave=t[leave],secs_up3=t[r])
def recordings(compose=final_output,agent=Final,tag='end',label='sealed'):
    init();m=restore();pack=equipment()
    sup={}
    for sp in ['val','test']:sup[sp]=test(sp,m,compose)
    out(tag+'_hold',sup)
    fields=[compare(i,m,(compose,agent),label)for i in range(3)]
    for j,r in enumerate(fields):
        assert r['step_hist']['stream']<1e-5 and r['step_hist']['jaws_equal']and not r['jaw']['mismatched']
        assert r['changes']['proposed']['events']==get('replay')['records'][j]['changes']['proposed']['events']
    v=visual(m,compose)
    out(tag+'_field',dict(sha=pack['package'],records=fields,visual=v));emit('visual',v['request'],v['clear'],v['leave'],v['up3'])
def projection(combine_fn=None,tag='end',base='final'):
    init();m=restore();pack=equipment();src=curves()
    powers=[(.30,2),(.46,1),(.63,1)]
    settings=[(s['name'],a,b,s['series'])for s in src for a,b in powers]+[('stuck',a,b,None)for a,b in powers]
    mat=get('history_val')['best']['spec']['coef']
    def response(m,h,*x):return motion(m,h,mat,*x)
    def fit(samples,steps):return integrate(m,samples,steps,estimator=response,filter_instance=Joint(get('joint_val')['val']['spec']),combine_fn=combine_fn)
    ret={}
    for off in ['terminal','air','blend','lift']:
        samples=collect('field',settings,off);data,fault=fit(samples,270)
        subsets={}
        for lab,hold in [('donor',False),('stuck',True)]:
            take=[j for j,s in enumerate(samples)if (s['name']=='stuck')==hold]
            v=detail([samples[j]for j in take],data[take],{h:fault[j]for h,j in enumerate(take)if j in fault})
            subsets[lab]=v
            z=v['total']
            emit(off,lab,[int(z[k])for k in ['n','fault','opened','centered','raised','drift','reclose']],v['due'],
             [round(float(z[k][1]),3)if k in z else None for k in ['xy','z','at','wait_xy','up']])
        solo=next(s['name']for s in src if s['reference'])
        show=[j for j,s in enumerate(samples)if s['name']==solo and s['servo']==.46]
        np.savez(D/f'{base}_illustration_{off}.npz',proxy=data[show],initial=[samples[j]['start']for j in show])
        ret[off]=subsets
    metrics={}
    for sp in ['val','test']:
        samples=collect(sp,VALID,'air')
        y,f=fit(samples,206);metrics[sp]=detail(samples,y,f)
    out(tag+'_sim',dict(sha=pack['package'],curves=[{k:v for k,v in d.items()if k!='series'}for d in src],scenarios=ret,independent=metrics))
    emit('DONE')
if __name__=='__main__':
    recordings()
    projection()
