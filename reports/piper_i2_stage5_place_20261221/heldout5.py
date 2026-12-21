"""Final post-selection evaluation, never invoked by fitting or ranking."""
from rank5 import *
def assess(b,u,x,cfgrow,v,y):
    ix=cfgrow
    e=b['ep'][ix[0]]
    h,o,k,intent,l,clear,r,end=b['landmarks'][e]
    p=x['pick']
    j=b['j'][ix]
    c=v[:,6];w=u['q'][:,6]
    a=np.flatnonzero((np.arange(len(j))>p)&(j<r)&(c==55))
    if not len(a):return dict(e=e,request=False)
    f=a[0]
    good=b['valid'][ix]
    region=(j>=j[f])&(j<clear)&good
    early=(j<r-4)&(j>=j[f])&good
    high=(j>=clear)&(j<min(clear+12,r))&good
    # The width response observed BEFORE the predicted opening is diagnostic, not a controller input.
    w_prev=w[(j>=intent-12)&(j<=intent-4)]
    w0=np.median(w_prev) if len(w_prev)else w[f]
    now=pose(u['q'][:,:6])
    dv=pose(v[:,:6])-now
    err=np.linalg.norm(now[f,:2]-x['goal'][f,:2])
    target=np.linalg.norm(now[f,:2]-b['reference'][e,:2])
    later=np.flatnonzero((np.arange(len(j))>=f)&(c==5))
    q=b['teacher'][ix,:3]
    climb=high&(q[:,2]>.4)
    enter=(j>=intent-22)&(j<intent-4)&good
    vpush=(j>=r)&(j<r+36)&good
    def mv(m,fn):return fn(dv[m,:3]) if m.any()else None
    return dict(e=e,request=True,grasp=int(j[p]-k),open_rel_l=int(j[f]-l),open_rel_intent=int(j[f]-intent),width=w[f],w0=w0,
         before_clear=bool(j[f]<clear),early=bool(j[f]<intent-9),by_label=bool(intent-9<=j[f]<=l),before_motion=bool(w[f]<w0+1.),
         no_reclose=bool(region.any()and np.all(c[region]==55)),reclose_count=int(np.sum(c[region]!=55)),
         preserved=bool(early.any()and np.all(c[early]==55)),up=float(np.mean(dv[high,2]))if high.any()else None,
         nz=int(np.sum(dv[region,2]>2)),interval=int(region.sum()),lift=bool(high.any()and np.mean(dv[high,2])>1.),
         moving_z=mv(climb,lambda a:np.mean(a[:,2])),late_motion=mv(enter,lambda a:np.mean(np.linalg.norm(a,axis=1))),
         waiting_motion=mv(region,lambda a:np.mean(np.linalg.norm(a,axis=1))),
         advance=mv(vpush,lambda a:np.mean(np.linalg.norm(a-q[vpush],axis=1))),
         after_push=int(j[later[0]]-r)if len(later)else None,
         dxy=err,to_human=target,goal_to_human=np.linalg.norm(x['goal'][f,:2]-b['reference'][e,:2]),
         extension_y=x['goal'][f,1],gap_class='more'if x['goal'][f,1]<get('center')['fit']['bias'][1] else 'less',
         is_valid=bool(good[f]))
def stats(rows):
    valid=[q for q in rows if q['request']]
    t=dict(n=len(rows),request=len(valid))
    for k in ('is_valid','before_clear','by_label','before_motion','early','no_reclose','preserved','nz','interval','lift'):
        t[k]=sum(y[k]for y in valid)
    for k in ('open_rel_intent','waiting_motion','up','dxy','to_human','goal_to_human','late_motion','advance','moving_z'):
        a=[v[k] for v in valid if v[k]!=None]
        t[k]=np.median(a) if a else None
    t['scheduled_push']=sum(v['after_push']!=None and abs(v['after_push'])<=12 for v in valid)
    t['near_after_open']=sum(v['after_push']!=None and v['after_push']< -4 for v in valid)
    return t
def main(sp):
    init();state();c=get('choice');n=restore()
    b=bank(sp);u=prefix(sp);x=prior_data(b,u)
    assert c['valid'][next(k for k in c['valid']if 'board'in k)]
    v=grade(c['tag'],c['step'],b,x,feature(x),probe_inputs(b,x))
    roll=measure(n,collect(sp,VALID,'air'),206)
    robust=severe(b,x,n)
    allr=[]
    for e,z,x,ix in variant(sp):
        p=composed(z,x,n,get('stability')['design'])
        assert np.array_equal(p['unsmoothed'][:x['pick']+1],z['p'][:x['pick']+1])
        assert np.array_equal(p['smoothed'][:np.flatnonzero(z['jointview'])[0]],z['p'][:np.flatnonzero(z['jointview'])[0]])
        allr.append({k:assess(b,z,x,ix,v1,n) for k,v1 in [('parent',z['p']),('new',p['smoothed']),('fifth',p['unsmoothed'])]})
    sums={k:stats([r[k] for r in allr])for k in allr[0]}
    for k in ['parent','new']:emit(k,sums[k])
    out('independent_'+sp,dict(choice=sha(D/'choice.json'),sp=sp,score=v,stress=robust,roll=roll,full=allr,summary=sums))
if __name__=='__main__':
    for sp in ['test','val']:main(sp)
    emit('DONE')
