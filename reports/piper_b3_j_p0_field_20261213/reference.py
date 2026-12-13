from archives import *
# Compare early measured movement and commanded labels at fixed cadence.
def inspect_demos():
    p,e=next(runs())
    s,t0,wall,t,saved,data,pl,q,m,r,f=events_data(p,e)
    ref=poses(m)[0]
    starts = np.array([z['start'] for z in marks])
    offsets = np.arange(0,48,8)
    loc = starts[:,None]+offsets[None,:]
    assert np.all(loc[:,-1]+8 < [z['stop'] for z in marks])
    pose=poses(state[starts])[0]
    dist = np.linalg.norm(pose-ref[0],axis=-1)
    side=((poses(command[loc+7])[0]-poses(state[loc])[0])@P)[:,:,1].mean(1)
    delta=((poses(state[starts+48])[0]-pose)@P)[:,1]
    close=((trained('close')-ref[93])@P)[:,1]
    delta8=((poses(state[loc+7])[0]-poses(state[loc])[0])@P)[:,:,1].mean(1)
    shift=side-delta8
    close_rel=(trained('close')-ref[93])@P
    short=np.minimum(48,np.array([z['close'] for z in marks])-starts)
    close_shift=((trained('close')-pose)@P)[:,1]
    def stats(ix):
        def count(a):
            return dict(q10_50_90=brief(np.percentile(a[ix],[10,50,90])),negative=int((a[ix]<0).sum()))
        return dict(n=int(len(ix)),start_range_mm=brief([min(dist[ix]),max(dist[ix])]),
                    side_label=count(side),side_feedback8=count(delta8),side_command_feedback_gap=count(shift),side_change_to_close=count(close_shift),side_measured=count(delta),side_close_ref=count(close),
                    min_frames_before_close=int(np.min(np.array([z['close'] for z in marks])[ix]-starts[ix])),
                    elapsed_s=brief(np.percentile((stamps[starts+48]-stamps[starts])[ix]*1e-9,[10,50,90])))
    return dict(all=stats(np.arange(50)),near10=stats(np.argsort(dist)[:10]),
                near20=stats(np.argsort(dist)[:20]))
def match_depth():
    runs4=list(runs())
    ref=poses(events_data(*runs4[0])[8])[0][93]
    def get(start,end):
        return (poses(state[start:end])[0]-ref)@P
    all_demos=[get(m['start'],m['close']+1) for m in marks]
    close_ref=np.stack([s[-1] for s in all_demos])
    measured=[(poses(events_data(p,e)[8])[0]-ref)@P for p,e in runs4]
    def take(x,d):
        i=np.argmin(abs(x[:,0]-d))
        return x[i] if abs(x[i,0]-d)<=4 else None
    by_depth={}
    for d in [140,110,80,60,40,20,0]:
        items=[take(u,d) for u in all_demos]
        values=np.array([z for z in items if z is not None])
        by_depth[d]=dict(n=len(values),ref=brief(np.percentile(values,[10,50,90],0)) if len(values) else [],
                         live=[brief(take(z,d)) if take(z,d) is not None else None for z in measured])
    # Use nearest depth in the approach segment.
    return dict(reference=brief(np.percentile(close_ref,[10,50,90],0)),depth=by_depth)
print(json.dumps(dict(stats=inspect_demos(),depth=match_depth())))
