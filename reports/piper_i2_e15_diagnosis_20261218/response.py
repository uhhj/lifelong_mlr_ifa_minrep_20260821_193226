"""Measure opening lag and label support. All thresholds here are audit-only."""
from archived import *
def lag(t,w,j,b,t0,valid=None):
    x=w[j:b]
    y=t[j:b]
    if not len(x):return {}
    ok=(y>=t0)
    if valid is not None:ok=ok&valid[j:b]
    def when(test):
        i=first_pair(y,ok&test)
        return rounded((y[i]-t0)/1e6)if i is not None else None
    return dict(one=when(x-x[0]>=1),two=when(x-x[0]>=2),five=when(x-x[0]>=5),
        fifty=when(x>=50),w0=rounded(x[0]),prior_delta=rounded(x[0]-w[j-4]),
        w6=rounded(x[min(6,len(x)-1)]),w15=rounded(x[min(15,len(x)-1)]))
def demos():
    sys.path.insert(0,str(JAW))
    from jaw import targets
    t=np.load(CACHE/'stamps_ns.npy')
    q=np.load(CACHE/'state.npy')[:,6]
    u=np.load(CACHE/'command.npy')[:,6]
    mask=np.load(CACHE/'gripper_valid.npy').astype(bool)
    gap=np.load(CACHE/'gap_after.npy').astype(bool)
    res={}
    for sp in ('train','val','test'):
        idx,states,op,near,ok,es=targets(sp)
        assert np.array_equal(q,states[:len(q),6])
        summary={};objects={'handle':[],'block':[]}
        for k,e,original in es:
            for h,tag in [(0,'handle'),(2,'block')]:
                c,j,b=e[h:h+3]
                true_open=original[h+1]
                l=lag(t,q,j,b,t[j],mask)
                l.update(closing_width=rounded(q[c]),pre_width=rounded(np.median(q[c-30:c])),
                    close_drop=rounded(q[c]-q[c-4]),command_at_close=rounded(u[c]),
                    command_at_open=rounded(u[j]),release_to_next=rounded((t[b]-t[j])/1e6),
                    onset_shift=int(true_open-j),start_to_half=rounded((t[true_open]-t[j])/1e6),
                    held_median=rounded(np.median(q[c+18:j])),near_release=rounded(np.median(q[j-8:j])),
                    release_gap=int(gap[j-4:min(j+18,b)].any()),release_masked=int((~mask[j-4:min(j+18,b)]).any()),
                    release_in_index=int(j in idx[k,-1]),close_in_index=int(c in idx[k,-1]),
                    pre_open=rounded(np.median(q[max(c+18,j-18):j])),
                    after_cmd=rounded(np.median(u[j+12:min(j+26,b)])),
                    after_width=rounded(np.median(q[j+12:min(j+26,b)])),
                    close_hold_cmd=rounded(np.median(u[c+18:j])),
                    fifth=rounded(u[b]),after_last=rounded(np.median(u[b:min(b+15,int(idx[k,-1].max())+1)])))
                objects[tag].append(l)
        for tag,vals in objects.items():
            detail={k:dist([v[k]for v in vals])for k in vals[0]}
            clean=[v for v in vals if not (v['release_masked']or v['release_gap'])]
            summary[tag]=dict(metrics=detail,usable=len(clean),clean_lag={k:dist([v[k]for v in clean])for k in ('one','two','five','fifty')},
                one_over_250=sum(v['one'] is not None and v['one']>250 for v in vals),
                onset_before_feedback=sum(v['prior_delta']<1 for v in vals),
                pre_below_56=sum(v['pre_width']<56 for v in vals),
                after_below_56=sum(v['after_width']<56 for v in vals))
        res[sp]=summary
    return res
def field():
    logs=list(map(Path,sys.argv[1:]))
    comp=read(CHAIN/'comparison.json')
    Z=np.load(CHAIN/'field_private.npz')
    out=[]
    for i,a,h in get_logs(logs):
        t=np.array([r['feedback_ns']['gripper_ns'] for r in a])
        stamps=np.array([r['stamp'] for r in a]);w=Z[f'q{i}'];g=Z[f'g{i}']
        assert all(r['gripper_at_image']['stamp_ns']==tt for r,tt in zip(a,t))
        send=np.array([r['send_started_ns'] for r in a])
        gap=np.array([np.diff(r['history']).max()for r in h])
        assert all(r['pika_write_sent']==bool(r['pika_17_dispatch']['usb_written_ns'])for r in a)
        assert all(r['pika_write_sent']for j,r in enumerate(a)if j>0 and g[j]!=g[j-1])
        j0=int(boundaries(g)[0])
        obj=dict(index=i,n=len(a),width_at_start=rounded(w[0]),timing_ms=dict(
          feedback_age=dist((stamps-t)/1e6),max_input_gap=dist(gap/1e6),
          view_skew=dist([abs(r['skew_ns'])/1e6 for r in h]),step=dist(np.diff(stamps)/1e6),
          stamp_to_send=dist((send-stamps)/1e6),history=dist([(r['stamp']-r['history'][0])/1e6 for r in h])),
          original_write_count=sum(r['pika_write_sent'] for r in a),refresh=sum(r['m5_open_event']=='refresh'for r in a),
          commands=int(len(boundaries(g))),pre_width=rounded(np.median(w[j0-30:j0])))
        out.append(obj)
        if i<3:continue
        motor=read(logs[i].with_suffix('')/'pika_motor_history.json')
        obj['motor_from_ms']=rounded((motor['rows'][0][0]-stamps[0])/1e6)
        for name,(c,j,b) in profile(boundaries(g)).items():
            usb=a[j]['pika_17_dispatch']
            assert usb['sent_mm']==55 and a[j]['m5_open_event']=='edge'
            start=usb['usb_written_ns']
            r=lag(t,w,j,b,start)
            r.update(c=int(c),j=int(j),b=int(b),start_to_write=rounded((start-stamps[j])/1e6),
                pre_width=rounded(np.median(w[c-30:c])),closing_width=rounded(w[c]),close_drop=rounded(w[c]-w[c-4]),
                held_median=rounded(np.median(w[c+18:j])),near_release=rounded(np.median(w[j-8:j])),
                pre_current=rounded(np.median([r['gripper_at_image']['current_ma'] for r in a[j-8:j]])),
                release_to_next=rounded((stamps[b]-stamps[j])/1e6),motor_covers=bool(motor['rows'][0][0]<=start),
                refresh=sum(r['m5_open_event']=='refresh'for r in a[j:b]),extra_writes=int(sum(r['pika_write_sent'] for r in a[j+1:b])))
            key='handle'if name=='handle'else 'cube'
            for mode in ['new','chain']:
                act=goals(comp[mode][i]);ix=np.flatnonzero(act[j:b]==55)
                after=ix[0]+j if len(ix)else b
                k=np.flatnonzero(act[after:b]!=55)
                n=int(k[0]+after) if len(k)else None
                r[mode]=dict(qualifies=comp[mode][i][key]['qualified'],first_open=int(after-j) if after<b else None,
                    reversed_at=int(n-j)if n else None,ms_from_usb=rounded((stamps[n]-start)/1e6)if n else None,
                    open_until_close_ms=rounded((stamps[n]-stamps[after])/1e6)if n else None,
                    delta_at_close=rounded(w[n]-w[j])if n else None,
                    target=int(act[n])if n else None)
            obj[name]=r
    return out
if __name__=='__main__':
    validate()
    dump('response.json',dict(demos=demos(),field=field()))
    print('done')
