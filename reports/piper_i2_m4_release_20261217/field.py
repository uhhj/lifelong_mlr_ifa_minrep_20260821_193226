"""Replay the three actual traces through the old and new predictors and old send logic."""
from m4 import *
from i1_native_can import bounded_i1_target
from bus import TargetGuardFault
def run_field(k,net,params):
    f=next(logs.glob('20261217_'+k+'_*'+key+'.jsonl'))
    t,q,p,x,c,g,a,h=calc(f)
    pack=episode(k)
    ix=pack['ix']
    front=np.load(here/f'front{k}.npy')
    new=mix(pack,infer(net,pack),front,params)
    used=pack['used']
    assert np.array_equal(pack['pred'][used],p)
    info={}
    for name,obj in [('M3',baseline(pack)),('M4',new)]:
        closed=obj['closed'][used]
        arm=obj['joints'][used]
        edges=np.flatnonzero(np.diff(closed.astype(int),prepend=0))
        prev=a[0]['sent']
        sent=[prev[:6]]
        fault=None
        for i in range(1,len(t)):
            target=arm[i].tolist()+[5. if closed[i] else 55.]
            dt=(a[i]['mono_ns']-a[i-1]['mono_ns'])*1e-9
            try:
                prev=bounded_i1_target(target,a[i]['measured_at_send'],prev,dt,
                    b3_tracking=True,arm_only=True)+target[6:]
            except (ValueError,TargetGuardFault)as e:
                fault=[i,str(e)[:70]]
                break
            sent.append(prev[:6])
        sent=np.array(sent)
        real=np.array([v['sent'][:6]for v in a])
        if name=='M3':assert fault is None and np.max(abs(sent-real))<1e-6
        err=np.linalg.norm(fk(sent)[0]-fk(real[:len(sent)])[0],axis=1)
        segment=dict(changes=[[int(i),round(float(t[i]),4),int(5 if closed[i] else 55)]for i in edges],
            fault=fault,n_checked=len(sent)-1,send_xyz_diff_mm=round(float(max(err)),6),
            max_raw_diff_rad=float(np.max(abs(arm-p[:,:6]))))
        if k!=fieldkeys[1]:
            i=int(g[3])
            start=np.where((np.arange(len(t))>=i)&~closed)[0]
            first=int(start[0]) if start.size else None
            pairs=[(int(j),int(l))for j,l in zip([v for v in edges if v>i and not closed[v]], [v for v in edges if v>i and closed[v]]+[len(t)])]
            segment.update(closed_before=int(np.sum(closed[:i]!=(p[:i,6]==5))),
                first=first,pose_at_request=field(x[first])if first else None,
                open_steps=int(len(start)),recloses=int(closed[i+1:][~closed[i:-1]].sum()),
                longest_open_s=round(max([float(t[min(l,len(t)-1)]-t[j])for j,l in pairs]or[0.]),4),
                reference_delay_s=round(float(t[np.flatnonzero(q[g[2]:,6]>=40)[0]+g[2]]-t[g[2]]),4))
        else:
            segment.update(after_empty_closed=int(closed[128:].sum()),first_120_changes=int((closed[:120]!=(p[:120,6]==5)).sum()),
                post_at=[[int(i),round(float(v),4)]for i,v in zip(ix,obj['post'])if i>=120],
                xyz_at_128=field(x[128]),xyz_at_135=field(fk(arm[135])[0]),
                send135=field(fk(sent[135])[0]) if len(sent)>135 else None,
                closed_blocks_after_miss=int(sum(np.any(closed[i:i+8])for i in ix if i>=128)))
        info[name]=segment
    return info
if __name__=='__main__':
    pars=rd(here/'m4_selection.json')['params']
    net=load_head()
    out={k:run_field(k,net,pars)for k in fieldkeys}
    dump('field_m4.json',out)
    print('done')
