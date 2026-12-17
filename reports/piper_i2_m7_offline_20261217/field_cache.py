"""Archive-only replay inputs. Preserve every M6 dispatch offset, replan and jaw edge."""
from features import *
def cache_scene(k,f):
    r,st,a,h=get(f)
    n=len(a);assert n==ref6[k]['n']
    t=(np.asarray([v['send_started_ns']for v in a])-st['mono_ns'])*1e-9
    q,raw,sent,measured=[np.array([v[key] for v in a],float)for key in ['q','p','sent','measured_at_send']]
    plan=[v['plan']for v in h]
    start=np.array([i for i,v in enumerate(plan)if v['recomputed']])
    offs=np.array([v['offset']for v in plan])
    dt=np.diff([st['mono_ns']]+[v['mono_ns'] for v in a])*1e-9
    assert set(sent[:,6])<={5,30,55}
    assert all(v['policy_stage']=='M6'for v in plan)
    assert np.array_equal(sent[:,6],[v['pika_target_mm'] for v in a])
    assert np.array_equal(raw[:,6]==55,sent[:,6]==55)
    edges=np.flatnonzero((sent[:-1,6]==30)&(sent[1:,6]==55))+1
    release=int(edges[0]) if len(edges)else n
    frames=[];hist=[]
    for i in start:
        frames.append(rgbview(rgb(f,h[i])[[-8,-4,-1]]))
        hist.append(plan[i]['state_rows'])
    np.savez(D/f'field_{k+1}.npz',t=t,q=q,raw=raw,sent=sent,meas=measured,init=st['initial'],
        dt=dt,release=release,im=np.stack(frames),states=np.array(hist),starts=start,offset=offs,
        weight=[v['m5_weight']for v in plan])
    print(k+1,n,len(start),release,flush=True)
if __name__=='__main__':
    for k,f in enumerate(F):cache_scene(k,f)
