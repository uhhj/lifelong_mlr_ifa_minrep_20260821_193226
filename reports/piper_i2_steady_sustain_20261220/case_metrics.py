"""Compare original, staged, and revised decisions. Save aggregate handoff diagnostics only."""
from staged_replay import *
from datetime import datetime,timezone,timedelta
from archive_features import lines
def case(i,raw):
    b=archive(i);w=arr(raw[f'{i}_new_w']);w0=arr(b['a23'])
    q=arr(b['q'])
    p=pos(q[:,:6])
    s,_,_,n=read(D/'lock.json')['records'][i]
    f,=(WD/'policy_runs').glob(s+'_*I2-*.jsonl')
    lines0=lines(f);head=lines0[0]
    start=next(u for u in lines0 if u.get('event')=='start')
    t=(arr(b['send_ns'])-start['mono_ns'])/1.e9
    ref=(head['wall_ns']+(start['mono_ns']-head['mono_ns']))/1.e9
    wall=datetime.fromtimestamp(ref,timezone(timedelta(hours=8))).isoformat(timespec='milliseconds')
    a=slices(i)['near']
    z=np.flatnonzero(w==5)
    side={}
    if len(z):
        h=int(z[0])
        assert h>0
        steady=arr(raw[f'{i}_steady_projected'])[h]
        su=arr(raw[f'{i}_sustain_projected'])[h]
        absolute=pos(arr(b['meas'][h,:6]))+su
        last=pos(arr(b['previous'][h,:6]))
        side=dict(first=h,change=(su-steady).round(5),step=(absolute-last).round(5),
              displacement=float(np.linalg.norm(su-steady)),old=int(w0[h]),new=int(w[h]))
    u0=arr(b['recorded'][:,6])
    row=dict(index=i,wall=wall,n=n,window=s,near=a,total_mismatch=int(sum(w0!=w)),handover=side,
             first_stamp_s=round(float(t[0]),4),duration=round(float(t[-1]),5),executed=changes(u0),
             onset_actual=int(np.flatnonzero(u0==5)[0])if (u0==5).any()else None)
    # Private viewer only. No images, tensors or step-level payloads are published.
    data=np.c_[t,p,q[:,6],u0,w0,w,arr(raw[f'{i}_new_margin']),
            arr(raw[f'{i}_sustain_projected'])[:,1],arr(raw[f'{i}_refined_projected'])[:,1]]
    return row,np.round(data,4)
if __name__=='__main__':
    seed(cuda=False);audit()
    r=load(D/'final_fixed_private.pt')
    a,b=zip(*(case(i,r)for i in range(8)))
    save('case_notes.json',a)
    save('viewer_private.json',b)
    print('PASS',sum(x['n']for x in a))
