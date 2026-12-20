"""Read the retained passive CAN records. Does not open a CAN interface."""
from pathlib import Path
import numpy as np, json,struct,sys,hashlib,collections
from datetime import datetime,timezone,timedelta
s=Path(sys.argv[1]);d=s.parent.parent/'diagnostics/piper_passive_autoreconnect'
stamps=["20261220_231944","20261220_232051","20261220_232156","20261220_232315"]
def times(k):
    p,=(s.parent/'policy_runs').glob(k+'_*I2-*.jsonl')
    rows=[json.loads(r)for r in p.open('rb') if r.strip()]
    return next(t['mono_ns']for t in rows if t['event']=='start'),rows[-1]['mono_ns']
spans=list(map(times,stamps))
layout=struct.Struct('<QQIBBH8s')
def examine():
    seq=[]
    hashes={}
    for n in (781,782):
        path=d/('frames-%08d.bin'%n)
        b=path.read_bytes()
        hashes[str(n)]=hashlib.sha256(b).hexdigest()
        for w,t,c,dl,u,v,z in layout.iter_unpack(b[:len(b)//32*32]):
            if spans[0][0]-90*1.e9<=t<=spans[-1][1]+1.e9:
                if c in (0x2a1,0x2a5,0x2a6,0x2a7) or 0x251<=c<=0x256:
                    seq.append((w,t,c,z))
    assert seq[0][1]<spans[0][0] and seq[-1][1]>spans[-1][1]
    result=[]; baseline=None;fast=None
    for i,(a,b) in enumerate(spans):
        lo=spans[i-1][1] if i else a-90*1.e9
        sel=[r for r in seq if lo<=r[1]<a]
        t0=min(t for w,t,c,z in sel if c==0x2a1 and z[1]==5)
        offsets=[]
        for code in range(0x2a5,0x2a8):
            offsets.append(np.array([(t,*struct.unpack('>ii',z))for _,t,c,z in sel if c==code]))
        high=[np.array([(t,struct.unpack('>hHi',z)[2])for _,t,c,z in sel if c==code]) for code in range(0x251,0x257)]
        def pose(ms):
            return np.concatenate([j[np.argmin(abs(j[:,0]-(t0+ms*1.e6))),1:] for j in offsets])/1000.
        def stationary(frames):
            parts=[j[j[:,0]>=a-5.e8,1:]/1000. for j in frames]
            return np.concatenate([p.mean(0) for p in parts]),max(float(np.ptp(p,0).max())for p in parts)
        pos,spread=stationary(offsets);hi,hi_spread=stationary(high)
        if i==0:baseline=pos;fast=hi
        diff=pose(700)-pose(-10)
        result.append(dict(trial=i+1,delta_j1_deg=round(diff[0],3),max_absolute_j2_to_j6_deg=round(max(abs(diff[1:])),3),
            zero_deg_count_at95ms=int(sum(abs(pose(95))<.01)),
            max_start_delta_vs_first_deg=round(max(abs(pos-baseline)),4),
            start_spread_deg=round(spread,4),fast_max_start_delta_vs_first_deg=round(np.rad2deg(max(abs(hi-fast))),4),
            fast_start_spread_deg=round(np.rad2deg(hi_spread),4)))
    return dict(outcomes=result,hashes=hashes)
if __name__=='__main__':print(json.dumps(examine(),allow_nan=False))
