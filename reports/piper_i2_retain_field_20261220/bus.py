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
                if c&0x20000000 or c in (0x2a1,0x2a5,0x2a6,0x2a7) or 0x261<=c<=0x266:
                    seq.append((w,t,c,z))
    assert seq[0][1]<spans[0][0] and seq[-1][1]>spans[-1][1]
    def frame(a,b):
        rows=[x for x in seq if a<=x[1]<b]
        status=[(w,t,z)for w,t,c,z in rows if c==0x2a1]
        err=[(w,t,z)for w,t,c,z in rows if c&0x20000000]
        joint=[];drives=[]
        for k in range(3):
            r=[(t,*struct.unpack('>ii',z))for w,t,c,z in rows if c==0x2a5+k]
            f=np.diff(r,axis=0)
            joint.append(dict(n=len(r),max_step_deg=(np.abs(f[:,1:]).max(0)*.001).round(4).tolist(),max_ms=round(float(f[:,0].max()/1.e6),4)))
        for k in range(6):
            drives.append(dict(collections.Counter(hex(z[5])for w,t,c,z in rows if c==0x261+k)))
        return dict(mode=dict(collections.Counter(z[:4].hex()for _,_,z in status)),errcode=dict(collections.Counter(z[-2:].hex()for _,_,z in status)),
             n=len(status),errors=len(err),joint=joint,drives=drives)
    chunks=[frame(u,v)for u,v in spans]
    before=[frame(spans[i-1][1] if i else a-90*1.e9,a)for i,(a,b)in enumerate(spans)]
    incidents=[]
    for j,(a,b)in enumerate(spans):
        f=spans[j-1][1] if j else a-90*1.e9
        st=[(w,t,z)for w,t,c,z in seq if f<=t<b and c==0x2a1]
        for i,(w,t,z)in enumerate(st):
            if z[1]==0 or (i and st[i-1][2][1]==z[1]):continue
            m=next((z0 for z0 in range(i+1,len(st))if st[z0][2][1]!=z[1]),len(st))
            incidents.append(dict(trial=j+1,when=datetime.fromtimestamp(w/1e9,timezone(timedelta(hours=8))).isoformat(timespec='milliseconds'),arm=hex(z[1]),
                start_offset_s=round((t-a)*1.e-9,4),n=m-i,duration_ms=round(((st[m][1]if m<len(st)else b)-t)*1e-6,4)))
    return dict(active=chunks,reset=before,events=incidents,hashes=hashes)
if __name__=='__main__':print(json.dumps(examine(),allow_nan=False))
