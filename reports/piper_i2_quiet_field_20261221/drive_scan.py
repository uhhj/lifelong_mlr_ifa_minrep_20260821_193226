"""Read-only confirmation of J5 driver state transitions around the two stops."""
from pathlib import Path
import json,sys,struct,hashlib
import numpy as np
def scan(folder,logs):
    out={}
    for case,key,piece in [(6,'20261221_193733',891),(9,'20261221_194057',892)]:
        f,=logs.glob(key+'_*I2-*.jsonl')
        rec=[json.loads(b)for b in f.open('rb') if b'"target_guard_fault"'in b or b'"end"'in b or b'"start"'in b]
        fault=next(t for t in rec if t['event']=='target_guard_fault')['mono_ns']
        src=folder/('frames-%08d.bin'%piece)
        data=np.memmap(src,np.dtype([('w','<u8'),('t','<u8'),('id','<u4'),('a','u1'),('n','u1'),('b','<u2'),('v','V8')]),mode='r')
        a,b=data['t'].searchsorted([fault-5000000000,fault+20000000000])
        w=data[a:b]
        off=int((w['w']-w['t']).max())
        seq=[];events=[];n=0;all_bad={}
        for frame in w[(w['id']>=0x261)&(w['id']<=0x266)]:
            val=frame['v'].tobytes()[5];q=hex(int(frame['id']))
            if val & 0xa4:all_bad[q]=1+all_bad.get(q,0)
            if q!='0x265':continue
            n+=1;t=(int(frame['w'])-off-fault)*1.e-9
            if not seq or seq[-1][1]!=hex(val):seq.append([round(t,6),hex(val)])
            if val==164:events.append(t)
        out[case]=dict(n=n,transitions=seq,seconds_covered=round(t,3),first_ms=round(events[0]*1000,3),last_s=round(events[-1],4),a4=len(events),others=all_bad,source=hashlib.sha256(w.tobytes()).hexdigest())
    return out
if __name__=='__main__':print(json.dumps(scan(*map(Path,sys.argv[1:]))))
