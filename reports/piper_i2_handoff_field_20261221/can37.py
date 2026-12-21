"""Cross-check using pre-existing passive CAN records, without bus operations."""
from pathlib import Path
import struct,hashlib,json,zlib,base64,collections
KEYS=["20261221_163302","20261221_164946"]
def extract(folder,logs):
    header=json.loads((folder/'ready.json').read_bytes())
    assert header['receive_only'] and header['record_layout']=='<QQIBBH8s'
    p=folder/'frames-00000846.bin'
    raw=p.read_bytes()
    overall=hashlib.sha256(raw).hexdigest()
    assert overall=='07594e736ad68d2ac26e573f5ee7928c807803712a6e1d09f48a0bf99b8328ba'
    cases=[]
    for key in KEYS:
        q,=logs.glob(key+'_*I2-*.jsonl')
        meta=[json.loads(row) for row in q.open('rb') if (b'"start"' in row or b'"end"' in row or b'"sent"'in row)]
        t0=next(s['mono_ns']for s in meta if s['event']=='start')
        t1=next(s['mono_ns']for s in meta if s['event']=='end')
        pairs=[]
        data=collections.defaultdict(list);counts=collections.Counter();status=collections.Counter();errors=0
        for w,t,cid,a,n,b,v in struct.iter_unpack(header['record_layout'],raw):
            if t<t0 or t>t1: continue
            errors+=int(bool(cid&0x20000000))
            counts[hex(cid)]+=1
            if cid==0x2a1:status[v.hex()]+=1
            if n!=8:continue
            if cid==0x2a5:pairs.append((w,t))
            if 0x2a2<=cid<=0x2a7 or 0x155<=cid<=0x157:
                data[hex(cid)].append([int((t-t0)//1000),*struct.unpack('>ii',v)])
            if 0x251<=cid<=0x256:
                data[hex(cid)].append([int((t-t0)//1000),*struct.unpack('>hhi',v)])
        assert len(data['0x2a5'])==counts['0x2a5']>4900
        base=max(w-t for w,t in pairs)
        cases.append(dict(digest=overall,start=t0,stop=t1,n=counts,errors=errors,status=status,data=data,wall_2a5_us=[int((w-base-t0)//1000)for w,t in pairs]))
    return base64.b64encode(zlib.compress(json.dumps(cases,separators=(',',':')).encode())).decode()
