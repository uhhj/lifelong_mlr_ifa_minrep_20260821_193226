"""Independent audit on an archived passive CAN recording. No bus/socket operations."""
from pathlib import Path
import struct,hashlib,collections,json
def verify(folder,logs):
    data=(folder/'frames-00000814.bin').read_bytes()
    meta=json.loads((folder/'ready.json').read_bytes())
    assert meta['record_layout']=='<QQIBBH8s' and meta['receive_only']
    h=hashlib.sha256(data).hexdigest()
    assert h=='e85d9043b86bf698b862da4438465714f21d94710ae5932a53f3eac1ad2fd5eb'
    frames=list(struct.iter_unpack('<QQIBBH8s',data))
    out=[]
    for key,offset in [('20261221_144059',0),('20261221_144800',300),('20261221_144937',437)]:
        p,=logs.glob(key+'_*JointView900*.jsonl')
        rows=[json.loads(v)for v in p.open('rb')if v.strip()]
        sent=[j for j in rows if j.get('sent')]
        low=sent[offset]['mono_ns']
        high=sent[-1 if offset!=300 else 559]['mono_ns']
        assert frames[0][1]<low<high<frames[-1][1]
        a=[r for r in frames if low<=r[1]<=high]
        def calc(k):
            b=[r for r in a if r[2]==k]
            return dict(n=len(b),unique=len(set(r[-1]for r in b)),
                  max_gap_ms=round(max(((v[1]-u[1])*1e-6 for u,v in zip(b,b[1:])),default=0),3))
        out.append(dict(first=offset,elapsed=round((high-low)*1.e-9,3),
            joint={hex(k):calc(k) for k in [0x2a5,0x2a6,0x2a7]},
            sent={hex(k):calc(k) for k in [0x155,0x156,0x157]},can_errors=sum(bool(r[2]&0x20000000)for r in a),
            status=dict(collections.Counter(r[-1].hex()for r in a if r[2]==0x2a1))))
    return dict(sha=h,summary=out)
