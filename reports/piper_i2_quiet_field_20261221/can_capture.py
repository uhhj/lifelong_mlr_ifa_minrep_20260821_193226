"""Decode private snapshots from existing passive CAN archives, without opening any bus."""
import numpy as np, json, base64, zlib, hashlib,sys,struct,io
from pathlib import Path
KEYS=["20261221_192801","20261221_193320","20261221_193412","20261221_193533","20261221_193634","20261221_193733","20261221_193858","20261221_193947","20261221_194057","20261221_194226","20261221_194449","20261221_194550","20261221_163302","20261221_164946"]
DT=np.dtype([('w','<u8'),('t','<u8'),('id','<u4'),('a','u1'),('n','u1'),('b','<u2'),('v','V8')])
def capture(folder,logs):
    x=json.loads((folder/'ready.json').read_bytes())
    assert x['receive_only'] and x['record_layout']=='<QQIBBH8s' and DT.itemsize==32
    times=[];src={};memo={}
    for k in KEYS:
        p,=logs.glob(k+'_*I2-*.jsonl')
        a=[json.loads(b)for b in p.open('rb') if b'"start"' in b or b'"end"'in b]
        start=next(v['mono_ns']for v in a if v['event']=='start')
        end=next(v['mono_ns']for v in a if v['event']=='end')
        times.append((start,end))
    for p in sorted(folder.glob('frames-*.bin')):
        if not p.stat().st_size:continue
        data=np.memmap(p,mode='r',dtype=DT,shape=(p.stat().st_size//32,))
        cuts=[]
        for i,(t,end)in enumerate(times,1):
            if int(data[-1]['t'])<t-200000000 or int(data[0]['t'])>end+400000000:continue
            ix=data['t'].searchsorted([t-200000000,end+400000000])
            obj=data[ix[0]:ix[1]]
            assert (np.diff(obj['t'].astype(np.int64))>=0).all()
            memo.setdefault(i,[]).append(obj.copy())
            cuts.append([i,*ix.tolist(),hashlib.sha256(obj.tobytes()).hexdigest()])
        if cuts:src[p.name]=cuts
    result=dict(times=times,bounds=src)
    for i,seq in memo.items():
        rows=np.concatenate(seq)
        ia=rows['id'];t,e=times[i-1]
        base=int((rows['w']-rows['t']).max())
        tm=(rows['w'].astype(np.int64)-base-t)//1000
        core=(rows['t']>=t)&(rows['t']<=e)
        v=dict(delay_quantiles_us=np.percentile((rows['t'].astype(np.int64)+base-rows['w'].astype(np.int64))/1000,[5,50,95,99,100]).tolist(),errors=int(np.count_nonzero((ia&0x20000000)[core])),counts={})
        for n in [0x2a1,0x2a5,0x2a6,0x2a7,0x155,0x156,0x157,0x255,0x265]:
            z=(ia==n)&(rows['n']==8)
            a=rows[z]['v'].tobytes()
            fmt='>ii'if n in [0x2a5,0x2a6,0x2a7,0x155,0x156,0x157]else ('>hhi'if n==0x255 else '8B')
            val=np.array(list(struct.iter_unpack(fmt,a)),dtype=np.int64)
            v['counts'][hex(n)]=int((z&core).sum())
            if len(val):v[hex(n)]=np.c_[tm[z],val].tolist()
        result[str(i)]=v
    return base64.b64encode(zlib.compress(json.dumps(result,separators=(',',':')).encode(),3)).decode()
if __name__=='__main__':print(capture(*map(Path,sys.argv[1:])))
