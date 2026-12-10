"""Read the native CAN feedback stream and compare closure tracking around each field STOP."""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

RUNS = ("185124", "185250", "185443")


def extract(project):
    folder = project / "diagnostics/piper_passive_autoreconnect"
    fmt = struct.Struct(json.loads((folder/"ready.json").read_bytes())["record_layout"])
    assert fmt.format == "<QQIBBH8s"
    logs = project / "agilex_data_tools/policy_runs"
    output = {}
    for stamp in RUNS:
        file, = logs.glob(f"20261210_{stamp}_*B3*.jsonl")
        rows = [json.loads(l) for l in file.read_bytes().splitlines()]
        start = next(e["mono_ns"] for e in rows if e["event"]=="start")
        fault = next(e["mono_ns"] for e in rows if e["event"]=="target_guard_fault")
        a = [e for e in rows if e.get("sent") and e.get("mode")=="execute"]
        close40=next(e["mono_ns"] for e in a if e["sent"][6]<40)
        feedback, tx = [], []
        digest=hashlib.sha256()
        for path in sorted(folder.glob("frames-????????.bin")):
            n=path.stat().st_size//fmt.size
            if n==0: continue
            with path.open("rb") as f:
                first=fmt.unpack(f.read(fmt.size))[1]
                f.seek((n-1)*fmt.size)
                last=fmt.unpack(f.read(fmt.size))[1]
                if first>fault+2e9 or last<start-1e9:continue
                f.seek(0)
                for record in fmt.iter_unpack(f.read(n*fmt.size)):
                    _,ts,cid,flags,length,_,data=record
                    if not start-1e9<=ts<=fault+2e9 or cid not in (0x159,0x2A8) or length!=8: continue
                    value,eff,status,mode=struct.unpack(">ihBB",data)
                    item=(ts,value/1000,eff/1000,status,mode,flags)
                    digest.update(fmt.pack(*record))
                    (feedback if cid==0x2A8 else tx).append(item)
        assert feedback
        fb=np.asarray(feedback)
        def group(lo,hi):
            rr=fb[(fb[:,0]>=lo)&(fb[:,0]<=hi)]
            if not len(rr):return None
            return dict(n=len(rr),feedback_min_max=np.round([rr[:,1].min(),rr[:,1].max()],3).tolist(),torque_median_max_abs_nm=np.round(np.percentile(np.abs(rr[:,2]),[50,100]),3).tolist(),status=sorted(set(map(int,rr[:,3]))),mode=sorted(set(map(int,rr[:,4]))))
        tx_exec=[r for r in tx if start<=r[0]<=fault and (r[5]&4)!=0]
        tx_widths=[r[1] for r in tx_exec]
        expected=[round(r["sent"][6],3) for r in a]
        fields = dict(n=len(tx_exec),agree=(tx_widths==expected if tx_widths else None),flags_all=sorted(set(r[-1] for r in tx)),position_efforts=sorted(set(r[2] for r in tx_exec)),first=tx_widths[:3],last=tx_widths[-3:])
        output[stamp]=dict(raw_frame_digest=digest.hexdigest(),tx=fields,pre_start=group(start-1e9,start),approach=group(start,close40),closing=group(close40,fault),last_200ms=group(fault-.2e9,fault),after_100_500ms=group(fault+.1e9,fault+.5e9),after_1_2s=group(fault+1e9,fault+2e9))
    return output


if __name__=="__main__":
    print(json.dumps(extract(Path(sys.argv[1]))))
