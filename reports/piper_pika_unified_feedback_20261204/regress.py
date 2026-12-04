"""Drive the production packet consumer on archived frames and check release/stop indices and write permits."""
import importlib.util
import json,os,sys,tempfile
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
from accepted import Reader
root=Path(sys.argv[1]);cases=json.loads((root/"fixtures.json").read_bytes())
result={}
for name,c in cases.items():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);(p/"trial.json").write_text(json.dumps(dict(stage="recover",start_mm=c["start"])))
        os.environ.update(PIKA_BENCH_SIM="1",PIKA_BENCH_ROOT=tmp)
        spec=importlib.util.spec_from_file_location("monitor",root/"wire_guard.py")
        g=importlib.util.module_from_spec(spec);spec.loader.exec_module(g)
        g.log=lambda *a,**kw:None
        seen=[]; sink=[]
        t0=1_800_000_000_000_000_000
        clock=[t0]; g.guard.clock=lambda:clock[0]/1e9
        g.guard.write=lambda pkt:sink.append((clock[0],pkt.hex()))
        g.guard.record=lambda *a,**kw:None
        g.guard.start=c["start"];g.guard.goal=c["goal"];g.guard.mm=c["start"];g.guard.last_speed=0
        g.guard.enabled=True;g.guard.ready=True;g.guard.last_good=t0/1e9
        if name=="single":g.guard.mm=g.width(c["frames"][0][1]["motor"]["Position"])
        reader=Reader(p,lambda *a,**kw:None)
        reader.file=(p/"accepted.jsonl").open("rb")
        first_fault=None;hold_probe=[]
        for i,(ms,obj) in enumerate(c["frames"]):
            clock[0]=t0+round(ms*1e6)
            header=bytearray(64);header[8:11]=b"C\x03\x82"
            with patch("time.time_ns",return_value=clock[0]):
                g.packet(clock[0],bytes(header)+json.dumps(obj).encode()+b"\r\n")
                if g.guard.bad_since is not None:
                    hold_probe.append((p/"enabled_ready").exists())
                elif g.guard.fault is None:
                    import time
                    _,m,mm=reader.sample(time.monotonic()+.05)
                    seen.append(round(mm,3))
            if g.guard.fault:
                first_fault=(i,round(ms,3),g.guard.fault);break
        if name=="single":
            assert first_fault is None and seen==[59.421,59.618] and hold_probe==[False],(first_fault,seen,hold_probe)
        elif name=="double":
            assert first_fault==(2,round(c["frames"][2][0],3),"consecutive invalid motor reports") and len(sink)==1
            assert round(c["frames"][2][0]-c["frames"][1][0],3)==6.406
        else:
            exp=c["expected"]
            assert first_fault and first_fault[1:]==(exp["ms"],exp["reason"]),(name,first_fault,exp)
            assert len(sink)==1
        result[name]=dict(first_fault=first_fault,accepted_last=seen[-3:],permit_open_during_hold=any(hold_probe),
                          stop_writes=len(sink))
        if name=="single":
            # Probe the exact state visible to the serial write gate, without a device.
            result[name]["recovery_ms"]=round(c["frames"][2][0]-c["frames"][1][0],3)
        reader.file.close();g.file_lock.close();g.accepted_file.close()
print(json.dumps(result,indent=2))
