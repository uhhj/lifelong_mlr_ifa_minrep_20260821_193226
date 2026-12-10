"""Replay the jaw branch with the actual control times, recording the effect of the target slew limit."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

def audit(project):
    work=project/"agilex_data_tools"
    station=work/"piper_test_console_pika_b1_full_v1"
    sys.path.insert(0,str(station))
    from i1_native_can import bounded_i1_target
    from bus import TargetGuardFault
    six=np.deg2rad([-18.6,60.3,-41.,37.6,70.,-36.3]).tolist()
    out={}
    for stamp in ("185124","185250","185443"):
        path,=(work/"policy_runs").glob("20261210_"+stamp+"_*B3*.jsonl")
        rows=[json.loads(l) for l in path.read_bytes().splitlines()]
        start=next(r for r in rows if r["event"]=="start")
        last_t=start["mono_ns"]
        last=six+[start["initial"][6]]
        count=0
        changed=0
        for e in rows:
            if e.get("mode")!="execute" or not e.get("sent"):continue
            now=e["mono_ns"]
            prev=last[-1]
            last=bounded_i1_target(six+[e["p"][6]],six+[e["measured_at_send"][6]],last,(now-last_t)*1e-9,b3_tracking=True)
            assert abs(last[-1]-e["sent"][6])<1e-6
            if abs(e["p"][6]-last[6])>.01:changed+=1
            last_t=now
            count+=1
        fault=next(e for e in rows if e["event"]=="target_guard_fault")
        try:
            bounded_i1_target(six+[fault["prediction"][6]],six+[fault["measured_at_send"][6]],last,(fault["mono_ns"]-last_t)*1e-9,b3_tracking=True)
        except TargetGuardFault as err:
            a,=err.violations
            assert abs(a["gap"]-fault["axes"][0]["gap"])<1e-6
        else:raise AssertionError("the archived final guard did not reproduce")
        out[stamp]=dict(reproduced=count,positions_differ_from_network_over_0_01mm=changed,stop_reproduced=True)
    return dict(bus_sha256=hashlib.sha256((station/"bus.py").read_bytes()).hexdigest(),runs=out)

if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1]))))
