"""Offline C10 gripper target comparison on archived model outputs and measured feedback."""
import hashlib
import json
import sys
from pathlib import Path

RUNS=("185124","185250","185443")

def compare(project):
    work=project/"agilex_data_tools"
    station=work/"piper_test_console_pika_b1_full_v1"
    sys.path.insert(0,str(station))
    from i1_native_can import bounded_i1_target
    from bus import TargetGuardFault
    output={}
    for key in RUNS:
        path,=(work/"policy_runs").glob(f"20261210_{key}_*B3-Drawer-C10-20261210.jsonl")
        logs=[json.loads(l) for l in path.read_bytes().splitlines() if l.strip()]
        start=next(e for e in logs if e["event"]=="start")
        fault=next(e for e in logs if e["event"]=="target_guard_fault")
        events=[e for e in logs if e.get("mode")=="execute" and e.get("sent")]
        # Keep only the archived jaw feedback in the controller replay, eliminating joint guard contributions.
        six=start["initial"][:6]
        t0=start["mono_ns"]
        def seconds(e):return round((e["mono_ns"]-t0)*1e-9,4)
        def step(value,feedback,last,dt):
            return bounded_i1_target(six+[value],six+[feedback],six+[last],dt,b3_tracking=True)[6]
        def simulate(hybrid):
            last=start["initial"][6]
            prior=t0
            minimum=None
            transmitted=0
            for e in [*events,fault]:
                p=(e["prediction"] if e is fault else e["p"])[6]
                target=15. if hybrid and p<50. else p
                meas=e["measured_at_send"][6]
                try:
                    next_target=step(target,meas,last,(e["mono_ns"]-prior)*1e-9)
                except TargetGuardFault as error:
                    v,=error.violations
                    assert v["axis"]=="夹爪" and v["tracking_exceeded"]
                    if not hybrid:
                        assert e is fault and abs(v["gap"]-fault["axes"][0]["gap"])<1e-5
                    return dict(sent=transmitted,fault_s=seconds(e),previous=round(last,3),feedback=meas,min_command_mm=round(minimum,3) if minimum is not None else None)
                if not hybrid:
                    assert e is not fault and abs(e["sent"][6]-next_target)<1e-6
                last=next_target
                prior=e["mono_ns"]
                minimum=last if minimum is None else min(minimum,last)
                transmitted+=1
            return dict(sent=transmitted,fault_s=None,min_command_mm=round(minimum,3))
        changes=[]
        previous=False
        for i,e in enumerate(events):
            pred=e["p"][6]
            close=pred<50.
            if close!=previous:
                changes.append(dict(i=i,t=seconds(e),close=close,network=round(pred,3),feedback=e["measured_at_send"][6]))
            previous=close
        output[key]=dict(source_hash=hashlib.sha256(path.read_bytes()).hexdigest(),n=len(events),network_first_mm=round(events[0]["p"][6],3),initial_mm=start["initial"][6],
                         changes=changes,continuous=simulate(False),hybrid=simulate(True))
    return output

if __name__=="__main__":
    print(json.dumps(compare(Path(sys.argv[1]))))
