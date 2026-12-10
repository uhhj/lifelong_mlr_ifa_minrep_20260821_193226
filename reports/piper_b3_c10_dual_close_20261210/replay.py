"""Compare two proposed jaw mappings with the original controller using archived B3 C10 data."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

REFERENCE = "20261209_203552_2572636"
RUNS = ("185124", "185250", "185443")
MODES = ("continuous", "threshold", "threshold_and_feedback")

def mapped(mode, prediction, feedback):
    override = mode != "continuous" and prediction < 50.0
    if mode == "threshold_and_feedback":
        override = override and prediction < feedback
    return override, 15.0 if override else prediction

def run(project):
    work = project / "agilex_data_tools"
    sys.path.insert(0, str(work / "piper_test_console_pika_b1_full_v1"))
    from bus import TargetGuardFault
    from i1_native_can import bounded_i1_target
    from i1_eef_ik import fk
    train = project / "offline_diagnostics/b3_drawer_state4_20261209"
    episodes = json.loads((train/"cache/metadata.json").read_bytes())["episodes"]
    ep = next(e for e in episodes if e["episode_id"] == REFERENCE)
    audit = json.loads((train/"audit/episode_audit.json").read_bytes())
    row = next(e for e in audit if e["episode"] == REFERENCE)["visual_phase_rows"]["closing"]
    obs = np.load(train/"cache/state.npy",mmap_mode="r")
    ref = fk(obs[ep["start"] + row - ep["source_rows_inclusive"][0], :6].astype(float))[0]
    results = {}
    for key in RUNS:
        path, = (work/"policy_runs").glob(f"20261210_{key}_*B3-Drawer-C10-20261210.jsonl")
        records = [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]
        start = next(e for e in records if e["event"] == "start")
        fault = next(e for e in records if e["event"] == "target_guard_fault")
        sent = [e for e in records if e.get("mode") == "execute" and e.get("sent")]
        six = start["initial"][:6]
        t0 = start["mono_ns"]
        def seconds(e):
            return round((e["mono_ns"]-t0)*1e-9,5)
        xyz = fk(np.array([e["measured_at_send"][:6] for e in sent],dtype=float))[0]
        distance = np.linalg.norm(xyz-ref,axis=1)
        nearest = int(np.argmin(distance))
        def point(i):
            e=sent[i]
            return dict(i=i,t=seconds(e),pred=round(e["p"][6],5),feedback=e["measured_at_send"][6],
                        dist_to_demo_mm=round(float(distance[i]),3),
                        time_minus_nearest_s=round((e["mono_ns"]-sent[nearest]["mono_ns"])*1e-9,5))
        trial=dict(n=len(sent),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),first=point(0),nearest=point(nearest),rules={})
        for mode in MODES:
            flags=[mapped(mode,e["p"][6],e["measured_at_send"][6])[0] for e in sent]
            begins=[i for i,flag in enumerate(flags) if flag and (i==0 or not flags[i-1])]
            exits=[i for i in range(1,len(flags)) if not flags[i] and flags[i-1]]
            info=dict(first_15=point(begins[0]) if begins else None,at_nearest_15=flags[nearest],
                      n_15_before_nearest=sum(flags[:nearest]),n_15=sum(flags),reopen_count=len(exits),
                      starts=[point(i) for i in begins],ends=[point(i) for i in exits],
                      final_unbroken_start=point(begins[-1]) if flags[-1] else None)
            last=start["initial"][6];prev_time=t0;commands=[]
            for i,e in enumerate([*sent,fault]):
                pred=(e["prediction"] if e is fault else e["p"])[6]
                fb=e["measured_at_send"][6]
                _,target=mapped(mode,pred,fb)
                try:
                    new=bounded_i1_target(six+[target],six+[fb],six+[last],(e["mono_ns"]-prev_time)*1e-9,b3_tracking=True)[6]
                except TargetGuardFault as err:
                    violation,=err.violations
                    assert violation["tracking_exceeded"] and violation["axis"]=="夹爪"
                    if mode=="continuous":
                        assert e is fault and abs(violation["gap"]-fault["axes"][0]["gap"])<1e-6
                    info["stop"]=dict(t=seconds(e),i=i,previous=round(last,5),feedback=fb,
                                      gap=round(violation["gap"],5))
                    break
                if mode=="continuous":assert i<len(sent) and abs(e["sent"][6]-new)<1e-6
                commands.append(new)
                last=new;prev_time=e["mono_ns"]
            else:
                info["stop"]=None
            info["sent_count"]=len(commands)
            info["min_sent_mm"]=round(min(commands),5) if commands else None
            info["at_nearest_sent_mm"]=round(commands[nearest],5) if nearest<len(commands) else None
            info["first_15_sent_mm"]=round(commands[begins[0]],5) if begins and begins[0]<len(commands) else None
            info["sent_15_entries"]=sum(i<len(commands) for i in begins)
            trial["rules"][mode]=info
        def decisions(pred,fb):
            return (mapped("threshold",pred,fb)[0],mapped("threshold_and_feedback",pred,fb)[0])
        trial["different_branches_sent_frames"]=sum(a!=b for a,b in [decisions(e["p"][6],e["measured_at_send"][6]) for e in sent])
        results[key]=trial
    assert sum(v["n"] for v in results.values())==448
    return results

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]))))
