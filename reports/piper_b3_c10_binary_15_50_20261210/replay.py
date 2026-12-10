"""Compare a 15/50 mm jaw with continuous opening on archived B3 C10 recordings."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

REFERENCE = "20261209_203552_2572636"
RUNS = ("185124", "185250", "185443")
MODES = ("recorded_continuous", "continuous_open", "binary_15_50")

def target_for(mode, prediction, close):
    if mode=="recorded_continuous":
        return prediction
    if close:
        return 15.
    return 50. if mode=="binary_15_50" else prediction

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
        flags=[e["p"][6]<50. and e["p"][6]<e["measured_at_send"][6] for e in sent]
        entries=[i for i,flag in enumerate(flags) if flag and (i==0 or not flags[i-1])]
        exits=[i for i in range(1,len(flags)) if not flags[i] and flags[i-1]]
        first=entries[0]
        landmarks={"start":0,"nearest":nearest,"first_close":first}
        if first>0:landmarks["before_first_close"]=first-1
        if first+1<len(sent):landmarks["after_first_close"]=first+1
        trial=dict(n=len(sent),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),initial_mm=start["initial"][6],
                   landmarks={name:dict(**point(i),close=flags[i]) for name,i in landmarks.items()},
                   close_frames_before_nearest=sum(flags[:nearest]),entries=[point(i) for i in entries],
                   exits=[point(i) for i in exits],modes={})
        for mode in MODES:
            last=start["initial"][6];last_ns=t0
            commands=[];stop=None
            for i,e in enumerate([*sent,fault]):
                pred=(e["prediction"] if e is fault else e["p"])[6]
                feedback=e["measured_at_send"][6]
                close=pred<50. and pred<feedback
                target=target_for(mode,pred,close)
                try:
                    command=bounded_i1_target(six+[target],six+[feedback],six+[last],(e["mono_ns"]-last_ns)*1e-9,b3_tracking=True)[6]
                except TargetGuardFault as err:
                    v,=err.violations
                    assert v["axis"]=="夹爪" and v["tracking_exceeded"]
                    stop=dict(t=seconds(e),i=i,last_command_mm=round(last,5),feedback_mm=feedback,gap_mm=round(v["gap"],5))
                    if mode=="recorded_continuous":
                        assert e is fault and abs(v["gap"]-fault["axes"][0]["gap"])<1e-6
                    break
                if mode=="recorded_continuous":
                    assert i<len(sent) and abs(command-e["sent"][6])<1e-6
                commands.append(command)
                last=command;last_ns=e["mono_ns"]
            first_open_50=next((i for i,cmd in enumerate(commands[:first]) if abs(cmd-50.)<1e-6),None)
            trial["modes"][mode]=dict(n_sent=len(commands),stop=stop,min_sent_mm=round(min(commands),5),
                first_at_50_before_close_s=seconds(sent[first_open_50]) if first_open_50 is not None else None,
                first_close_sent=first<len(commands),
                at={name:dict(desired_mm=round(target_for(mode,sent[i]["p"][6],flags[i]),5),
                              sent_mm=round(commands[i],5) if i<len(commands) else None)
                    for name,i in landmarks.items()})
        results[key]=trial
    assert sum(v["n"] for v in results.values())==448
    return results

if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]))))
