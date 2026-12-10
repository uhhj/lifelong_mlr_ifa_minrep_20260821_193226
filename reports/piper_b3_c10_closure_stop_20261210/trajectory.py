"""Measure closure, feedback and horizontal withdrawal in archived drawer trials and demonstrations."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RUNS = ("185124", "185250", "185443")
REFERENCE = "20261209_203552_2572636"


def rd(value):
    return np.asarray(value, dtype=float).round(3).tolist()


def first(condition):
    indices = np.flatnonzero(condition)
    return int(indices[0]) if len(indices) else None


def audit(project):
    work = project / "agilex_data_tools"
    sys.path.insert(0, str(work / "piper_test_console_pika_b1_full_v1"))
    from i1_eef_ik import fk
    train = project / "offline_diagnostics/b3_drawer_state4_20261209"
    cache = train / "cache"
    state = np.load(cache/"state.npy", mmap_mode="r")
    target = np.load(cache/"command.npy", mmap_mode="r")
    valid = np.load(cache/"gripper_valid.npy", mmap_mode="r")
    stamps = np.load(cache/"stamps_ns.npy", mmap_mode="r")
    phases = {e["episode"]: e["visual_phase_rows"] for e in json.loads((train/"audit/episode_audit.json").read_bytes())}
    demos = [e for e in json.loads((cache/"metadata.json").read_bytes())["episodes"] if e["split"]=="train"]
    directions = []
    demo_data = {}
    for ep in demos:
        key=ep["episode_id"]
        c,r=[ep["start"]+phases[key][k]-ep["source_rows_inclusive"][0] for k in ("closing","release")]
        q=state[c:r+1]
        xyz=fk(q[:,:6].astype(float))[0]
        dv=xyz[-1,:2]-xyz[0,:2]
        directions.append(dv/np.linalg.norm(dv))
        demo_data[key]=(xyz,(stamps[c:r+1]-stamps[c])*1e-9,q[:,6],target[c:r+1,6],valid[c:r+1],c,r)
    axis=np.median(directions,axis=0)
    axis/=np.linalg.norm(axis)
    ref=demo_data[REFERENCE][0][0]
    pull10={}
    for key,(xyz,t,width,command,ok,c,r) in demo_data.items():
        outward=(xyz[:,:2]-xyz[0,:2])@axis
        i=first(outward>=10)
        if i is not None:
            pull10[key]=dict(elapsed=rd(t[i]),feedback_mm=rd(width[i]),command_mm=rd(command[i]),valid=bool(ok[i]),row_offset=i)
    selected=[x for x in pull10.values() if x["valid"]]
    demo_summary=dict(n=len(demos),n_cross=len(pull10),valid=len(selected),p10_median_p90_feedback_mm=rd(np.percentile([v["feedback_mm"] for v in selected],[10,50,90])),p10_median_p90_delay_s=rd(np.percentile([v["elapsed"] for v in selected],[10,50,90])),reference=pull10[REFERENCE])
    xyz,t,w,cmd,ok,c,r=demo_data[REFERENCE]
    demo_summary["reference_steps"]=[dict(t=rd(t[i]),feedback=rd(w[i]),cmd=rd(cmd[i]),out=rd((xyz[i,:2]-xyz[0,:2])@axis),index=int(i),valid=bool(ok[i])) for sec in (0,.15,.3,.5,.7,1) for i in [np.argmin(abs(t-sec))]]
    result={}
    for stamp in RUNS:
        p,=(work/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        rows=[json.loads(l) for l in p.read_bytes().splitlines()]
        t0=next(e["mono_ns"] for e in rows if e["event"]=="start")
        sent=[e for e in rows if e.get("sent") and e.get("mode")=="execute"]
        guard=next(e for e in rows if e["event"]=="target_guard_fault")
        fault,=guard["axes"]
        assert fault["axis"]=="夹爪" and fault["tracking_exceeded"] and not fault["range_exceeded"]
        assert abs(fault["previous"]-sent[-1]["sent"][6])<1e-6
        now=np.array([(e["mono_ns"]-t0)*1e-9 for e in sent])
        aq=np.array([e["measured_at_send"] for e in sent])
        sq=np.array([e["sent"] for e in sent])
        pred=np.array([e["p"] for e in sent])
        obs=np.array([e["q"] for e in sent])
        actual=fk(aq[:,:6])[0]
        planned=fk(pred[:,:6])[0]
        observed=fk(obs[:,:6])[0]
        dist=np.linalg.norm(actual-ref,axis=1)
        near=int(np.argmin(dist))
        def point(i):
            return dict(i=int(i),t=rd(now[i]),model=rd(pred[i,6]),sent=rd(sq[i,6]),feedback=rd(aq[i,6]),dist=rd(dist[i]),xyz_minus_ref=rd(actual[i]-ref))
        def from_point(i):
            direction=(planned[i:,:2]-observed[i:,:2])@axis
            movement=(actual[i:,:2]-actual[i,:2])@axis
            return dict(**point(i),until_last_s=rd(now[-1]-now[i]),net_outward_mm=rd(movement[-1]),max_outward_mm=rd(movement.max()),predicted_inward_frames=int(sum(direction<0)),frames=len(direction),predicted_outward_range_mm=rd([direction.min(),direction.max()]))
        indices={str(g):first(sq[:,6]<g) for g in (45,40,35,30,25)}
        endtime=(guard["mono_ns"]-t0)*1e-9
        recent=[point(int(np.argmin(abs(now-now[-1]+dt)))) for dt in (.6,.4,.2,.1,0)]
        result[stamp]=dict(n=len(sent),nearest=from_point(near),first_cmd={g:from_point(i) if i is not None else None for g,i in indices.items()},
            first_pred40=point(first(pred[:,6]<40)),first_pred30=point(first(pred[:,6]<30)),first_feedback40=point(first(aq[:,6]<40)) if first(aq[:,6]<40) is not None else None,
            stop_s=rd(endtime),fault={k:rd(fault[k]) for k in ("gap","tracking_limit","previous","measured","predicted")},last=point(-1),last_samples=recent,
            feedback_status=list(sorted(set(e["gripper_at_image"]["status"] for e in sent))),has_current=sum(e["gripper_at_image"].get("current_ma") is not None for e in sent),
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),stop_reason=rows[-1]["detail"])
    return dict(reference=REFERENCE,success_demo=demo_summary,axis_xy=rd(axis),runs=result)


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False))
