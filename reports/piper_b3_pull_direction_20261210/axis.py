"""Project archived B3 targets and feedback onto the horizontal direction learned from successful drawer pulls."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SESSIONS = ("151807", "153204", "153323")
REFERENCE = "20261209_203552_2572636"

def load(path):
    return json.loads(path.read_bytes())

def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]

def fmt(a):
    return np.asarray(a, dtype=float).round(4).tolist()

def unit(a):
    return a/np.linalg.norm(a,axis=-1,keepdims=True)

def audit(project):
    tools=project/"agilex_data_tools"
    station=tools/"piper_test_console_pika_b1_full_v1"
    sys.path.insert(0,str(station))
    from i1_eef_ik import fk
    train=project/"offline_diagnostics/b3_drawer_state4_20261209"
    cache=train/"cache"
    meta=load(cache/"metadata.json")["episodes"]
    phases={e["episode"]:e["visual_phase_rows"] for e in load(train/"audit/episode_audit.json")}
    state=np.load(cache/"state.npy",mmap_mode="r")
    ns=np.load(cache/"stamps_ns.npy",mmap_mode="r")
    def indexes(e):
        offset=e["start"]-e["source_rows_inclusive"][0]
        return tuple(offset+phases[e["episode_id"]][name] for name in ("closing","release"))
    ref=next(e for e in meta if e["episode_id"]==REFERENCE)
    c,r=indexes(ref)
    ref_tip=fk(state[c:r+1,:6].astype(float))[0]
    times=(ns[c:r+1]-ns[c])*1e-9
    demos=[e for e in meta if e["split"]=="train"]
    travel=[]
    for e in demos:
        i,j=indexes(e)
        xyz=fk(state[[i,j],:6].astype(float))[0]
        travel.append((xyz[1]-xyz[0])[:2])
    directions=unit(np.array(travel))
    axis=unit(np.median(directions,axis=0))
    ref_axis=unit((ref_tip[-1]-ref_tip[0])[:2])
    def project_axis(x):
        return x[...,:2] @ axis
    demo=(ref_tip-ref_tip[0])[:,:2] @ axis
    demo_start=[]
    for e in demos:
        i,j=indexes(e)
        tip=fk(state[i:j+1,:6].astype(float))[0]
        s=project_axis(tip-tip[0])
        cross=np.flatnonzero(s>=10)
        demo_start.append((ns[i+cross[0]]-ns[i])*1e-9 if len(cross) else np.nan)
    result=dict(axis_world_xy=fmt(axis),reference_axis_xy=fmt(ref_axis),reference=REFERENCE,successful_train=len(demos),
                train_positive=int(np.sum(np.asarray(travel)@axis>0)),train_outward_mm_p10_p50_p90=fmt(np.percentile(np.asarray(travel)@axis,[10,50,90])),
                reference_outward_mm=fmt(demo[-1]),reference_first_10mm_s=fmt(times[np.flatnonzero(demo>=10)[0]]),
                train_first_10mm_s_p10_p50_p90=fmt(np.nanpercentile(demo_start,[10,50,90])), sessions={})
    for stamp in SESSIONS:
        p,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        records=rows(p)
        t0=next(e["mono_ns"] for e in records if e["event"]=="start")
        a=[e for e in records if e.get("mode")=="execute" and e.get("sent")]
        t=np.array([(e["mono_ns"]-t0)*1e-9 for e in a])
        def xyz(k):
            return fk(np.array([e[k][:6] for e in a]))[0]
        pred,sent,actual,obs=map(xyz,("p","sent","measured_at_send","q"))
        target=np.array([e["pika_target_mm"] for e in a])
        width=np.array([e["measured_at_send"][-1] for e in a])
        close=np.flatnonzero(target==30)
        near=int(np.argmin(np.linalg.norm(actual-ref_tip[0],axis=1)))
        cuts={"nearest_demo_close":near}
        if len(close):
            first=close[0]
            cuts["first_close"]=int(first)
            changes=np.flatnonzero(np.r_[True,np.diff(target)!=0] & (target==30))
            cuts["last_close_command"]=int(changes[-1])
            actual40=np.flatnonzero((np.arange(len(t))>=first)&(width<40))
            if len(actual40):cuts["first_feedback_under40"]=int(actual40[0])
            actual31=np.flatnonzero((np.arange(len(t))>=first)&(width<=31))
            if len(actual31):cuts["first_feedback_at_most31"]=int(actual31[0])
        def segment(i,j):
            elapsed=t[j]-t[i]
            individual=project_axis(pred[i:j+1]-obs[i:j+1])
            disps=[fmt(project_axis(x[j]-x[i])) for x in (pred,sent,actual)]
            diffs=np.diff(project_axis(actual[i:j+1]))
            return dict(start_s=fmt(t[i]),end_s=fmt(t[j]),duration_s=fmt(elapsed),frames=int(j-i+1),start_width=fmt(width[i]),end_width=fmt(width[j]),
                        net_pred_sent_measured_mm=disps,net_measured_ref_axis_mm=fmt((actual[j]-actual[i])[:2]@ref_axis),
                        measured_world_delta_xyz_mm=fmt(actual[j]-actual[i]),measured_max_outward_from_section_start_mm=fmt(max(project_axis(actual[i:j+1]-actual[i]))),
                        target_minus_observed_outward_mm_p10_p50_p90=fmt(np.percentile(individual,[10,50,90])),
                        targets_inward_vs_observed=int(sum(individual<0)),targets_outward_vs_observed=int(sum(individual>0)),measured_mm_vs_ref_after_same_time=fmt(np.interp(elapsed,times,demo)) if len(close) and i==close[0] and elapsed<=times[-1] else None)
        sections={name:segment(i,len(t)-1) for name,i in cuts.items()}
        if len(close):
            sections["nearest_to_first_close"]=segment(near,first) if near<=first else None
            for delta in (.35,.7,1.,2.):
                z=np.flatnonzero(t>=t[first]+delta)
                if len(z):sections["first_close_plus_"+str(delta)]=segment(first,z[0])
        result["sessions"][stamp]=dict(sections=sections,profile=records[0]["task"],end=records[-1]["detail"],max_prediction_to_sent_tip_mm=fmt(np.max(np.linalg.norm(pred-sent,axis=1))),events_sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    return result

if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False))
