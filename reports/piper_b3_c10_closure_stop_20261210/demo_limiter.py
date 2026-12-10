"""Check the gripper-only limiter against archived successful demonstration feedback, with fixed six axes."""
import json
import sys
from pathlib import Path

import numpy as np


def run(project):
    work = project/"agilex_data_tools"
    sys.path.insert(0, str(work/"piper_test_console_pika_b1_full_v1"))
    from i1_native_can import bounded_i1_target
    from bus import TargetGuardFault
    from i1_eef_ik import fk
    base = project/"offline_diagnostics/b3_drawer_state4_20261209"
    cache = base/"cache"
    state,command,times,valid,gaps=[np.load(cache/(k+".npy"),mmap_mode="r") for k in ("state","command","stamps_ns","gripper_valid","gap_after")]
    meta=json.loads((cache/"metadata.json").read_bytes())["episodes"]
    phases={e["episode"]:e["visual_phase_rows"] for e in json.loads((base/"audit/episode_audit.json").read_bytes())}
    demos=[e for e in meta if e["split"]=="train"]
    directions=[]
    idxs=[]
    for e in demos:
        idx=[e["start"]+phases[e["episode_id"]][name]-e["source_rows_inclusive"][0] for name in ("closing","release")]
        c,r=idx
        dv=np.diff(fk(state[idx,:6].astype(float))[0],axis=0)[0,:2]
        directions.append(dv/np.linalg.norm(dv))
        idxs.append(idx)
    axis=np.median(directions,axis=0)
    axis/=np.linalg.norm(axis)
    rows=[]
    for e,(c,r) in zip(demos,idxs):
        xyz=fk(state[c:r+1,:6].astype(float))[0]
        crossing=int(np.flatnonzero(((xyz[:,:2]-xyz[0,:2])@axis)>=10)[0])
        stop=c+crossing
        clean=bool(valid[c:stop+1].all() and not gaps[c:stop].any())
        out=dict(episode=e["episode_id"],clean=clean,pull10_s=round(float((times[stop]-times[c])*1e-9),3))
        if clean:
            six=np.deg2rad([-18.6,60.3,-41.,37.6,70.,-36.3]).tolist()
            previous=six+[float(state[c,6])]
            fault=None
            for i in range(c,stop+1):
                q=six+[float(state[i,6])]
                pred=six+[float(command[i,6])]
                dt=float(times[i]-times[i-1])*1e-9
                try:
                    previous=bounded_i1_target(pred,q,previous,dt,b3_tracking=True)
                except TargetGuardFault as exc:
                    a,=exc.violations
                    assert a["axis"]=="夹爪"
                    fault=dict(s=round(float((times[i]-times[c])*1e-9),3),
                            feedback=round(q[-1],2),previous=round(previous[-1],2),
                            signed_gap=round(q[-1]-previous[-1],2))
                    break
            out["fault"]=fault
        rows.append(out)
    keep=[r for r in rows if r["clean"]]
    return dict(total=len(rows),valid=len(keep),faults=sum(r["fault"] is not None for r in keep),
            feedback_wider=sum(r["fault"] is not None and r["fault"]["signed_gap"]>0 for r in keep),
            feedback_narrower=sum(r["fault"] is not None and r["fault"]["signed_gap"]<0 for r in keep),
            reference=next(r for r in rows if r["episode"]=="20261209_203552_2572636"),rows=rows)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]))))
