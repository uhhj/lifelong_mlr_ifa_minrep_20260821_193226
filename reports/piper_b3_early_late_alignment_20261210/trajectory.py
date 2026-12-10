"""Compare C10's approach in the original CAN and subsequent USB sessions at common elapsed times."""
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

EARLY=("143210","143319","143524")
INTERMEDIATE=("145609","145756","150037","150120","150224","151807","152032","152202")
LATEST=("161851","162003","162238")
REF="20261209_203552_2572636"

def rows(path):
    return [json.loads(x) for x in path.read_bytes().splitlines() if x.strip()]

def rd(x):
    return np.asarray(x,dtype=float).round(3).tolist()

def analyze(project):
    work=project/"agilex_data_tools"
    sys.path.insert(0,str(work/"piper_test_console_pika_b1_full_v1"))
    from i1_eef_ik import fk
    root=project/"offline_diagnostics/b3_drawer_state4_20261209"
    eps=json.loads((root/"cache/metadata.json").read_bytes())["episodes"]
    ep=next(e for e in eps if e["episode_id"]==REF)
    row=next(e["visual_phase_rows"]["closing"] for e in json.loads((root/"audit/episode_audit.json").read_bytes()) if e["episode"]==REF)
    states=np.load(root/"cache/state.npy",mmap_mode="r")
    k0=ep["start"]; k=k0+row-ep["source_rows_inclusive"][0]
    base=states[k0,:6].astype(float)
    origin=fk(base)[0]
    dest,rotation=fk(states[k,:6].astype(float))
    out={}
    for t in (*EARLY,*INTERMEDIATE,*LATEST):
        path,=(work/"policy_runs").glob(f"20261210_{t}_*B3*.jsonl")
        events=rows(path); h=events[0]; start=next(e for e in events if e["event"]=="start")
        s=[e for e in events if e.get("sent") and e.get("mode")=="execute"]
        q=np.array([e["measured_at_send"] for e in s]); sent=np.array([e["sent"] for e in s]); pred=np.array([e["p"] for e in s])
        ts=(np.array([e["mono_ns"] for e in s])-start["mono_ns"])*1.e-9
        p,r=fk(q[:,:6]); pp=fk(pred[:,:6])[0]; pc=fk(sent[:,:6])[0]
        dist=np.linalg.norm(p-dest,axis=1); i=int(np.argmin(dist))
        def point(j):
            delta=r[j]@rotation.T
            return dict(time=rd(ts[j]),actual_mm=rd(q[j,6]),jaw_pred=rd(pred[j,6]),jaw_sent=rd(sent[j,6]),xyz_minus_close=rd(p[j]-dest),
                        rotation_err_deg=rd(np.rad2deg(np.arccos(np.clip((np.trace(delta)-1)/2,-1,1)))),from_start_mm=rd(np.linalg.norm(p[j]-origin)),
                        dist_mm=rd(dist[j]),command_error_mm=rd(np.linalg.norm(pc[j]-p[j])),raw_error_to_ref_mm=rd(np.linalg.norm(pp[j]-dest)))
        def first_at_depth(d):
            idx=np.flatnonzero((p[:,1]-dest[1])>=d)
            if not len(idx) or idx[0]==0:return None
            j=int(idx[0])
            f=(d-(p[j-1,1]-dest[1]))/(p[j,1]-p[j-1,1])
            return dict(t=rd(ts[j-1]*(1-f)+ts[j]*f),height_above_ref=rd(p[j-1,2]*(1-f)+p[j,2]*f-dest[2]))
        depths={str(d):first_at_depth(d) for d in (-90,-60,-30,-10,0)}
        out[t]=dict(depths=depths,start=datetime.fromtimestamp((h["wall_ns"]+start["mono_ns"]-h["mono_ns"])*1.e-9,ZoneInfo("Asia/Shanghai")).strftime("%H:%M:%S"),
                    profile=h["task"],model=h["policy"]["sha256"],transport=h["gripper_transport"]["transport"],mapping=h["gripper_control"],
                    n=len(s),init_q_deg=rd(np.rad2deg(start["initial"][:6])),init_width=rd(start["initial"][6]),closest=point(i),
                    times={str(tv):point(np.argmin(abs(ts-tv))) for tv in (.1,.5,1.,1.5,2.,2.26,3.15) if tv<ts[-1]},
                    first_reach_20mm_s=next((rd(a) for a,b in zip(ts,np.linalg.norm(p-p[0],axis=1)) if b>=20),None),
                    first_raw_close_s=next((rd(a) for a,b in zip(ts,pred[:,6]) if b<50),None),
                    close15_writes=sum(bool(e.get("pika_write_sent")) and e.get("pika_target_mm")==15 for e in s),
                    max_requested_to_sent_joint_deg=rd(np.rad2deg(np.max(abs(sent[:,:6]-pred[:,:6]),axis=0))),
                    nearest_raw_tip_mm=rd(np.min(np.linalg.norm(pp-dest,axis=1))),stop=events[-1]["detail"],log_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert len({v["model"] for v in out.values()})==1
    return out

if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1])),ensure_ascii=False))
