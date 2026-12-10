"""Compare aperture and wrist-image effects on the same C10 six-axis approach prediction."""
import json
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

EARLY=()
LATE=("185124","185250","185443")
DEPTHS=(-90.,-60.,-30.,-10.)

def rows(p):
    return [json.loads(line) for line in p.read_bytes().splitlines() if line.strip()]

def rd(a):
    return np.asarray(a,dtype=float).round(4).tolist()

def analyze(project):
    work=project/"agilex_data_tools"
    sys.path.insert(0,str(work/"piper_test_console_pika_b1_full_v1"))
    from i1_eef_ik import fk,compose
    from b3_drawer_policy import load,local_actions
    from catalog import catalog
    root=project/"offline_diagnostics/b3_drawer_state4_20261209"
    cache=root/"cache"
    ref="20261209_203552_2572636"
    ep=next(e for e in json.loads((cache/"metadata.json").read_bytes())["episodes"] if e["episode_id"]==ref)
    close=next(e["visual_phase_rows"]["closing"] for e in json.loads((root/"audit/episode_audit.json").read_bytes()) if e["episode"]==ref)
    k=ep["start"]+close-ep["source_rows_inclusive"][0]
    refpos=fk(np.load(cache/"state.npy",mmap_mode="r")[k,:6].astype(float))[0]
    torch.set_num_threads(2); cv2.setNumThreads(1)
    profile=catalog()["B3-Drawer-C10-20261210"]
    model=load(profile,torch.device("cuda"),work)[0]
    items={}; directories={}
    def valid(win):
        return len(win)==8 and all(b["stamp"]-a["stamp"]<=50_000_000 and all(b["cameras"][v]["sequence"]-a["cameras"][v]["sequence"]==1 for v in ("wrist","external")) for a,b in zip(win,win[1:]))
    for t in (*EARLY,*LATE):
        path,=(work/"policy_runs").glob(f"20261210_{t}_*B3*.jsonl")
        directories[t]=path.with_suffix("")
        events=rows(path)
        assert events[0]["policy"]["sha256"]==profile["sha256"]
        sent=[e for e in events if e.get("mode")=="execute" and e.get("sent")]
        anchor_records={e["stamp"]:e for e in rows(directories[t]/"inputs.jsonl") if e.get("mode_at_query")=="execute"}
        first=next(r["mono_ns"] for r in events if r["event"]=="start")
        near=int(np.argmin(np.linalg.norm(fk(np.array([e["measured_at_send"][:6] for e in sent]))[0]-refpos,axis=1)))
        anchor=[]
        for e in sent[:near+1]:
            q=anchor_records[e["stamp"]]
            if not valid(q["window"]):continue
            if t in LATE and not q["plan"]["recomputed"]:continue
            xyz=fk(np.array(q["q"][:6]))[0]
            anchor.append((xyz-refpos,q,e,(e["mono_ns"]-first)*1e-9))
        items[t]=anchor
    @lru_cache(maxsize=80)
    def history(t,stamp):
        q=next(x[1] for x in items[t] if x[1]["stamp"]==stamp)
        result=[]
        for w in q["window"]:
            rgb=cv2.cvtColor(cv2.imread(str(directories[t]/w["images"]["model"])),cv2.COLOR_BGR2RGB)
            result.append(np.stack(np.split(rgb,2,axis=1)))
        return np.stack(result).transpose(0,1,4,2,3).copy()
    def predict(images,feedback,anchor):
        raw=local_actions(model,images[None],feedback[None],use_state=True)[0]
        pts=compose(anchor[:6].astype(float),raw[:,:6])[0]
        return raw,pts
    out = []
    errors = []
    for t in LATE:
        for depth in (None, *DEPTHS):
            u, x, e, when = (items[t][0] if depth is None else min(items[t], key=lambda i:abs(i[0][1]-depth)))
            images = history(t,x["stamp"])
            state = np.asarray(x["q"], dtype=np.float32)
            conditions = {}
            def sample(name, ims, jaw):
                inp = state.copy()
                inp[6] = jaw
                raw, pts = predict(ims,inp,state)
                conditions[name] = dict(dx_dy_dz=rd(pts[-1] - refpos - u),jaw_mm=rd(raw[-1,6]))
                return raw, pts
            raw, pts = sample("real", images, state[6])
            offset = x["plan"]["offset"]
            errors.append([np.linalg.norm(pts[offset]-fk(np.asarray(e["p"][:6]))[0]),abs(raw[offset,6]-e["p"][6])])
            sample("width70", images, 70.)
            sample("width60", images, 60.)
            match = None
            if t in ("185250","185443"):
                alt = "185443" if t=="185250" else "185250"
                v,y,other,other_time = (items[alt][0] if depth is None else min(items[alt], key=lambda i:abs(i[0][1]-u[1])))
                other_images = history(alt,y["stamp"])
                match=dict(y_delta_mm=rd(v[1]-u[1]),width=rd(y["q"][6]),time=rd(other_time))
                sample("matched_width", images, y["q"][6])
                copy=images.copy()
                copy[:,1]=other_images[:,1]
                sample("matched_wrist",copy,state[6])
                if depth is None:
                    for cut in (104,108,112):
                        lower=images.copy()
                        lower[:,1,:,cut:,:]=other_images[:,1,:,cut:,:]
                        upper=images.copy()
                        upper[:,1,:,:cut,:]=other_images[:,1,:,:cut,:]
                        sample("bottom_"+str(cut), lower, state[6])
                        sample("top_"+str(cut), upper, state[6])
            out.append(dict(session=t,depth=depth,time=rd(when),width=rd(state[6]),y=rd(u[1]),match=match,conditions=conditions))
    maximum = np.max(errors,axis=0)
    assert max(maximum)<.001
    return dict(replay_max_errors_mm=rd(maximum),weight=profile["sha256"],blocks=out)

if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]))))
