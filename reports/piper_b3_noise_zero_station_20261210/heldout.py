"""Verify the staged B3 policy with the actual held-out camera streams and measured states."""
import json
from pathlib import Path
import sys

import numpy as np
import torch


def inspect(stage, run, out):
    sys.path[:0]=[str(stage),str(run/"code")]
    import runner
    import b1eval as evaluator
    import b1train as training
    from i1_eef_ik import fk
    from b3_drawer_policy import local_actions
    from catalog import outside_start

    torch.set_num_threads(4)
    import cv2
    cv2.setNumThreads(1)
    training.initialize(run.parent/"i1_ode_v3_bc_20261207",run.parent/"i1_train50_ode_eef_abcd_20261208")
    cache=evaluator.Cache(run/"cache")
    results={}
    for variant, key, epoch in [('noise', 'B3-Drawer-Noise05-20261210', 5), ('zero', 'B3-Drawer-Zero10-20261210', 10)]:
        group="C"
        profile=runner.PROFILES[key]
        live=runner.load_policy(profile)
        assert live.relative_tool and runner.uses_i1_pika_usb17(profile)
        train=training.E.load_ema(training.Dataset(run/"cache"),group,
            training.read(run/"variants"/variant/"preflight.json"),run/"variants"/variant/group/f"ema_{epoch:03d}.pt")
        scores=[]
        for episode in cache.episodes("test"):
            ep=episode["ep"]
            initial=ep["start"]
            name=ep["episode_id"]
            first,last=ep["source_rows_inclusive"]
            root=stage.parent/"recordings"/name
            raw=[json.loads(l) for l in (root/"alignment.jsonl").read_bytes().splitlines()]
            stamps=[r["sample_monotonic_ns"] for r in raw]
            sequence=[tuple(r["cameras"][v]["sequence"] for v in ("overhead","wrist")) for r in raw]
            previous_stamp=None
            live.reset_history()
            max_error=np.zeros(3)
            blocks=0
            for i in episode["bases"]:
                h=cache.history(episode,i)
                index=first+int(i)-initial
                state=np.asarray(cache.state[i],dtype=np.float32)
                if blocks==0:
                    assert outside_start(state.tolist(),profile)==[]
                query=dict(mode_at_query="preview",execution=0,q=state.tolist(),previous_sent=None,previous_stamp=previous_stamp)
                got=live.predict_window(h.transpose(0,1,3,4,2),query,stamps[index-7:index+1],sequence[index-7:index+1])
                if live.trace["recomputed"]:
                    xyz,rotation,width=training.E.predict(train,group,h[None],state[None],state[None])
                    pos,r=fk(live.chunk[:,:6])
                    diff=np.array([np.linalg.norm(pos-xyz[0],axis=-1).max(),
                                    training.E.G.rotation_deg(r,rotation[0]).max(),np.max(abs(live.chunk[:,6]-width[0]))])
                    max_error=np.maximum(max_error,diff)
                    blocks+=1
                assert np.array_equal(got,live.chunk[live.trace["offset"]])
                previous_stamp=stamps[index]
            assert max(max_error)<.001
            scores.append(dict(rank=ep["reverse_rank"],windows=len(episode["bases"]),history_frames=8,
                               action_blocks=blocks,max_position_mm=float(max_error[0]),
                               max_rotation_deg=float(max_error[1]),max_width_mm=float(max_error[2])))
        sample=cache.episodes("test")[0]
        i=sample["bases"][0]
        x=cache.history(sample,i)[None]
        q=np.asarray(cache.state[i],dtype=np.float32)[None].copy()
        alt=q.copy()
        alt[:,:6]+=.10
        alt[:,6]+=10.
        regular=local_actions(live.model,x,q,use_state=True)
        changed=local_actions(live.model,x,alt,use_state=True)
        delta=float(np.max(abs(regular-changed)))
        assert delta > 0
        receipt=dict(profile=key,sha256=profile["sha256"],native_can_offline_verified=True,
           state_probe_delta=delta,windows=scores,arm_transport="CAN",gripper_transport="Pika USB 0x17 binary 30/70 mm; midpoint 50 mm")
        (out/f"verified-{key}.json").write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        results[variant]=receipt
        del train,live
    return results


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:4])),ensure_ascii=False))
