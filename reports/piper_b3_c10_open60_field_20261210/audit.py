"""Read-only analysis of the B3 60 mm opening trial; accepts the PiPER project root."""
import hashlib
import importlib.util
import json
import sys
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np


def prior(folder, filename):
    path = Path(__file__).resolve().parents[1] / folder / filename
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def landmarks(project, stamps):
    tools=project/"agilex_data_tools"
    folder=tools/"recordings/20261209_203552_2572636/episode0/camera/color"
    def demo(view):
        p=sorted((folder/view).glob("*.jpg"),key=lambda f:Decimal(f.stem))[35]
        return cv2.resize(cv2.imread(str(p)),(192,144),interpolation=cv2.INTER_AREA)
    demos=[demo("overhead"),demo("wrist")]
    def displacement(template_image,image,point,radius):
        x,y=point
        patch=template_image[y-radius:y+radius+1,x-radius:x+radius+1]
        left,top=max(0,x-radius-45),max(0,y-radius-45)
        area=image[top:y+radius+46,left:x+radius+46]
        result=cv2.matchTemplate(area,patch,cv2.TM_CCOEFF_NORMED)
        _,score,_,pos=cv2.minMaxLoc(result)
        return {"dxy":[left+pos[0]+radius-x,top+pos[1]+radius-y],"ncc":round(score,3)}
    out={}
    for stamp in stamps:
        path,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        r=next(json.loads(s) for s in path.read_bytes().splitlines() if b'"sent":' in s)
        src=cv2.imread(str(path.with_suffix("")/r["images"]["model"]))
        views=np.split(src,2,axis=1)
        out[stamp]={k:[displacement(demos[v],views[v],xy,n) for n in (6,8,10)] for k,v,xy in
                    [("wrist_upper_handle",1,(72,84)),("wrist_block",1,(85,54)),("overhead_handle",0,(88,31)),("overhead_block",0,(114,33))]}
    return out




STAMPS = ("143319", "143524", "161851", "162003", "162238", "165344")


def run(project):
    source = "piper_b3_early_late_alignment_20261210"
    trajectory = prior(source, "trajectory.py")
    trajectory.EARLY, trajectory.INTERMEDIATE, trajectory.LATEST = STAMPS[:2], (), STAMPS[2:]
    result = trajectory.analyze(project)
    features = landmarks(project, STAMPS)
    rows, rd = trajectory.rows, trajectory.rd
    work = project / "agilex_data_tools/policy_runs"
    key = STAMPS[-1]
    path, = work.glob(f"20261210_{key}_*B3*.jsonl")
    ev = rows(path)
    start = next(r for r in ev if r["event"] == "start")["mono_ns"]
    sent = [r for r in ev if r.get("sent") and r.get("mode") == "execute"]
    plan_path = path.with_suffix("") / "inputs.jsonl"
    queries = {r["stamp"]:r for r in rows(plan_path) if r.get("mode_at_query") == "execute"}
    ts = lambda r: round((r["mono_ns"] - start) * 1e-9, 4)
    blocks = [queries[r["stamp"]]["window"] for r in sent if queries[r["stamp"]]["plan"]["recomputed"]]
    assert all(len(w) == 8 for w in blocks)
    bad = sum(int(b["stamp"] - a["stamp"] > 50_000_000 or any(b["cameras"][v]["sequence"] != 1 + a["cameras"][v]["sequence"] for v in ("wrist", "external"))) for w in blocks for a, b in zip(w, w[1:]))
    minimum = min(sent, key=lambda r:r["p"][6])
    mapping = ev[0]["gripper_control"]
    assert all(r["pika_target_mm"] == (mapping["close_mm"] if r["p"][6] < mapping["midpoint_mm"] else mapping["open_mm"]) for r in sent)
    holds = [r["measured_at_send"][6] for r in sent if ts(r) >= 0.5]
    writes = [dict(time=ts(r), target=r["pika_17_dispatch"]["sent_mm"]) for r in sent if r.get("pika_write_sent")]
    last = sent[-1]
    stamp_gaps = np.diff([r["stamp"] for r in sent])*1e-6
    meta = dict(writes=writes, duration_last_command=ts(last), stop_s=ts(ev[-1]), min_pred_mm=rd(minimum["p"][6]),
                min_at_s=ts(minimum), last_pred_mm=rd(last["p"][6]), feedback_after_half_s_mm=rd([min(holds),max(holds)]),
                n_replans=len(blocks), bad_window_intervals=bad, max_command_image_gap_ms=rd(max(stamp_gaps)),
                inputs_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest())
    first = sent[0]
    wrist_ns = queries[first["stamp"]]["window"][-1]["cameras"]["wrist"]["host_monotonic_ns"]
    meta["first_wrist_ms_before_usb_write"] = rd((first["pika_17_dispatch"]["usb_written_ns"] - wrist_ns) * 1e-6)
    replay = prior("piper_b3_c10_15mm_field_20261210", "replay.py")
    replay.SESSIONS = (key,)
    swaps = replay.analyze(project)[key]
    paired = prior(source, "paired.py")
    paired.EARLY, paired.LATE = STAMPS[:2], (key,)
    early_swaps = paired.analyze(project)
    summaries = {}
    for stamp, trial in result.items():
        summaries[stamp] = {k: trial[k] for k in ("start", "model", "init_q_deg", "init_width", "n", "closest", "depths", "nearest_raw_tip_mm", "first_raw_close_s", "log_sha256")}
    return dict(trials=summaries, landmarks=features, latest=meta, same_frame_swaps=swaps,
                earlier_wrist=[{k:r[k] for k in ("early","nominal_y","late_xyz_minus_ref","early_xyz_minus_ref")} |
                               {k:r["estimates"][k] for k in ("field","earlier_wrist")} for r in early_swaps["conditions"]])


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2, ensure_ascii=False))
