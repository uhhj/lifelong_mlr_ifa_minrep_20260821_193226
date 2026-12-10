"""Compare successful starts and measure the apparent finger gap on the archived wrist images."""
import json, sys
from pathlib import Path
from decimal import Decimal
import numpy as np
import cv2


def load(p):
    return json.loads(p.read_bytes())


def records(p):
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def finger_gap(gray, threshold, y):
    # Start from a light pixel inside the finger gap and look outward to each dark inner edge.
    center=106
    assert gray[y,center]>threshold
    left=np.flatnonzero(gray[y,:center]<threshold)[-1]
    right=center+np.flatnonzero(gray[y,center:]<threshold)[0]
    return int(right-left-1)


def describe(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    return {str(th):[finger_gap(gray,th,y) for y in (122,125,128,131,134)] for th in (55,65,75)}


def analyze(project):
    tools=project/"agilex_data_tools"
    r=project/"offline_diagnostics/b3_drawer_state4_20261209"
    meta=load(r/"cache/metadata.json")
    state=np.load(r/"cache/state.npy",mmap_mode="r")
    ts=np.load(r/"cache/stamps_ns.npy",mmap_mode="r")
    phases={e["episode"]:e["visual_phase_rows"] for e in load(r/"audit/episode_audit.json")}
    preset=load(project/"diagnostics/piper_b3_dense_home_20261210/pose_selection.json")["selected"]
    home=np.array(preset["target_mdeg"])/1000
    data=[]
    for ep in meta["episodes"]:
        if ep["split"]!="train":continue
        idx=ep["start"]
        name=ep["episode_id"]
        close=idx+phases[name]["closing"]-ep["source_rows_inclusive"][0]
        data.append((float(np.linalg.norm(np.rad2deg(state[idx,:6])-home)),name,round(float(state[idx,6]),2),round((ts[close]-ts[idx])*1e-9,3)))
        if name==preset["episode_id"]:
            source_row=ep["source_rows_inclusive"][0]
            ref_dir=tools/"recordings"/name/"episode0/camera/color/wrist"
            img_file=sorted(ref_dir.glob("*.jpg"),key=lambda p: Decimal(p.stem))[source_row]
            ref_image=cv2.resize(cv2.imread(str(img_file)),(192,144),interpolation=cv2.INTER_AREA)
            ref=describe(ref_image)
    sorted_poses=sorted(data)
    assert sorted_poses[0][1]==preset["episode_id"] and len(data)==50
    intake=[]
    for stamp in ("145609","145756","150037","150120","150224"):
        path,=(tools/"policy_runs").glob(f"20261210_{stamp}_*B3*.jsonl")
        first=next(r for r in records(path) if r.get("sent") and r.get("mode")=="execute")
        image=cv2.imread(str(path.with_suffix("")/first["images"]["model"]))[:,192:]
        intake.append({"session":stamp,"feedback":first["q"][-1],"width_px":describe(image)})
    out={"reference_episode":preset["episode_id"],"reference_width_px":ref,
         "measured_starts_usb":intake,"nearest_subsets":{}}
    for k in (1,5,12,50):
        sub=sorted_poses[:k]
        out["nearest_subsets"][k]={"distance_limit_deg":round(sub[-1][0],3),
                "initial_opening_p25_median_p75":np.percentile([e[2] for e in sub],[25,50,75]).round(2).tolist(),
                "visual_close_s_p25_median_p75":np.percentile([e[3] for e in sub],[25,50,75]).round(3).tolist()}
    return out

if __name__=="__main__":
    print(json.dumps(analyze(Path(sys.argv[1]))))
