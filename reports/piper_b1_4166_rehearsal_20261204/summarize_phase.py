"""Project the archived measured TCP on the fitted tabletop. Publish only aggregate results."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

def summarize(source, verification):
    start=json.loads((source/"start_summary.json").read_bytes())
    windows=json.loads((source/"field_windows.json").read_bytes())
    events=json.loads(verification.read_bytes())
    with np.load(source/"private_timeline.npz") as data:
        xyz, ts = data["xyz"],data["t"]
        contour=data["plate"].astype(np.float32).reshape(-1,1,2)
        dist=np.array([cv2.pointPolygonTest(contour,tuple(map(float,row[:2])),True) for row in xyz])
        assert len(dist)==events["recorded_execute_count"]
        best=int(dist.argmax())
        phase={}
        for name,indices in [("requested",[int(np.abs(ts-t).argmin()) for t in (2.46,4.46)]),
                             ("previous",[e["frame"] for e in events["baseline"][:2]]),
                             ("configured",[e["frame"] for e in events["configured"]])]:
            phase[name]=[dict(frame=i,time_s=round(float(ts[i]),3),outside_blue_mm=round(float(-dist[i]),2),
                              to_block_xy_mm=round(float(np.linalg.norm(xyz[i,:2]-data["wood"])),2)) for i in indices]
        phase.update(frames_over_blue=int((dist>=0).sum()),closest_distance_outside_mm=round(float(-dist[best]),2),
                     time_of_closest_s=round(float(ts[best]),3))
    def short_group(key):
        row=start[key]
        return {k:row[k] for k in ("n","moved_toward_1p5","early_observed_toward_1p5","correcting_windows","model_matched_correcting_windows")}
    height=[r["z_mm"] for r in start["near"]]
    return dict(phase=phase,early=dict(field_z_mm=start["live"]["live_z"],
          ten_expert_start_z_min_median_max_mm=np.round([min(height),np.median(height),max(height)],3).tolist(),
          field_eight_step_windows=windows["early"],expert_offset_over_30=short_group("primary"),
          same_side_experts=short_group("primary_positive")))
if __name__=="__main__":
    data=summarize(Path(sys.argv[1]),Path(sys.argv[2]))
    Path(sys.argv[3]).write_bytes((json.dumps(data,indent=2,allow_nan=False)+"\n").encode())
