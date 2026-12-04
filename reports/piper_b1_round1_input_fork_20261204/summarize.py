"""Collect lightweight audit evidence. Full camera overlays and trajectories stay in the private archive."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root, dest = map(Path,sys.argv[1:])
def read(name):
    return json.loads((root/name).read_bytes())
p, c, v, a, h, cadence = map(read, ("parity.json","curve.json","visual_checks.json","ablation.json","height_controls.json","cadence.json"))
assert p["frames"]==448 and max(p["max_abs_by_dim"])==0 and p["max_xyz_norm_mm"]==0
assert len(p["points"])==6 and len(v["registration"])==12
def summarize(rows, cols):
    return {k:round(float(np.median([r[k] for r in rows])),3) for k in cols}
results=[]
for g in c["groups"]:
    group=[r for r in a if r["group"]==g]
    for i in sorted(set(r["index"] for r in group)):
        for kind in sorted(set(r["kind"] for r in group)):
            rows=[r for r in group if r["index"]==i and r["kind"]==kind]
            assert len(rows)==3
            results.append(dict(group=g,frame=i,kind=kind,**summarize(rows,("baseline_error_mm","shift_mm","change_in_predicted_displacement_mm","endpoint_error_mm"))))
matched=[]
for i in (0,11):
    for k in ("overhead","wrist","agent_pos","gripper_only"):
        rows=[r for r in h["checks"] if r["frame"]==i and r["key"]==k]
        matched.append(dict(frame=i,key=k,**summarize(rows,("endpoint_shift_mm","displacement_shift_mm"))))
bench=root/"domain_replay.json"
metric=read("domain_replay.json")["metrics"]["close_minus_18"]["all"]
assert metric["episodes"]==23 and 2.75<metric["native"]["feedback_error_mm"]["absolute"][1]<2.77
evidence=dict(offline_domain_episodes=metric["episodes"],offline_domain_lateral_median_mm=metric["native"]["feedback_error_mm"]["absolute"][1],
              repeated_domain_sha256=hashlib.sha256(bench.read_bytes()).hexdigest(),parity=p,
              lowest=h["layers"],lowest_relevant_sent_frame=h["matched_sent_frame"],cadence=cadence,
              forks=c["forks"],expert_groups=c["groups"],expert_starts=c["references"],landmarks=v["registration"],
              short_chunk_reasons=v["short_chunk_boundary_reasons"],same_height=v["phase"],
              paired_substitutions=results,height_matched_substitutions=matched)
dest.write_bytes((json.dumps(evidence,indent=2,allow_nan=False)+"\n").encode())
