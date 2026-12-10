"""Summarize projected movements from the three private, offline C10 replay JSONs."""
import json
from pathlib import Path
from statistics import median
import argparse

KEYS=("185124","185250","185443")

def summarize(blocks):
    out={}
    for label in blocks[0]["conditions"]:
        seq=[b["conditions"][label]["trajectory"] for b in blocks]
        end=[s[-1] for s in seq]
        out[label]=dict(n=len(end),outward=sum(x>0 for x in end),beyond_5mm=sum(x>5 for x in end),
                        median_mm=round(median(end),5),min_mm=min(end),max_mm=max(end),
                        all_8_outward=sum(all(p>0 for p in s) for s in seq))
    return out

def analyze(directory):
    runs=[json.loads((directory/(k+".json")).read_bytes()) for k in KEYS]
    assert all(r["key"]==k for k,r in zip(KEYS,runs))
    assert len({r["model_sha256"] for r in runs})==1
    all_blocks=[b for r in runs for b in r["blocks"] if b["post"]]
    assert [sum(b["post"] for b in r["blocks"]) for r in runs]==[5,11,7]
    assert sum(r["sent_count"] for r in runs)==448 and sum(r["block_count"] for r in runs)==57
    assert all(r["max_jaw_error_mm"]<.001 and r["max_pose_error_mm"]<.001 for r in runs)
    assert all(r["distinct_images"]==8*len(r["blocks"]) for r in runs)
    evidence=dict(projected_axis_xy=runs[0]["axis"],weight_sha256=runs[0]["model_sha256"], donor_run=runs[0]["reference"],
                donor_width_mm=runs[0]["donor_width"],summary=summarize(all_blocks),by_run={})
    for r in runs:
        blocks=[b for b in r["blocks"] if b["post"]]
        evidence["by_run"][r["key"]]=dict(audit={k:v for k,v in r.items() if k not in ("key","model_sha256","reference","donor_width","axis","blocks")},
            post_summary=summarize(blocks),windows=[dict(t=b["t"],post=b["post"],nearest=b["nearest"],aperture_mm=b["width"],
                end_mm={k:v["endpoint"] for k,v in b["conditions"].items()},
                aligned_14_5_trajectory_mm=b["conditions"]["aligned_14.5"]["trajectory"]) for b in r["blocks"]])
    assert len(all_blocks)==23
    return evidence

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(analyze(a.folder),indent=2)+"\n",encoding="utf-8")
