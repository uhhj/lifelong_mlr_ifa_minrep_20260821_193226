"""Measure the frozen visible wood chords in the native-ROI field input."""
import argparse
from pathlib import Path
import json

import numpy as np

from field import module, read, scene_pair


def measure(work, poses, native_source, previous_visual):
    config = module(native_source, "original_native_transform")
    visual = module(previous_visual, "frozen_wood_chords")
    x0,y0,x1,y1 = config.ROI
    dst_w,dst_h = config.SIZE
    width,height = config.CROP
    margin_x = (dst_w-width)//2
    margin_y = (dst_h-height)//2
    ref = read(poses)
    result = {}
    for key, rows in ref["field"].items():
        folder, = [p for p in (work/"policy_runs").glob("20261202_"+key+"*_B1-pure*") if p.is_dir()]
        inputs = [json.loads(line) for line in (folder/"inputs.jsonl").open("rb")]
        out = {}
        for axis, spec in (("x",visual.FIELD_X),("y",visual.FIELD_Y)):
            sizes = []
            projected = []
            contrasts = []
            reliable = []
            for row in rows:
                source = next(r for r in inputs if r["cameras"]["wrist"]["sequence"]==row["seq"]
                              and r["cameras"]["wrist"]["host_monotonic_ns"]==row["w"])
                raw, _, _ = scene_pair(folder,source)
                rendered = config.overhead_chw(raw).transpose(1,2,0)[:,:,::-1]
                rendered = rendered[margin_y:margin_y+height,margin_x:margin_x+width]
                px,py = np.rint(row["uv"]).astype(int)-40
                line,b0,b1 = spec
                off,perp = (px,py) if axis=="x" else (py,px)
                native_bounds, original_strength = visual.boundaries(raw,line+perp,b0+off,b1+off,axis,5)
                def pos(t,direction):
                    if direction=="x":
                        return (t+.5-x0)*dst_w/(x1-x0)-.5-margin_x
                    return (t+.5-y0)*dst_h/(y1-y0)-.5-margin_y
                target = [pos(k,axis) for k in native_bounds]
                other = "y" if axis=="x" else "x"
                rendered_bounds, strength = visual.boundaries(rendered,pos(line+perp,other),*target,axis,2)
                observed = rendered_bounds[1]-rendered_bounds[0]
                sizes.append(observed)
                projected.append(target[1]-target[0])
                contrasts.append(strength)
                if original_strength>=8:
                    reliable.append(observed)
            out[axis] = dict(frames=len(sizes), median_visible_chord_px=float(np.median(sizes)),
                             full_range_px=[float(min(sizes)),float(max(sizes))], filtered_n=len(reliable),
                             filtered_median_px=float(np.median(reliable)) if reliable else None,
                             median_projected_px=float(np.median(projected)), median_edge_contrast=float(np.median(contrasts)))
        result[key]=out
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("work","poses","native_source","previous_visual"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(json.dumps(measure(args.work,args.poses,args.native_source,args.previous_visual),indent=2,allow_nan=False))
