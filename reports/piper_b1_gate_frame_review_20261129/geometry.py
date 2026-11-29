"""Separate pixel detection error from table-map error; check release phase against the demonstrator's own dish pose."""
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from frame_review import archived_inputs, read, write, HERE, PRIVATE


def pct(vals):
    return [round(float(x),3) for x in np.percentile(vals,[0,50,95,100])] if vals else None


@torch.inference_mode()
def run():
    ip=archived_inputs()
    _,m,_=ip.init()
    matrix=m.aligner.par["matrix"]
    previous=read(HERE/"outcomes.json")
    frames=read(HERE/"frame_close_private.json")
    labels={r["ep"]:r["label"] for r in read(ip.edge/"diag.json")["test"]}
    closure={}
    carry={}
    full=[]
    for group in ("archive","regression"):
        for ep,rec in ip.subjects(group):
            seq=rec["rows"]
            q=np.array([ip.rp.at(v,"feedback") if ip.rp.valid(v) else [0.]*7 for v in seq])
            pose=ip.xyz(m,q)
            if group=="archive":
                manual=np.r_[labels[ep],1.]@matrix
                ref=rec["visual_goal"]
                rows=[r for r in frames[ep] if r["intent"] and r["evaluated"] and r["frame"]<r["contact"]
                        and r["opening_mm"]>49 and r["near8"]]
                records=[]
                for r in rows:
                    j=r["frame"]
                    tcp=m.aligner.fk(q[j])
                    assert np.linalg.norm(tcp-pose[j,:2])<1e-5
                    estimated=np.r_[r["wood_uv"],1.]@matrix
                    assert abs(np.linalg.norm(tcp-estimated)-r["estimated_gap_mm"])<1e-4
                    records.append(dict(manual_current=float(np.linalg.norm(tcp-manual)),
                        manual_archive=float(np.linalg.norm(tcp-ref)),over_ok=r["over_ok"],
                        wrist_ok=r["wrist_ok"],pixel=r["overhead_error_px"]))
                f=previous["episodes"][ep]["expert_contact"]
                align=[r["dc"] for r in frames[ep] if r["aligned"]]
                assert records
                closure[ep]=dict(
                    center_error_at_contact_mm=dict(current=float(np.linalg.norm(pose[f,:2]-manual)),
                                                   batch=float(np.linalg.norm(pose[f,:2]-ref))),
                    n=len(records), current_manual_pass=sum(r["manual_current"]<=20 for r in records),
                    batch_manual_pass=sum(r["manual_archive"]<=20 for r in records),
                    current_with_wrist=sum(r["manual_current"]<=20 and r["wrist_ok"] for r in records),
                    batch_with_wrist=sum(r["manual_archive"]<=20 and r["wrist_ok"] for r in records),
                    aligned_frames=align, head_uv_gt45=sum(r["pixel"]>45 for r in records),
                    visual_estimate_mm_p0_p50_p95_p100=pct([r["estimated_gap_mm"] for r in rows]))
                full+=records
            if ep in previous["releases"]:
                result=previous["releases"][ep]
                reference=result["release"]
                j=result["from_lift"]["frame"]
                a,b=max(0,j-4),min(len(seq)-1,j+4)
                delta=pose[j]-pose[reference]
                diff=pose[b]-pose[a]
                # Independent phase evidence anchored to the same episode's actual deposit.
                carry[ep]=dict(lead_frames=int(reference-j),
                    displacement_from_own_deposit_xy_mm=round(float(np.linalg.norm(delta[:2])),4),
                    height_above_own_deposit_mm=round(float(delta[2]),4),
                    local_height_change_mm=round(float(diff[2]),4),
                    local_xy_motion_mm=round(float(np.linalg.norm(diff[:2])),4))
    assert len(closure)==20 and len(carry)==10
    failures=[r for r in full if not r["over_ok"]]
    summary=dict(n=len(full), actual_current_pass=sum(r["over_ok"] for r in full),
        manual_current_pass=sum(r["manual_current"]<=20 for r in full),
        manual_archive_pass=sum(r["manual_archive"]<=20 for r in full),
        actual_head_fail_manual_current_fail=sum(r["manual_current"]>20 for r in failures),
        actual_head_fail_manual_archive_pass=sum(r["manual_archive"]<=20 for r in failures),
        actual_head_fail_current_manual_pass=sum(r["manual_current"]<=20 for r in failures),
        actual_head_fail_pixel_gt45=sum(r["pixel"]>45 for r in failures),
        contact_manual_current_mm=pct([r["center_error_at_contact_mm"]["current"] for r in closure.values()]),
        contact_manual_batch_mm=pct([r["center_error_at_contact_mm"]["batch"] for r in closure.values()]))
    write("geometry.json",dict(summary=summary,closure=closure,open=carry))
    print(summary,flush=True)


if __name__=="__main__":
    run()
