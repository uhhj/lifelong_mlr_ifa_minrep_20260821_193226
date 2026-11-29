"""Recompute episode and frame counts from the private, archived B1 trace."""
from collections import Counter
import json
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
REASONS=("wrist_missing","both_missing","wrist_rejected","both_rejected","overhead_only","pass")
STAGES=("closing","before_lift15","rising_outside_dish","transport_outside_dish","over_dish","in_dish_band")


def read(name,root=HERE):
    return json.loads((root/name).read_bytes())


def closest(rows):
    if not rows:return None
    return min(rows,key=lambda r:(max(r["expert_gap_mm"],abs(r["z_contact_delta_mm"])),abs(r["dc"]),r["frame"]))


def audit(episode_rows,open_rows,main,baseline):
    assert set(episode_rows)==set(main["episodes"])==set(baseline["archive"])
    assert set(open_rows)==set(main["releases"])
    ds={}
    g_all=[]
    at_start=[]
    e_pre=[]
    e_all=[]
    for ep,rows in episode_rows.items():
        assert isinstance(rows,list) and rows and len({r["stamp"] for r in rows})==len(rows)
        streak=0
        past=None
        for r in rows:
            assert past is None or r["stamp"]>past
            if past is not None and r["stamp"]-past>50_000_000:
                streak=0
            streak=streak+1 if r["aligned"] else 0
            assert streak==r["streak"]
            assert not(r["intent"] and streak>=3)
            assert r["aligned"]==(r["over_ok"] and r["wrist_ok"])
            past=r["stamp"]
        e=[r for r in rows if r["evaluated"] and r["intent"]]
        pre=[r for r in e if r["frame"]<r["contact"]]
        anchor=[r for r in e if -8<=r["dc"]<=8]
        valid_open=[r for r in pre if r["opening_mm"]>49]
        geom=[r for r in valid_open if r["near8"]]
        ref=main["episodes"][ep]
        assert ref["longest_run"]==max(r["streak"] for r in rows)
        assert next((r["frame"] for r in rows if r["intent"]),None)==baseline["archive"][ep]["binary"]["intent"]
        streak=counterfactual=0
        prior_stamp=None
        for r in rows:
            if r["frame"]>=r["contact"]:
                break
            if prior_stamp is None or r["stamp"]-prior_stamp>50_000_000:
                streak=0
            gates=(r["near8"] and r["opening_mm"]>49 and r["intent"] and
                   r["calibrated_gap_mm"]<=20 and r["wrist_ok"])
            streak=streak+1 if gates else 0
            counterfactual=max(counterfactual,streak)
            prior_stamp=r["stamp"]
        ds[ep]=dict(max_streak=ref["longest_run"],intent_frame=ref["first_intent"],
                    batch_manual_near_counterfactual_streak=counterfactual,
                    anchor_frame=ref["expert_close"],contact_frame=ref["expert_contact"],
                    contact_vs_ann_mm=ref["contact_vs_manual_mm"],
                    geometry_open_precontact=len(geom),closest_open=closest(valid_open),
                    geometry_open_precontact_why=dict(Counter(r["why"] for r in geom)),
                    anchor_why=dict(Counter(r["why"] for r in anchor)),
                    all_why=dict(Counter(r["why"] for r in e)),
                    wrist_pass_precontact=sum(r["wrist_ok"] for r in pre),
                    head_pass_precontact=sum(r["over_ok"] for r in pre),
                    near12_open_precontact=sum(r["near12"] for r in valid_open),
                    near20_open_precontact=sum(r["near20"] for r in valid_open))
        g_all+=geom
        at_start+=anchor
        e_pre+=pre
        e_all+=e
    r_out={}
    for ep,rows in open_rows.items():
        ref=main["releases"][ep]
        for k in ("close","contact","lift"):
            first=next((r["frame"] for r in rows if r["confirmed_open_from_"+k]),None)
            assert first==(ref["from_"+k]["frame"] if ref["from_"+k] else None)
        expected=baseline[ref["group"]+"_carry"][ep]
        assert expected["first_open"]==ref["from_lift"]["frame"]
        assert expected["expert_release"]==ref["release"]
        r_out[ep]=ref
    def finite_med(vals):return round(statistics.median(vals),4) if vals else None
    def group(rows):
        box_noncenter=[r for r in rows if r["box"] is not None and not r["wrist_ok"]]
        return dict(n=len(rows),blocks=dict(Counter(r["why"] for r in rows)),
            overhead_pass=sum(r["over_ok"] for r in rows), wrist_pass=sum(r["wrist_ok"] for r in rows),
            no_box=sum(r["box"] is None for r in rows),
            box_noncenter_axes=dict(Counter(("x" if not r["wrist_x_ok"] else "")+
                ("depth" if not r["wrist_depth_ok"] else "") for r in box_noncenter)),
            overhead_gt45px=sum(r["overhead_error_px"]>45 for r in rows),
            median_overhead_error_px=finite_med([r["overhead_error_px"] for r in rows]))
    geom_miss=[r for r in g_all if not r["over_ok"]]
    prehead_pass=sum(v["head_pass_precontact"]>0 for v in ds.values())
    prewrist_pass=sum(v["wrist_pass_precontact"]>0 for v in ds.values())
    stage={}
    for k in ("close","contact","lift"):
        vals=[r["from_"+k] for r in r_out.values() if r["from_"+k]]
        stage[k]=dict(counts=dict(Counter(r["stage"] for r in vals)),
            range_from_release=[min(r["from_release"] for r in vals),max(r["from_release"] for r in vals)],
            range_seconds_before=[min(r["seconds_before_release"] for r in vals),max(r["seconds_before_release"] for r in vals)])
    return dict(close_episodes=ds, opening_episodes=r_out,
        total=dict(episodes=len(ds),never_both=sum(v["max_streak"]==0 for v in ds.values()),
            single_or_pair=sum(0<v["max_streak"]<3 for v in ds.values()),
            batch_manual_near_counterfactual_pass=sum(v["batch_manual_near_counterfactual_streak"]>=3 for v in ds.values()),
            any_geom=sum(v["geometry_open_precontact"]>0 for v in ds.values()),
            any_geom12=sum(v["near12_open_precontact"]>0 for v in ds.values()),
            any_geom20=sum(v["near20_open_precontact"]>0 for v in ds.values()),
            any_prehead_pass=prehead_pass,any_prewrist_pass=prewrist_pass,
            intent_frames=group(e_all),before_contact=group(e_pre),near_command=group(at_start),
            near_actual_with_open_jaw=group(g_all),near_actual_head_fail=group(geom_miss),
            opening_stages=stage))


if __name__=="__main__":
    old=Path(sys.argv[1])
    cb=read("carry.json",old)["outcomes"]
    baseline={"archive":read("replay_archive.json",old)}
    for g in ("archive","regression"):
        baseline[g+"_carry"]=cb[g]
    summary=audit(read("frame_close_private.json"),read("frame_open_private.json"),read("outcomes.json"),baseline)
    (HERE/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8",newline="\n")
    print(json.dumps(summary["total"],indent=2))
