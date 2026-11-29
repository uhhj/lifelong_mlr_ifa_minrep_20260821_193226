"""Read the frozen binary-head runs and trace frame-level causes on the same B1 archives."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import sys

import cv2
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
PRIVATE=Path(sys.argv[8])
sys.path.insert(0,str(PRIVATE))
import grip_replay as replay
from train import GripHead, archived_inputs, read, sha


def write(name,doc):
    import json
    path=HERE/name
    tmp=path.with_suffix(".partial")
    tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def unique_groups(rows, criteria):
    a=Counter()
    for r in rows:
        if criteria(r):
            a[r["why"]]+=1
    return dict(a)


def sequence_summary(raw):
    used=[r for r in raw if r["evaluated"]]
    near=[r for r in used if -8<=r["dc"]<=8]
    geom=[r for r in near if r["near8"]]
    before=[r for r in used if r["frame"]<=r["contact"] and r["intent"]]
    best=max((r["streak"] for r in used),default=0)
    geoc=sum(r["near8"] for r in before)
    if best:
        primary="insufficient_run"
    elif geoc:
        primary="no_visual_at_known_pose"
    else:
        primary="no_confirmed_geometry"
    return dict(
        primary=primary, ready=len(raw), evaluated=len(used), longest_run=best,
        counts_full=unique_groups(used, lambda r:r["intent"]),
        counts_precontact=unique_groups(before, lambda r:True),
        counts_near_start=unique_groups(near, lambda r:r["intent"]),
        counts_geometric=unique_groups(geom, lambda r:r["intent"]),
        visual_aligned_total=sum(r["aligned"] for r in used),
        wrist_box_total=sum(r["why"] not in ("both_missing","wrist_missing") for r in used),
        geometry_precontact={k:sum(r[k] for r in before) for k in ("near8","near12","near20")},
        geometry_start={k:sum(r[k] for r in near) for k in ("near8","near12","near20")},
        geometry_true_wrist_false=sum(r["near8"] and not r["wrist_ok"] for r in before),
        geometry_true_over_false=sum(r["near8"] and not r["over_ok"] for r in before),
        near_copy=next((r for r in raw if r["dc"]==0),None),
        last_precontact=next((r for r in reversed(raw) if r["frame"]==r["contact"]),None),
        aligned_frames=[r["dc"] for r in used if r["aligned"]],
    )


def close_trace(inp,m,head,rec,placement,detector,prior,annotation):
    valid,stamps,qs,_,pose,_,contact,goal=inp.recorded(rec,m)
    assert len(valid)==len(rec["rows"])
    c=prior["close"]
    assert c is not None
    rows=[]
    from b1_alignment_gate import OVERHEAD_TOLERANCE_MM,wrist_centered
    real=replay.GateReplay.step
    manual=np.asarray(annotation)
    def audit(self,frame,stamp,qwidth,measured_width,xyz,vision,plan,recorded_intent=None):
        out=real(self,frame,stamp,qwidth,measured_width,xyz,vision,plan,recorded_intent)
        if not self.binary:
            return out
        assert out is None
        evaluated=vision["block_uv"] is not None and vision["distance_mm"] is not None
        g=float(np.linalg.norm(pose[frame,:2]-goal))
        dz=float(pose[frame,2]-pose[contact,2])
        visual_map_distance=float(np.linalg.norm(pose[frame,:2]-rec["visual_goal"]))
        wrist=vision["wrist_box"]
        over=bool(evaluated and vision["distance_mm"]<=OVERHEAD_TOLERANCE_MM)
        wrist_ok=bool(wrist_centered(wrist,qwidth))
        why="pass"
        if not evaluated:
            why="not_evaluated"
        elif wrist is None:
            why="wrist_missing" if over else "both_missing"
        elif not wrist_ok:
            why="wrist_rejected" if over else "both_rejected"
        elif not over:
            why="overhead_only"
        assert (why=="pass")==vision["aligned"]
        part={}
        if wrist is not None:
            x,y,w,h=wrist
            lateral=(x+w/2)-355
            margin=max(0.,(qwidth-35.)/2-2.)*w/35.
            part=dict(wrist_x_ok=bool(margin>0 and abs(lateral)<=min(42.,margin)),
                      wrist_depth_ok=bool(276<=y<=372 and y+h>=405),
                      wrist_center_delta_px=round(lateral,4))
        rows.append(dict(frame=frame,dc=frame-c,contact=contact,stamp=stamp,intent=self.close.detector.fired,
            evaluated=evaluated,aligned=bool(vision["aligned"]),streak=self.gate.aligned_ticks,
            over_ok=over,wrist_ok=wrist_ok,why=why,box=None if wrist is None else [float(v) for v in wrist],
            wood_uv=None if not evaluated else [float(x) for x in vision["block_uv"]],
            overhead_error_px=None if not evaluated else
                round(float(np.linalg.norm(np.asarray(vision["block_uv"])-manual)),5),
            estimated_gap_mm=None if not evaluated else round(float(vision["distance_mm"]),5),
            calibrated_gap_mm=round(visual_map_distance,5),expert_gap_mm=round(g,5), z_contact_delta_mm=round(dz,5),
            near8=bool(g<=8 and abs(dz)<=8),near12=bool(g<=12 and abs(dz)<=12),
            near20=bool(g<=20 and abs(dz)<=12), opening_mm=round(qwidth,5),**part))
        return out
    with patch.object(replay.GateReplay,"step",audit):
        result=replay.demo_replay(inp,m,head,rec,placement,detector)
    assert result==prior
    ans=sequence_summary(rows)
    ans.update(expert_close=c,expert_contact=contact, first_intent=prior["binary"]["intent"],
               old_first_intent=prior["original"]["intent"],
               contact_vs_manual_mm=round(float(np.linalg.norm(goal-rec["visual_goal"])),5))
    return ans,rows


class CarryReader:
    """Read the same per-frame frozen jaw bits, then place them on the expert motion timeline."""
    def __init__(self,inp,m,head,detector,placement):
        self.ip=inp
        self.m=m
        self.h=head
        self.detector=detector
        self.placement=placement

    def run(self,rec,prior,expected):
        from b1_placement import PLACE_XYZ_MM,PLACE_RADIUS_MM,PLACE_HEIGHT_MM
        seq=rec["rows"]
        valid=np.array([self.ip.rp.valid(r) for r in seq])
        fb=np.array([self.ip.rp.at(r,"feedback") if ok else [0.]*7 for r,ok in zip(seq,valid)])
        stamps=np.array([r["sample_monotonic_ns"] for r in seq],dtype=np.int64)
        release=expected["expert_release"]
        lift=expected["expert_lift"]
        close=prior["close"]
        until=release-1
        frames=self.ip.episode_arrays(rec,until+1)[0]
        pose=self.ip.xyz(self.m,fb)
        closed=valid & (fb[:,6]<=49.)
        candidates=np.flatnonzero(np.lib.stride_tricks.sliding_window_view(closed,3).all(1))
        contact=min(int(i) for i in candidates if i>=prior["confirmed_close"] and i<release)
        center=np.asarray(PLACE_XYZ_MM)
        xy=np.linalg.norm(pose[:,:2]-center[:2],axis=1)
        height=pose[:,2]-center[2]
        inside=(xy<=PLACE_RADIUS_MM) & (abs(height)<=PLACE_HEIGHT_MM) & valid
        dishxy=np.flatnonzero(valid & (xy<=PLACE_RADIUS_MM) & (np.arange(len(seq))>=lift))
        dishxyz=np.flatnonzero(inside & (np.arange(len(seq))>=lift))
        def first(vec):return int(vec[0]) if len(vec) else None
        slots=[i for i in range(max(7,close),release) if valid[i-7:i+1].all()
                and np.all((np.diff(stamps[i-7:i+1])>0) & (np.diff(stamps[i-7:i+1])<=70_000_000))]
        # Use the same frozen observation and state normalization as the head trainer.
        bits=[]
        from train import stack_features,feature_frame
        use=np.unique((np.array(slots)[:,None]+np.arange(-7,1)).ravel())
        enc=[]
        ids=torch.as_tensor(use,device="cuda")
        for ix in ids.split(64):
            a=[frames.x[k][ix].float().div_(255) for k in ("head_camera","wrist_camera")]
            enc.append(feature_frame(self.m.model,*a,frames.x["state"][ix]))
        hists=np.searchsorted(use,np.array(slots)[:,None]+np.arange(-7,1))
        pred=self.h(stack_features(self.m.model,torch.cat(enc),frames.x["state"][ids],
                 torch.as_tensor(hists,device="cuda"))).sigmoid().cpu().numpy()
        full=replay.BinaryVote(self.detector,False,False)
        grasped=replay.BinaryVote(self.detector,False,False)
        lifted=replay.BinaryVote(self.detector,False,False)
        tracker=[None,None,None]
        earliest_slot0=None
        traces=[]
        for i,a in zip(slots,pred):
            plan=a>=0.5
            if i>=contact and not plan[0] and earliest_slot0 is None:
                earliest_slot0=i
            flags=[]
            for j,(start,vote) in enumerate(zip((close,contact,lift),(full,grasped,lifted))):
                fired=bool(i>=start and vote.update(int(stamps[i]),plan))
                if fired and tracker[j] is None:
                    tracker[j]=i
                flags.append(fired)
            traces.append(dict(frame=i,from_release=i-release,p_open0=round(float(1-a[0]),6),
                confirmed_open_from_close=flags[0],confirmed_open_from_contact=flags[1],
                confirmed_open_from_lift=flags[2],z=round(float(pose[i,2]),4),
                height_lift_mm=round(float(pose[i,2]-pose[contact,2]),4),
                dish_xy_mm=round(float(xy[i]),4),dish_z_mm=round(float(height[i]),4),
                jaw_mm=round(float(fb[i,6]),3)))
        assert tracker[2]==expected["first_open"],(tracker,expected)
        def point(i):
            if i is None:return None
            centered=(max(0,i-3), min(len(seq)-1,i+3))
            dz=float(pose[centered[1],2]-pose[centered[0],2])
            dxy=float(np.linalg.norm(pose[centered[1],:2]-pose[centered[0],:2]))
            if i<contact:stage="closing"
            elif i<lift:stage="before_lift15"
            elif xy[i]<=PLACE_RADIUS_MM:
                stage="in_dish_band" if inside[i] else "over_dish"
            elif dz>=3.:stage="rising_outside_dish"
            else:stage="transport_outside_dish"
            return dict(stage=stage,frame=i,from_release=i-release, from_lift=i-lift,
                        seconds_before_release=round(float(stamps[release]-stamps[i])/1e9,4),
                        dish_xy_mm=round(float(xy[i]),3),dish_z_mm=round(float(height[i]),3),
                        local_dz_mm=round(dz,3),local_dxy_mm=round(dxy,3),
                        jaw_mm=round(float(fb[i,6]),3),relative_height_mm=round(float(pose[i,2]-pose[contact,2]),3))
        return dict(expert_close=close,contact=contact,lift=lift,release=release,dish_xy=first(dishxy),
            dish_xyz=first(dishxyz),first_slot0=point(earliest_slot0),from_close=point(tracker[0]),
            from_contact=point(tracker[1]),from_lift=point(tracker[2])),traces


def tile(inp,rec,j,episode,desc,wrist):
    image=inp.rp.imaging(rec,j,"wrist" if wrist else "overhead")
    height,width=image.shape[:2]
    max_w=320
    img=cv2.resize(image,(max_w,int(height*max_w/width)))
    cv2.putText(img,f"{episode[9:15]} {desc}",(3,15),cv2.FONT_HERSHEY_SIMPLEX,.47,(0,0,0),2,cv2.LINE_AA)
    cv2.putText(img,f"{episode[9:15]} {desc}",(3,15),cv2.FONT_HERSHEY_SIMPLEX,.47,(255,255,255),1,cv2.LINE_AA)
    return img


@torch.inference_mode()
def run():
    inp=archived_inputs()
    _,m,_=inp.init()
    prior=read(PRIVATE/"metrics.json")
    training=read(PRIVATE/"training.json")
    arms=prior["archived_guard_sha256"]
    assert all(sha(inp.live/f)==v for f,v in arms.items())
    guard=inp.live/"b1_alignment_gate.py"
    gate_hash=sha(guard)
    assert sha(PRIVATE/"gripper_head.pt")==prior["head_sha256"]==training["head_sha256"]
    saved=torch.load(PRIVATE/"gripper_head.pt",map_location="cpu",weights_only=True)
    assert saved["arm_checkpoint"]==prior["arm_sha256"]
    head=GripHead(saved["input_dim"]).cuda().eval()
    head.load_state_dict(saved["head"],strict=True)
    detector=replay.legacy_intent(inp.live/"runner.py")
    from b1_placement import B1Placement
    carry=read(PRIVATE/"carry.json")
    selected={g:{e:r for e,r in rr.items() if r["first_open"] is not None and r["expert_release"]-r["first_open"]>8}
              for g,rr in carry["outcomes"].items() if g!="train"}
    assert {g:len(rr) for g,rr in selected.items()}=={"regression":2,"archive":8}
    annot={r["ep"]:r["label"] for r in read(inp.edge/"diag.json")["test"]}
    releases={}
    records={}
    all_close={}
    all_carry={}
    contact_boards=[]
    carry_boards=[]
    for g in ("archive","regression"):
        previous=read(PRIVATE/f"replay_{g}.json")
        for ep,rec in inp.subjects(g):
            if g=="archive":
                records[ep],all_close[ep]=close_trace(inp,m,head,rec,B1Placement,detector,previous[ep],annot[ep])
                item=records[ep]
                j=item["expert_close"]
                k=item["expert_contact"]
                imgs=[tile(inp,rec,j,ep,"at close cmd",True),tile(inp,rec,k,ep,"at grip feedback",True),
                      tile(inp,rec,k,ep,"overhead",False)]
                contact_boards.append(np.hstack(imgs))
            if ep in selected[g]:
                out,rows=CarryReader(inp,m,head,detector,B1Placement).run(rec,previous[ep],selected[g][ep])
                releases[ep]=dict(group=g,**out)
                all_carry[ep]=rows
                lift=out["from_lift"]["frame"]
                imgs=[tile(inp,rec,lift,ep,"first open wrist",True),tile(inp,rec,lift,ep,"first open overhead",False),
                      tile(inp,rec,out["release"],ep,"expert release",False)]
                carry_boards.append(np.hstack(imgs))
            if g=="archive":
                print(g,ep,records[ep]["primary"],flush=True)
            elif ep in selected[g]:
                print(g,ep,"opening",flush=True)
    assert len(records)==20 and len(releases)==10
    assert arms=={f:sha(inp.live/f) for f in arms} and sha(guard)==gate_hash
    write("frame_close_private.json",all_close)
    write("frame_open_private.json",all_carry)
    for tag,img in (("contact",contact_boards),("release",carry_boards)):
        for j in range(0,len(img),5):
            assert cv2.imwrite(str(HERE/f"{tag}_{j//5}.jpg"),np.vstack(img[j:j+5]))
    write("outcomes.json",dict(episodes=records,releases=releases, head=prior["head_sha256"],
        arm=prior["arm_sha256"],guard={**arms,"b1_alignment_gate.py":gate_hash}))
    print("FRAME_REVIEW_FINISHED",flush=True)


if __name__=="__main__":
    run()
