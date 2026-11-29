"""Replay both jaw policies through the archived on-site gate, entirely in memory."""
import ast
from collections import deque
import math
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

from train import (ARM, HERE, MANIFEST, GripHead, archived_inputs, labels, read, sha,
                   stack_features, write)

TOLERANCE = 8


def legacy_intent(path):
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="GraspIntent")
    scope = {}
    exec(compile(ast.Module([cls],type_ignores=[]),str(path),"exec"),scope)
    return scope["GraspIntent"]


class BinaryVote:
    def __init__(self, detector, desired, latch):
        self.factory = detector
        self.detector = detector()
        self.desired = desired
        self.latch = latch

    def update(self, stamp, bits):
        reaches = bits == self.desired
        if not self.latch and (not reaches.any() or not
            (self.detector.last_stamp is not None and 0 < stamp-self.detector.last_stamp <= 70_000_000)):
            self.detector = self.factory()
        # Use the same on-site vote timing. These are detector tokens, never device widths.
        self.detector.observe(stamp,0.,stamp,np.where(reaches,-9.,0.))
        return self.detector.fired


class GateReplay:
    def __init__(self, placement, detector, binary):
        self.gate = placement()
        self.binary = binary
        self.close = BinaryVote(detector,True,True) if binary else detector()
        self.release = BinaryVote(detector,False,False) if binary else None
        self.first_intent = self.first_close = self.first_release = self.first_carry = None
        self.first_gate_release = None

    def step(self, frame, stamp, qwidth, measured_width, xyz, vision, plan, recorded_intent=None):
        if self.binary:
            wants_close = self.close.update(stamp,plan) if self.gate.phase=="approach" else False
            wants_open = self.release.update(stamp,plan) if self.gate.phase=="carrying" else False
        else:
            if recorded_intent is None:
                self.close.observe(stamp,qwidth,stamp,plan)
                wants_close = self.close.fired
            else:
                wants_close = recorded_intent
            wants_open = True
        if wants_close and self.first_intent is None:
            self.first_intent=frame
        phase = self.gate.phase
        goal = self.gate.next_goal(stamp,wants_close,xyz,measured_width,vision=vision)
        if goal == 60:
            if self.first_gate_release is None:
                self.first_gate_release=frame
            if not wants_open:
                # The archived gate reached its release transition. Retain its
                # observations/dwell and require the head's permission on a later tick.
                assert phase == "carrying"
                self.gate.phase = phase
                goal = None
        if goal == 35:
            assert self.first_close is None
            self.first_close=frame
        if self.gate.phase in ("carrying","released") and self.first_carry is None:
            self.first_carry=frame
        if goal == 60:
            assert self.first_release is None
            self.first_release=frame
        return goal

    def outcome(self):
        return dict(intent=self.first_intent,close=self.first_close,release=self.first_release,
                    carry=self.first_carry,gate_release=self.first_gate_release)


def small_state(station, head, encoded, qs):
    f = torch.cat(encoded,dim=0)
    s = torch.as_tensor(np.asarray(qs),dtype=torch.float32,device="cuda")
    x = stack_features(station.model,f,s,torch.arange(8,device="cuda")[None])
    out = head(x)[0]
    assert torch.isfinite(out).all()
    return out.ge(0).cpu().numpy()


def demo_replay(inp, m, head, rec, placement, detector):
    seq = rec["rows"]
    stamp_vec = np.array([r["sample_monotonic_ns"] for r in seq],dtype=np.int64)
    widths = np.array([inp.rp.at(r,"target")[6] if inp.rp.valid(r) else np.nan for r in seq],dtype=np.float32)
    _, reference = labels(widths,stamp_vec)
    c = reference["confirmed_close"] if reference["confirmed_close"] is not None else reference["cross55"]
    # The recorded visual close gate is only meaningful until contact and lift.
    horizon = min(len(seq)-1,(c if c is not None else 7)+24)
    inp.rp.reset(m)
    base = GateReplay(placement,detector,False)
    new = GateReplay(placement,detector,True)
    release_vote = BinaryVote(detector,False,False)
    first_raw_release = None
    eligible_carry_frames = 0
    ready = 0
    for i,row in enumerate(seq):
        if not inp.rp.valid(row):
            inp.rp.reset(m)
            continue
        stamp = int(stamp_vec[i])
        q = inp.rp.at(row,"feedback")
        prev = inp.rp.at(seq[i-1],"target") if i and inp.rp.valid(seq[i-1]) else q
        views = [inp.rp.imaging(rec,i,k) for k in ("overhead","wrist")]
        phase = "approach" if i<=horizon else "carrying"
        inp.visual_step(m,views,stamp,q,prev,phase)
        if not m.trace["ready"]:
            continue
        ready+=1
        plan = small_state(m,head,[f for f,_ in m.features],[q0 for _,q0 in m.history])
        args = (i,stamp,q[6],q[6],inp.xyz(m,q),m.visual)
        base.step(*args,m.intent_widths)
        new.step(*args,plan)
        lo,hi = reference["confirmed_close"],reference["release"]
        if lo is not None and hi is not None and lo<=i<hi:
            eligible_carry_frames+=1
            if release_vote.update(stamp,plan) and first_raw_release is None:
                first_raw_release=i
    return dict(**reference, ready_frames=ready, raw_open_in_expert_carry=first_raw_release,
                eligible_carry_frames=eligible_carry_frames, original=base.outcome(), binary=new.outcome())


def field_replay(inp, m, head, placement, detector, name, ident):
    folder = inp.work/"policy_runs"/name
    log = folder.with_suffix(".jsonl")
    rows = inp.rp.lines(log)
    assert rows[0]["policy"]["sha256"] == ident["field"]
    start = next(r["mono_ns"] for r in rows if r["event"]=="gripper_stable")
    stop = next(r["stop_requested_ns"] for r in rows if r["event"]=="pika_stop_trace")
    tx = [r for r in rows if r.get("mode")=="execute" and r.get("sent")]
    assert tx and all(start<=r["stamp"]<stop for r in tx)
    records = inp.rp.lines(folder/"inputs.jsonl")
    images = {r["stamp"]:r for r in records}
    frames = {r["stamp"]:i for i,r in enumerate(tx)}
    encoded = {}
    def frame_feature(t):
        if t not in encoded:
            r=images[t]
            image=cv2.imread(str(folder/r["images"]["model"]))
            assert image.shape==(480,1280,3)
            half=[image[:,:640],image[:,640:]]
            rgb=m.prepare_views(half)
            # Same conversion, padding and interpolation as the archived model.
            from ode_live import prepare_views
            pixels=prepare_views([cv2.cvtColor(x,cv2.COLOR_RGB2BGR) for x in rgb])
            feature,_=m.encode_frame(pixels,r["q"])
            encoded[t]=feature
        return encoded[t]
    past = GateReplay(placement,detector,False)
    new = GateReplay(placement,detector,True)
    streak=longest=0
    last=None
    for sample in records:
        t=sample["stamp"]
        if not(start<=t<stop) or sample["mode_at_query"]!="execute":
            continue
        hist=sample["history"]
        if len(hist)!=8 or not all(s in images for s in hist):
            assert t not in frames
            continue
        plan=small_state(m,head,[frame_feature(s) for s in hist],[images[s]["q"] for s in hist])
        if t not in frames:
            # The archived query was scored but the dispatch path did not admit it.
            if new.gate.phase=="approach":
                new.close.update(t,plan)
            elif new.gate.phase=="carrying":
                new.release.update(t,plan)
            continue
        i=frames[t]
        r=tx[i]
        assert r["q"]==sample["q"]
        vision=r["grasp_alignment"]
        args=(i,t,r["q"][6],r["measured_at_send"][6],r["tip_xyz_mm"],vision)
        expected=past.step(*args,(),recorded_intent=r["close_intent"])
        assert expected==r["pika_target_mm"] and past.gate.phase==r["gripper_phase"], (name,i)
        new.step(*args,plan)
        streak=(streak+1 if last is not None and t-last<=50_000_000 else 1) if vision["aligned"] else 0
        longest=max(longest,streak)
        last=t
    elapsed=[round((r["stamp"]-start)/1e6,3) for r in tx]
    return dict(frames=len(tx),longest_aligned=longest,
                cutoff_ms=round((stop-start)/1e6,3), original=past.outcome(),binary=new.outcome(),
                event_ms={label:{k:elapsed[v] if v is not None else None for k,v in out.outcome().items()}
                          for label,out in (("original",past),("binary",new))},
                log_sha256=sha(log),inputs_sha256=sha(folder/"inputs.jsonl"))


def distribution(values):
    if not values:
        return None
    return dict(n=len(values),median=float(np.median(values)),minimum=int(min(values)),
                maximum=int(max(values)))


def summary(rows):
    close=[r for r in rows if r["close"] is not None]
    release=[r for r in rows if r["release"] is not None]
    report={"episodes":len(rows),"close_truth":len(close),"release_truth":len(release)}
    for variant in ("original","binary"):
        d={}
        for event, cohort in [("intent",close),("close",close),("release",release)]:
            reference="close" if event=="intent" else event
            offsets=[r[variant][event]-r[reference] for r in cohort if r[variant][event] is not None]
            early=sum(x < -TOLERANCE for x in offsets)
            d[event]=dict(within=sum(abs(x)<=TOLERANCE for x in offsets),early=early,
                          any_earlier=sum(x < 0 for x in offsets),
                          late=sum(x>TOLERANCE for x in offsets),absent=len(cohort)-len(offsets),
                          offset_frames=distribution(offsets))
        d["release"]["among_reached_carry"]=sum(r[variant]["carry"] is not None for r in release)
        d["release"]["geometry_allowed"]=sum(r[variant]["gate_release"] is not None for r in release)
        report[variant]=d
    report["paired_difference_frames"]={}
    for k in ("intent","close","release"):
        cohort=release if k=="release" else close
        report["paired_difference_frames"][k]=distribution([
            r["binary"][k]-r["original"][k] for r in cohort
            if r["binary"][k] is not None and r["original"][k] is not None])
    observable=[r for r in release if r["eligible_carry_frames"]>0]
    predicted=[r["raw_open_in_expert_carry"]-r["release"] for r in observable
               if r["raw_open_in_expert_carry"] is not None]
    report["binary_open_during_expert_carry"]=dict(episodes=len(observable),any_earlier=len(predicted),
        early_over_8=sum(x < -TOLERANCE for x in predicted),offset_frames=distribution(predicted))
    return report


@torch.inference_mode()
def evaluate():
    inp = archived_inputs()
    _,m,_=inp.init()
    m.model.requires_grad_(False).eval()
    ident=read(inp.last/"identity_check.json")
    live=inp.live
    checks={f:sha(live/f) for f in ("runner.py","b1_placement.py","ode_wrist_alignment.py","bus.py")}
    assert all(ident["files"][f]==v for f,v in checks.items())
    detector=legacy_intent(live/"runner.py")
    from b1_placement import B1Placement
    model_file=HERE/"gripper_head.pt"
    trained=read(HERE/"training.json")
    saved=torch.load(model_file,map_location="cpu",weights_only=True)
    assert sha(model_file)==trained["head_sha256"]
    assert saved["manifest"]==MANIFEST and ident["ode"]==saved["arm_checkpoint"]==ARM
    head=GripHead(saved["input_dim"]).cuda().eval()
    head.load_state_dict(saved["head"],strict=True)
    paths=read(inp.root/"selection.json")
    train_ids=set(paths["selected_ids"])
    assert len(train_ids)==50
    groups={}
    for group in ("train","regression","archive"):
        if group=="train":
            recs=[]
            for r in paths["ranking"]:
                if r["id"] not in train_ids:
                    continue
                folder=inp.work/"batches/B1_20261123"/r["source"]
                assert sha(folder/"alignment.jsonl")==r["alignment_sha256"]
                recs.append((r["id"],inp.rp.load_record(folder,r["first"])))
        else:
            recs=list(inp.subjects(group))
            assert not train_ids.intersection(e for e,_ in recs)
        out={}
        for ep,rec in recs:
            out[ep]=demo_replay(inp,m,head,rec,B1Placement,detector)
            if group=="train":
                assert out[ep]["close"]==trained["labels"][ep]["close"]
                assert out[ep]["release"]==trained["labels"][ep]["release"], (ep,out[ep]["release"],trained["labels"][ep]["release"])
            if len(out)%8==0:
                print(group,len(out),len(recs),flush=True)
        groups[group]=out
        write(f"replay_{group}.json",out)
    assert [len(groups[g]) for g in ("train","regression","archive")]==[50,32,20]
    # Reproduce the published baseline 40/48 result using its original crossing anchor.
    old=[r for r in groups["train"].values() if r["cross55"] is not None]
    baseline_at_55=sum(r["original"]["close"] is not None and
                       abs(r["original"]["close"]-r["cross55"])<=8 for r in old)
    assert (len(old),baseline_at_55)==(48,40), (len(old),baseline_at_55)
    field={}
    for name in sys.argv[8:]:
        field[name]=field_replay(inp,m,head,B1Placement,detector,name,ident)
        print("field",name,flush=True)
    assert len(field)==3
    assert checks=={f:sha(live/f) for f in checks}
    out={k:summary(list(rows.values())) for k,rows in groups.items()}
    out["heldout"]=summary(list(groups["regression"].values())+list(groups["archive"].values()))
    write("field.json",field)
    write("metrics.json",dict(tolerance_frames=TOLERANCE, arm_sha256=ARM,head_sha256=sha(model_file),
                              archived_guard_sha256=checks,prior_close_window_55=[baseline_at_55,len(old)],groups=out,field=field))
    print("REPLAY_FINISHED",flush=True)


if __name__=="__main__":
    evaluate()
