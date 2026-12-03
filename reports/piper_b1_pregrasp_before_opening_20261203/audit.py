"""Measure recorded pre-fault approach frames and expert grasp landmarks. File input only."""
import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import sys

import cv2
import numpy as np

# Native 640 x 480 overhead views. Seeds restrict the detector to the visually
# reviewed wood on the yellow/red boundary; no end-effector coordinates are used.
RUNS = {"215921": (228, 323), "223609": (228, 327), "224036": (228, 324),
        "224134": (222, 327), "231307": (222, 319)}
BJ = timezone(timedelta(hours=8))


def read(p):
    return json.loads(p.read_bytes())


def rows(p):
    return [json.loads(line) for line in p.open("rb")]


def stats(a):
    return dict(zip(("min","p10","p25","median","p75","p90","max"),
                    (round(float(x),2) for x in np.percentile(a,[0,10,25,50,75,90,100]))))


def rounded(a):
    return np.asarray(a).round(2).tolist()


def get_camera_time(r):
    return max(c["host_monotonic_ns"] for c in r["cameras"].values())


def timestamp(s):
    sec,frac=s.split(".")
    return int(sec)*10**9+int(frac.ljust(9,"0"))


def can_marker(pair,stop):
    wall,mono=map(int,(pair/"timeline.txt").read_text().split()[:2])
    for line in (pair/"can.log").open():
        if "2A8#" not in line: continue
        t=timestamp(line.split()[0][1:-1])-wall+mono
        if t>stop: break
        if t>=stop-75_000_000:
            value=int.from_bytes(bytes.fromhex(line.split("#")[-1].strip())[4:6],"big",signed=True)
            if value>300: return t
    raise ValueError("CAN marker missing")


def center_from_labels(uv,valid,start,close):
    sample=uv[start:close+1][valid[start:close+1]]
    if len(sample)<3: return None
    sample=(sample+.5)*5.0-.5-[0.,80.]
    med=np.median(sample,axis=0)
    if np.percentile(np.linalg.norm(sample-med,axis=1),90)>7: return None
    return med


def field(path,workspace,tip_position,table,visible_square,save):
    trace=rows(path/"pika.jsonl"); main=rows(path.with_suffix(".jsonl"))
    stop=next(r["mono_ns"] for r in trace if r["event"]=="stop_requested")
    usb=min(v["rx_ns"] for r in trace for v in r.get("frames",[])
            if stop-75_000_000<=v["rx_ns"]<stop and v["current_ma"]>300)
    run=path.name[9:15]; marker=usb; can=None
    if run!="215921":
        key="230944" if run=="231307" else "223729"
        pair=next((workspace.parent/"diagnostics/pika_usb_evidence").glob("pair_20261202_"+key+"*"))
        can=can_marker(pair,stop);marker=min(usb,can)
    input_rows=[r for r in rows(path/"inputs.jsonl") if r["mode_at_query"]=="execute"
        and max(get_camera_time(r),max(r['feedback_ns'].values()))<marker]
    assert input_rows
    all_tips=tip_position([r["q"] for r in input_rows])
    detections=[]
    images=[]
    for j,r in enumerate(input_rows):
        im=cv2.imread(str(path/r["images"]["scene"]))
        assert im.shape==(480,1280,3)
        if r is input_rows[-1] and save: cv2.imwrite(str(save/(run+"_last.png")),im)
        wood=visible_square(im[:,:640],np.array(RUNS[run]))
        if wood is not None: detections.append((j,wood))
        images.append(im)
    if not detections:
        anchor=None
    else:
        pts=np.asarray([v for _,v in detections]);anchor=np.median(pts,axis=0)
    z=all_tips[:,2]
    low_ids=np.flatnonzero((z>=-12.7895)&(z<=18.5805))
    if save:
        for k in low_ids:
            cv2.imwrite(str(save/(run+"_low_%03d.png"%k)),images[k][:,640:])
    last=input_rows[-1]
    cmds=[r["goal_mm"] for r in trace if r["event"]=="pika_target_write_end" and r["mono_ns"]<marker]
    close_model=[r['p'][6] for r in input_rows if r['predicted_ns']<marker]
    out=dict(run=run,session=path.name,usb_before_stop_ms=round((stop-usb)/1e6,3),
             can_before_stop_ms=round((stop-can)/1e6,3) if can else None,
             marker_ns=marker,stamp=last["stamp"],camera_lead_ms={k:round((marker-v["host_monotonic_ns"])/1e6,3)
             for k,v in last['cameras'].items()},joint_lead_ms=round((marker-last['feedback_ns']['joint_last_ns'])/1e6,3),
             premarker_images=len(input_rows),tip_xyz_mm=rounded(all_tips[-1]),minimum_z_mm=round(float(min(z)),2),
             low_frames=len(low_ids),low_span_s=round((input_rows[low_ids[-1]]["stamp"]-input_rows[low_ids[0]]["stamp"])/1e9,4) if len(low_ids) else 0,
             current_width_before_marker=round(last["q"][6],2),last_sent_width=round(cmds[-1],2),
             minimum_sent_width=round(min(cmds),2),min_predicted=round(min(close_model),2),
             detection_count=len(detections),anchor_uv=rounded(anchor) if anchor is not None else None)
    if anchor is not None:
        target=np.r_[anchor,1.]@table
        err=np.linalg.norm(all_tips[:,:2]-target,axis=1)
        out.update(raw_xy_residual=rounded(all_tips[-1,:2]-target),raw_xy_mm=round(float(err[-1]),2),
                   nearest_raw_xy_mm=round(float(err.min()),2),anchor_spread_p90_px=round(float(np.percentile(
                       np.linalg.norm(pts-anchor,axis=1),90)),2),
                   detection_frame_range=[detections[0][0],detections[-1][0]])
        if save:
            im=images[detections[len(detections)//2][0]][:,:640].copy()
            cv2.circle(im,tuple(np.round(anchor).astype(int)),19,(0,255,0),1)
            cv2.imwrite(str(save/(run+"_anchor.jpg")),im)
    return out


def analyze(work,save):
    station=work/"piper_test_console_pika_b1_full_v1"
    sys.path.insert(0,str(station))
    from overhead_track import visible_square
    fk_file=work/"offline_diagnostics/b1_spatial_ablation_20261121_2034/fit_gripper.py"
    sys.path.insert(0,str(fk_file.parent))
    from fit_gripper import flange
    profile=read(station/"profiles.json")["B1-pure-ode74-20261202"]
    cfg=profile["safety_envelope"]
    assert hashlib.sha256(fk_file.read_bytes()).hexdigest()==cfg["geometry_sha256"]
    def tcp(q):
        pose=flange(np.rad2deg(np.array(q,dtype=float)[...,:6]))
        return pose[...,:3,3]+pose[...,:3,:3]@np.asarray(cfg['flange_tip_mm'])
    table=np.array(read(station/"b1_coupled_calibration.json")["overhead_matrix"])
    cache=work/profile["dataset"]; meta=read(cache/"metadata.json")
    assert meta['manifest_sha256']==profile['manifest'] and len(meta['episodes'])==74
    state=np.load(cache/"state.npy",mmap_mode="r");command=np.load(cache/"command.npy",mmap_mode="r")
    ts=np.load(cache/"stamps_ns.npy",mmap_mode="r")
    with np.load(cache.parent/"supervision.npz") as sup:
        labels=sup["overhead_uv"][:,0];valid=sup["overhead_valid"][:,0]
    successes=[]
    for ep in meta["episodes"]:
        a,b=ep['start'],ep['stop']; widths=command[a:b,6]
        crossings=np.flatnonzero((widths[:-1]>55)&(widths[1:]<=55))
        if not len(crossings):continue
        i=a+int(crossings[0])+1;z=tcp(state[i]);uv=center_from_labels(labels,valid,a,i)
        # Locate the beginning of the same sustained closing stroke before it crosses 55 mm.
        # At each step require at least 0.8 mm of closure over the next two intervals.
        first=i
        while first>a and first>i-30:
            prev=first-1
            if command[prev,6]-command[min(i,prev+2),6]<.8 or command[first,6]-command[prev,6]>.5:break
            first-=1
        # Use the first sample carrying the closing change rather than the last plateau sample.
        onset=min(i,first+1)
        onset_z=float(tcp(state[onset])[2])
        item=dict(id=ep['id'],z=float(z[2]),xyz=z.tolist(),raw_xy_residual=None,anchor_uv=None)
        item.update(stroke_z=onset_z,lead_frames=i-onset)
        if uv is not None:
            item.update(raw_xy_residual=(z[:2]-np.r_[uv,1.]@table).tolist(),anchor_uv=uv.tolist())
        if save:
            cap=work/'recordings'/ep['id']/'episode0/camera/color'
            for role in ('overhead','wrist'):
                files=sorted((cap/role).glob('*.jpg')); p=min(files,key=lambda p:abs(float(p.stem)-ts[i]/1e9))
                assert abs(float(p.stem)-ts[i]/1e9)<.001
                im=cv2.imread(str(p)); cv2.imwrite(str(save/(ep['id']+'_'+role+'.jpg')),im)
                if role=='wrist' and ep['id'].startswith('20261202'):
                    earlier=min(files,key=lambda p:abs(float(p.stem)-ts[onset]/1e9))
                    assert abs(float(earlier.stem)-ts[onset]/1e9)<.001
                    cv2.imwrite(str(save/(ep['id']+'_stroke.jpg')),cv2.imread(str(earlier)))
        successes.append(item)
    z=[r['z'] for r in successes]
    result=dict(expert_height=stats(z),stroke_start_height=stats([r['stroke_z'] for r in successes]),
                stroke_lead_frames=stats([r['lead_frames'] for r in successes]),expert_n=len(successes),episodes=[])
    for r in successes:
        result['episodes'].append(dict(id=r['id'],z=round(r['z'],2),stroke_z=round(r['stroke_z'],2),stroke_lead_frames=r['lead_frames'],res=rounded(r['raw_xy_residual'])
            if r['raw_xy_residual'] is not None else None,uv=rounded(r['anchor_uv']) if r['anchor_uv'] is not None else None))
    result["field"]=[]
    for key in RUNS:
        run=next((work/"policy_runs").glob("20261202_"+key+"*_B1-pure-ode74-20261202/inputs.jsonl")).parent
        line=field(run,work,tcp,table,visible_square,save)
        result['field'].append(line)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path);p.add_argument("--images",type=Path)
    args=p.parse_args()
    if args.images:args.images.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    print(json.dumps(analyze(args.work,args.images),indent=2,allow_nan=False))
