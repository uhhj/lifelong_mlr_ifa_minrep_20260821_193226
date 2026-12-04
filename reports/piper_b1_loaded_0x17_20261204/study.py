"""Analyze the joint start, policy events, and recorded CAN targets of the frozen B1 training set."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
def read(p):return json.loads(p.read_bytes())
def lines(p):return [json.loads(l) for l in p.open("rb")]
def rnd(x):return np.asarray(x).round(3).tolist()
def quant(x):return rnd(np.percentile(x,[0,25,50,75,100],axis=0))
def main(work,trial,geo,pre,out):
    diag=work/"offline_diagnostics"
    cache=diag/"b1_native_roi_imagenet74_20261203/ode_cache"
    sys.path.insert(0,str(diag/"b1_spatial_ablation_20261121_2034"))
    from fit_gripper import flange
    meta=read(cache/"metadata.json")
    assert len(meta["episodes"])==74 and meta["manifest_sha256"]==hashlib.sha256((diag/"b1_spatial74_20261202/manifest.json").read_bytes()).hexdigest()
    q,c,ts=[np.load(cache/(name+".npy"),mmap_mode="r") for name in ("state","command","stamps_ns")]
    cal=np.array(read(work/"piper_test_console_pika_b1_full_v1/b1_coupled_calibration.json")["overhead_matrix"])
    geometry=read(geo/"geometry.json")
    assert np.allclose(cal,geometry["matrix"],atol=1e-5)
    g={x["id"]:x for x in geometry["train"]}
    lat=np.array(read(pre/"evidence.json")["base_xy_lateral_unit"])
    log=lines(trial.with_suffix(".jsonl"))
    profile=log[0]["policy"];tip=np.array(profile["safety_envelope"]["flange_tip_mm"])
    sel=next(r for r in lines(trial/"inputs.jsonl") if r["mode_at_query"]=="execute")
    live=np.array(sel["q"]); uv=np.array([246.82,344.78]); desired=np.array([247,342])
    def tcp(q):
        tf=flange(np.rad2deg(np.atleast_2d(q)[:,:6].astype(float)))
        return tf[:,:3,3]+tf[:,:3,:3]@tip
    def offset(x,p):return float((x[:2]-np.r_[p,1]@cal)@lat)
    lxyz=tcp(live)[0];ll=offset(lxyz,uv)
    episodes=[]
    for e in meta["episodes"]:
        eid=e["id"]; a,b=e["start"],e["stop"]; state=q[a:b];cmd=c[a:b]; xy=g[eid]; points=tcp(state)
        close,contact=xy["close_index"],xy["contact_index"]
        # Use the first sustained release after contact. Middle half removes contact/release transitions.
        after=np.flatnonzero((cmd[contact:-2,6]>=55)&(cmd[contact+1:-1,6]>=55)&(cmd[contact+2:,6]>=55))
        release=int(contact+after[0]) if len(after) else len(cmd)
        mid=slice(contact+(release-contact)//4,contact+max(1,3*(release-contact)//4))
        align=lines(work/"recordings"/eid/"alignment.jsonl")
        candidates=[r for r in align if r.get("target") and r.get("feedback")]
        # Map cached frame back to its original synchronized record by matching BOTH joint vectors and widths.
        def key(q,c):return tuple(np.asarray([*q,*c],np.float32).tobytes())
        def vec(x):return [*x["joints_rad"],x["gripper_mm"]]
        index={key(vec(v["feedback"]),vec(v["target"])):v for v in candidates}
        ms=[index.get(key(u,v)) for u,v in zip(state[mid],cmd[mid])]
        origins=sorted({r["target"].get("origin") for r in ms if r})
        effort=[]; measured_current=False
        for r in ms:
            if r is None:continue
            target=r["target"];fr=target.get("frame_hex",[])
            if len(fr)==4 and len(fr[-1])==16 and target.get("origin")=="direct_can_rx":
                raw=bytes.fromhex(fr[-1])
                if abs(abs(int.from_bytes(raw[:4],"big",signed=True))*.001-target["gripper_mm"])<.0011:
                    effort.append(int.from_bytes(raw[4:6],"big"))
            if any("current" in k.lower() for k in r["feedback"]):measured_current=True
        episodes.append(dict(id=eid,uv=xy["uv"],dist_center=float(np.linalg.norm(xy["uv"]-desired)),
            dist_trial=float(np.linalg.norm(xy["uv"]-uv)),j0=rnd(np.rad2deg(state[0,:6])),p0=rnd(points[0]),
            lateral_gap=ll-offset(points[0],xy["uv"]),close_displacement=float((points[close,:2]-points[0,:2])@lat),
            contact_displacement=float((points[contact,:2]-points[0,:2])@lat),width0=float(state[0,6]),
            close_cmd=float(cmd[close,6]),contact_cmd=float(cmd[contact,6]),middle_cmd=float(np.median(cmd[mid,6])),
            middle_feedback=float(np.median(state[mid,6])),middle_min=float(np.min(cmd[mid,6])),
            middle_frames=len(ms),matched=sum(r is not None for r in ms),origins=origins,effort_codes=sorted(set(effort)),
            feedback_current=measured_current,release_seen=bool(len(after)),n_hold=release-contact))
    def stats(rows):
        j=np.array([e["j0"] for e in rows]);p=np.array([e["p0"] for e in rows])
        med=np.median(j,axis=0); closest=min(rows,key=lambda e:np.linalg.norm(np.array(e["j0"])-med))
        return dict(count=len(rows),angles_deg=quant(j),xyz_mm=quant(p),live_minus_median_j=rnd(np.rad2deg(live[:6])-med),
            live_minus_median_xyz=rnd(lxyz-np.median(p,axis=0)),lateral_gap_mm=quant([e["lateral_gap"] for e in rows]),
            lateral_to_close_mm=quant([e["close_displacement"] for e in rows]),lateral_to_contact_mm=quant([e["contact_displacement"] for e in rows]),
            contact_cmd_mm=quant([e["contact_cmd"] for e in rows]),middle_cmd_mm=quant([e["middle_cmd"] for e in rows]),
            middle_feedback_mm=quant([e["middle_feedback"] for e in rows]),nearest_real_start=closest["id"])
    nearest=sorted(episodes,key=lambda e:e["dist_center"])[:10]
    start_range=np.asarray(profile["start_range"][:6])
    for e in nearest:e["outside_start_axes"]=(np.flatnonzero((e["j0"]<start_range[:,0])|(e["j0"]>start_range[:,1]))+1).tolist()
    traj=[(r["stamp"],r["ode_raw_target"][6]) for r in log if r["event"]=="prediction" and r.get("mode")=="execute"]
    saved=dict(manifest=meta["manifest_sha256"],live_j=rnd(np.rad2deg(live[:6])),live_xyz=rnd(lxyz),start_range_deg=rnd(start_range),
       all=stats(episodes),nearest10=stats(nearest),nearest_ids=[e["id"] for e in nearest],neighbors=nearest,all_rows=episodes,
       matched=sum(e["matched"] for e in episodes),midframes=sum(e["middle_frames"] for e in episodes),
       origins=sorted({i for e in episodes for i in e["origins"]}),effort_codes=sorted({i for e in episodes for i in e["effort_codes"]}),
       current_available_any=any(e["feedback_current"] for e in episodes),field_width_points=len(traj))
    (out/"study.json").write_text(json.dumps(saved,indent=2,allow_nan=False))
    (out/"field_widths.json").write_text(json.dumps(traj))
    print(json.dumps({k:saved[k] for k in ("all","nearest10","live_j","matched","midframes","origins","effort_codes")}))
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
