"""Paired, transport-free replay of archived image windows and measured feedback."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import socket
import sys
import time


def offline(event,args):
    if event=='socket.__new__' and args[1]==socket.AF_CAN:
        raise RuntimeError('offline replay forbids CAN')
    if event=='open' and isinstance(args[0],str) and args[0].startswith(('/dev/video','/dev/tty','/dev/serial','/dev/bus/usb')):
        raise RuntimeError('offline replay forbids physical devices')


sys.addaudithook(offline)
import cv2
import numpy as np
import torch
from windows import IDS,KEY,session,windows
station=Path(sys.argv[1])
sys.path.insert(0,str(station))
import runner
from b1_placement import B1Placement,CLOSE_MM
from b1_height_preview import HeightObserver
from bus import bounded_target,TargetGuardFault
from ode_live import prepare_views
from relative_policy import encode,joint_plan
from relative_station_ik import pose
from shared_approach import SharedLocator,corrected_chunk
from spatial_trial_guard import HeightLimit
from wrist_cue import table_direction


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def limited(horizon,j,send,reference,stable,height):
    prev=np.asarray(reference).tolist()
    last=send[j-1]['mono_ns'] if j else stable
    fault=None
    count=0
    for k,action in enumerate(horizon):
        row=send[j+k]
        try:
            target=bounded_target(action.tolist(),row['measured_at_send'],prev,(row['mono_ns']-last)/1e9,
                                  b3_tracking=True,arm_only=True)
            candidate=target+[prev[6]]
            height.check(candidate)
        except (ValueError,TargetGuardFault) as exc:
            fault=type(exc).__name__
            break
        prev=candidate
        last=row['mono_ns']
        count+=1
    return prev,count,fault


@torch.inference_mode()
def forecast(model,index,capture,inp,anchor):
    history=[index[k] for k in inp['history']]
    views=[]
    for row in history:
        im=cv2.imread(str(capture/row['images']['model']))
        rgb=prepare_views([im[:,:640],im[:,640:]])
        views.append(rgb)
    data=torch.as_tensor(np.stack(views),device='cuda').permute(1,0,4,2,3).contiguous().float()/255.
    obs=dict(overhead=data[0:1],wrist=data[1:2],
             agent_pos=torch.tensor([r['q'] for r in history],device='cuda',dtype=torch.float32)[None])
    feat=encode(model.model,obs,torch.tensor(anchor,device='cuda',dtype=torch.float32)[None])
    wanted,_,_=model.relative_head(feat)
    original,_=joint_plan(feat['plan'],wanted-feat['baseline'][:,:,:2],model.model.flange_tip)
    return feat,feat['plan'][0].cpu().numpy(),original[0].cpu().numpy()


def compute(ix,model,profile,height,camera,cal,labels):
    main,cap,index,sent=session(station.parent,IDS[ix])
    assert main[0]['policy']==profile and main[-1]['event']=='end'
    stable=next(r['mono_ns'] for r in main if r['event']=='gripper_stable')
    chosen=set(windows(index,sent))
    assert set(labels['right'][ix])<=chosen
    plc=B1Placement()
    old_plc=B1Placement()
    observer=HeightObserver(runner.WRIST_BUNDLE)
    locator=SharedLocator(cal['overhead_matrix'],camera)
    outputs=[];old_closes=[];closes=[];sources=Counter(); timings=[]
    active_points=[];reject_times=[];large_raw_disagreements=0;chased_disagreements=0
    full_evidence=0;aligned_count=0;aligned_intents=0;hand_interval=Counter()
    def calc(row,stamp):
        im=cv2.imread(str(cap/row['images']['model']))
        assert im.shape==(480,1280,3)
        overhead,wrist=im[:,:640].copy(),im[:,640:].copy()
        q=np.array(row['q'],np.float32)
        transform=height.flange(np.degrees(np.asarray(row['q'][:6])))
        xyz=transform[:3,3]+transform[:3,:3]@height.tip
        visual=row.get('grasp_alignment') or index[stamp]['plan'].get('alignment',{})
        stock=visual.get('wrist_box')
        prepared=observer.edge_data(wrist),observer.visible_face(wrist)
        t=locator.observe(stamp,overhead,wrist,visual.get('block_uv'),stock,prepared[1],transform[:3,:3],xyz,q[6])
        return q,transform,xyz,wrist,stock,prepared,t
    # Allow a stationary object already visible before the button press to be confirmed.
    # Discontinuities are reset by the tracker; no later image enters an earlier state.
    for stamp in sorted(k for k in index if k<sent[0]['stamp'])[-12:]:
        calc(index[stamp],stamp)
    for j,r in enumerate(sent):
        stamp=r['stamp']; start=time.perf_counter()
        assert r['gripper_phase']=='approach'
        q,trans,xyz,wrist,stock,prepared,target=calc(r,stamp)
        aligned=locator.original_grasp(target,observer,prepared,stamp,wrist,q,trans,xyz,stock,cal)
        full_evidence+=int(target.full)
        aligned_count+=int(aligned)
        aligned_intents+=int(aligned and r['close_intent'])
        uv=r['grasp_alignment']['block_uv']
        if uv is not None and locator.anchor is not None:
            raw_xy=np.r_[uv,1.]@locator.table
            if np.linalg.norm(raw_xy-locator.anchor)>20.:
                large_raw_disagreements+=1
                chased_disagreements+=int(target.full and target.source=='overhead'
                    and np.linalg.norm(target.xy-raw_xy)<2.)
        if ix==2 and 4.20<=(stamp-stable)/1e9<=4.50:
            hand_interval[(target.source,target.overhead_state)]+=1
        timings.append(1000*(time.perf_counter()-start))
        sources[(target.source,target.overhead_state)]+=1
        if target.overhead_state=='jump_rejected':
            reject_times.append(j)
        if locator.anchor is not None and target.full:
            active_points.append(locator.anchor.tolist())
        for placement,ok,events in [(plc,aligned,closes),(old_plc,r['grasp_alignment']['aligned'],old_closes)]:
            goal=placement.next_goal(stamp,r['close_intent'],xyz,r['measured_at_send'][6],vision=dict(stamp=stamp,aligned=bool(ok)))
            if goal==CLOSE_MM:events.append(j)
        if j not in chosen:
            continue
        inp=index[stamp]; tr=inp['plan']; prev=tr['anchor']
        feat,base,old=forecast(model,index,cap,inp,prev)
        right=table_direction(trans[:3,:3],camera,'right')
        assert right is not None
        with torch.inference_mode():
            new,mode=corrected_chunk(target,base,model.relative_head,feat,q,model.tip,model.dh)
        assert np.array_equal(old[:,6],new[:,6])
        def endpoint(a):
            return pose(np.array(a,dtype=float).reshape(1,-1)[:,:6],model.tip,model.dh)[0][0,:2]-xyz[:2]
        old_delta=endpoint(old[-1])
        logged=tr['alignment']['relative_position']['eighth_step_xy_mm']
        parity=float(np.max(np.abs(old_delta-logged)))
        assert parity<.02,(j,old_delta,logged)
        record=dict(j=j,elapsed=(stamp-stable)/1e9,z=float(xyz[2]),right_label=j in labels['right'][ix],
                    uncertain=j in labels['uncertain'][ix],source=target.source,mode=mode,parity=parity,
                    wrist_mm=target.wrist_mm,edge_only=target.edge_only,aligned=bool(aligned))
        for name,chunk in [('old',old),('new',new)]:
            safe,steps,reason=limited(chunk,j,sent,prev,stable,height)
            record[name]=dict(raw=float(endpoint(chunk[-1])@right),limited=float(endpoint(safe)@right),
                              steps=steps,fault=reason)
        if mode=='hold':
            assert np.allclose(new[:,:6],np.asarray(prev)[None,:6],atol=1e-7,rtol=0)
        outputs.append(record)
    report=dict(id=IDS[ix], dispatched=len(sent), logged_close_intents=sum(r['close_intent'] for r in sent),
        closes=closes,original_closes=old_closes,anchors_span_mm=float(np.linalg.norm(np.ptp(active_points,axis=0))) if active_points else None,
        full_evidence=full_evidence,aligned_frames=aligned_count,aligned_intents=aligned_intents,
        large_raw_disagreements=large_raw_disagreements,chased_disagreements=chased_disagreements,
        hand_interval={str(k):v for k,v in hand_interval.items()},
        rejected_jump_frames=reject_times,sources={str(k):v for k,v in sources.items()},windows=outputs,
        vision_with_image_read_ms_p50=float(np.median(timings)),
        log_sha256=sha(cap.with_suffix('.jsonl')),input_sha256=sha(cap/'inputs.jsonl'))
    return report


if __name__=='__main__':
    cv2.setNumThreads(1);torch.set_num_threads(2)
    labels=read(Path('labels.json'))
    profile=runner.PROFILES[KEY]
    height=HeightLimit(profile)
    model=runner.load_policy(profile)
    camera=read(station/'wrist_camera.json');cal=read(station/'b1_coupled_calibration.json')
    try:
        out=[]
        for i in range(3):
            result=compute(i,model,profile,height,camera,cal,labels)
            out.append(result)
            Path(f'trial{i}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
            print(i,result['sources'],result['closes'],flush=True)
        Path('replay.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    finally:
        model.close()
