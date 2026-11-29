"""Read the three field sessions and the fifty exact B1 training sources; never construct a device interface."""
import sys,json,hashlib,ast
from pathlib import Path
from collections import Counter
import numpy as np,cv2,torch
from scipy.spatial import Delaunay
work,old,prev,edge,frozen,last=map(Path,sys.argv[1:7])
sys.path.insert(0,str(last))
from common import read,rp,xyz,visual_step
live=work/'piper_test_console_pika_b1_full_v1'
sys.path.insert(0,str(live))
from ode_wrist_alignment import GroundedODE
from b1_placement import B1Placement
def detector():
    src=live/'runner.py'
    cls=next(n for n in ast.parse(src.read_text()).body if getattr(n,'name','')=='GraspIntent')
    scope={};exec(compile(ast.Module([cls],[]),str(src),'exec'),scope)
    return scope['GraspIntent']
def pct(a):
    return [round(float(x),3) for x in np.percentile(a,[0,50,95,100])]
@torch.inference_mode()
def run():
    torch.set_num_threads(2);cv2.setNumThreads(1)
    ident=read(last/'identity_check.json')
    for f in ('runner.py','b1_placement.py','ode_wrist_alignment.py'):assert rp.sha(live/f)==ident['files'][f]
    ids=sys.argv[7:];profile=read(live/'profiles.json')['B1-ode50-wrist-20261127'];assert profile['sha256']==ident['field']
    m=GroundedODE(profile);base=(work/profile['adapter']).parent.parent
    sel=read(base/'selection.json');assert rp.sha(base/'selection.json')==profile['manifest']
    experts=[r for r in sel['ranking'] if r['id'] in sel['selected_ids']];assert len(experts)==50
    result={};poses=[];heads=[];uvs=[];starts=[];names=[];training_goals=[]
    G=detector()
    for r in experts:
        folder=work/'batches/B1_20261123'/r['source'];assert rp.sha(folder/'alignment.jsonl')==r['alignment_sha256']
        rec=rp.load_record(folder,r['first']);seq=rec['rows'];assert all(rp.valid(v) for v in seq)
        c=next((i for i in range(1,len(seq)) if rp.at(seq[i-1],'target')[6]>55>=rp.at(seq[i],'target')[6]),None)
        end=min(c+8 if c is not None else 7,len(seq)-1);rp.reset(m);intent=G();gate=B1Placement()
        first_goal=first_intent=None;ref8=None;streak=best=0;goodframes=0;last_stamp=None
        states=[]
        for i in range(end+1):
            row=seq[i];stamp=row['sample_monotonic_ns'];q=rp.at(row,'feedback')
            views=[rp.imaging(rec,i,k) for k in ('overhead','wrist')]
            anchor=q if i==0 else rp.at(seq[i-1],'target')
            visual_step(m,views,stamp,q,anchor)
            if c is None or i<=c:states.append(q)
            if not m.trace['ready']:continue
            v=m.visual
            if ref8 is None:ref8=(q,v['block_uv'])
            intent.observe(stamp,q[6],stamp,m.intent_widths)
            if intent.fired and first_intent is None:first_intent=i
            if first_goal is None:
                goal=gate.next_goal(stamp,intent.fired,xyz(m,q),q[6],vision=v)
                if goal is not None:
                    assert goal==35;first_goal=i
            if c is not None and c-8<=i:
                ok=bool(v['aligned'])
                streak=(streak+1 if last_stamp is not None and stamp-last_stamp<=50_000_000 else 1) if ok else 0
                best=max(best,streak);goodframes+=int(ok);last_stamp=stamp
        names.append(r['id']);poses.append(np.array(states));heads.append(np.asarray(ref8[0]));starts.append(np.array(states[:8]));uvs.append(ref8[1])
        training_goals.append(dict(id=r['id'],close=c,offset=None if first_goal is None or c is None else first_goal-c,
            intent_offset=None if first_intent is None or c is None else first_intent-c,nearby_visual_streak=best,nearby_visual_frames=goodframes,source_hash=r['alignment_sha256']))
        if len(names)%10==0:print('expert',len(names),flush=True)
    allposes=np.vstack(poses);opens=np.vstack(starts);uv=np.array(uvs);hull=Delaunay(uv)
    def distances(q,arr):
        deg=np.rad2deg(np.abs(arr[:,:6]-q[:6]));return np.sqrt(np.mean(deg**2,axis=1))
    def span(q,arr):return np.where((q[:6]<arr[:,:6].min(0))|(q[:6]>arr[:,:6].max(0)))[0]+1
    def lookup(q,arrs):
        errs=[distances(q,a) for a in arrs];ix=int(np.argmin([min(v) for v in errs]));j=int(np.argmin(errs[ix]))
        return dict(episode=names[ix],frame=j,rms_deg=round(float(errs[ix][j]),3),max_deg=round(float(np.max(np.abs(np.rad2deg(q[:6]-arrs[ix][j,:6])))),3),gap_width_mm=round(float(abs(q[6]-arrs[ix][j,6])),3))
    for name in ids:
        f=work/'policy_runs'/name;rows=rp.lines(f.with_suffix('.jsonl'));tx=[r for r in rows if r.get('mode')=='execute' and r.get('sent')]
        assert rows[0]['policy']['sha256']==ident['field']
        q=np.array(tx[0]['q']);u=np.array(tx[0]['grasp_alignment']['block_uv']);j=int(np.argmin(np.linalg.norm(uv-u,axis=1)))
        marks={};start=next(r['mono_ns'] for r in rows if r['event']=='gripper_stable')
        for label,r in [('first',tx[0]),('first_intent',next((r for r in tx if r['close_intent']),None)),('last',tx[-1])]:
            if r is None:continue
            v=np.array(r['q'])
            marks[label]=dict(secs=round((r['stamp']-start)/1e9,3),nearest_preclose=lookup(v,poses),outside_preclose_axes=span(v,allposes).tolist())
        grid=[r for r in tx if 1.4<=(r['stamp']-start)/1e9<=1.78]
        err=[float(max(np.abs(np.rad2deg(np.subtract(r['sent'][:6],r['measured_at_send'][:6]))))) for r in tx]
        result[name]=dict(log_sha=rp.sha(f.with_suffix('.jsonl')),inputs_sha=rp.sha(f/'inputs.jsonl'),frames=len(tx),
            outside_start_axes=span(q,opens).tolist(),nearest_start=lookup(q,starts),start_uv_in_hull=bool(hull.find_simplex(u)>=0),
            start_uv_nearest_px=round(float(np.linalg.norm(uv[j]-u)),3),uv_nearest_episode=names[j],
            marks=marks,sent_feedback_max_axis_deg=pct(err),close_targets=sum(r.get('pika_target_mm') is not None for r in tx),
            close_intent=sum(r['close_intent'] for r in tx),early_window_frames=len(grid))
    print('RESULT '+json.dumps(dict(profile=ident['field'],manifest=profile['manifest'],expert=training_goals,field=result),allow_nan=False,separators=(',',':')),flush=True)
run()
