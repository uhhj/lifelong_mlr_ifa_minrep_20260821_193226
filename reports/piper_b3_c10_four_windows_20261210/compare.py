import sys,json,hashlib
from pathlib import Path
import numpy as np, cv2, torch
from scipy.spatial.transform import Rotation
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'piper_b3_c10_fingers_only_20261210'))
from pixel_metrics import measure
from fingers import HANDLE,load_bank,protect_handle,render

RUNS=('185124','185250','185443')
REF='20261209_203552_2572636'
PROFILE='B3-Drawer-C10-20261210'
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()]
def arr(x):return np.round(np.asarray(x,dtype=float),5).tolist()
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(project,deployed_block=False):
    work=project/'agilex_data_tools'
    sys.path.insert(0,str(work/'piper_test_console_pika_b1_full_v1'))
    from i1_eef_ik import fk,compose
    from b3_drawer_policy import load,local_actions
    from catalog import catalog
    torch.set_num_threads(2);cv2.setNumThreads(1);cv2.setRNGSeed(6041)
    root=project/'offline_diagnostics/b3_drawer_state4_20261209'
    cache=root/'cache'
    states,imgs,ns,gaps=[np.load(cache/(s+'.npy'),mmap_mode='r') for s in ('state','images','stamps_ns','gap_after')]
    marks={e['episode']:e['visual_phase_rows'] for e in read(root/'audit/episode_audit.json')}
    axes=[]
    for e in read(cache/'metadata.json')['episodes']:
        if e['split']!='train':continue
        lo=e['source_rows_inclusive'][0]; i,r=[e['start']+marks[e['episode_id']][s]-lo for s in ('closing','release')]
        p1,p2=fk(states[[i,r],:6].astype(float))[0]
        v=(p2-p1)[:2];axes.append(v/np.linalg.norm(v))
        if e['episode_id']==REF: c,release,ref,ep=i,r,p1,e
    assert len(axes)==50
    axis=np.median(axes,axis=0);axis/=np.linalg.norm(axis)
    side=np.array([-axis[1],axis[0]])
    pd=fk(states[c:release+1,:6].astype(float))[0]
    speed=np.diff(pd[:,:2]@axis)
    def onset(threshold):
        return next(i+1 for i in range(len(speed)-3) if np.all(speed[i:i+4]>threshold))
    d=c+onset(.4)
    assert np.all(np.diff(ns[d-7:d+1])>0) and not np.any(gaps[d-7:d+8])
    p_demo,R_demo=fk(states[d,:6].astype(float))
    def pose(q):
        xyz,R=fk(np.asarray(q[:6],float))
        delta=xyz-p_demo
        return dict(joints_deg=arr(np.rad2deg(q[:6])),joints_minus_demo_deg=arr(np.rad2deg(np.asarray(q[:6])-states[d,:6])),
                    tip_xyz_mm=arr(xyz),side_out_z_vs_demo_mm=arr([delta[:2]@side,delta[:2]@axis,delta[2]]),
                    delta_norm_mm=arr(np.linalg.norm(delta)),angle_vs_demo_deg=arr(np.rad2deg(Rotation.from_matrix(R_demo.T@R).magnitude())),width_mm=arr(q[6]))
    indexes={};logs={}
    for key in RUNS:
        path,=(work/'policy_runs').glob('20261210_'+key+'_*'+PROFILE+'.jsonl')
        ev=rows(path);sent=[e for e in ev if e.get('mode')=='execute' and e.get('sent')]
        start=next(e['mono_ns'] for e in ev if e['event']=='start')
        qs={q['stamp']:q for q in rows(path.with_suffix('')/'inputs.jsonl') if q.get('mode_at_query')=='execute'}
        near=int(np.argmin(np.linalg.norm(fk(np.array([e['measured_at_send'][:6] for e in sent]))[0]-ref,axis=1)))
        groups={}
        for i,e in enumerate(sent):groups.setdefault(qs[e['stamp']]['plan']['chunk_stamp'],[]).append(i)
        index=[dict(st=g,q=qs[g]['q'][6],key=key) for g,iv in groups.items() if g>=sent[near]['mono_ns'] or near in iv]
        assert len(index)==len(HANDLE[key])
        indexes[key]=index;logs[key]=(path,sent,start,qs,near,groups)
    def read_frame(key,w):
        p=logs[key][0].with_suffix('')/w['images']['model']
        img=cv2.cvtColor(cv2.imread(str(p)),cv2.COLOR_BGR2RGB)
        return np.stack(np.split(img,2,axis=1)).transpose(0,3,1,2)
    def scene(key,st):
        q=logs[key][3][st];win=q['window']
        assert len(win)==8 and win[-1]['stamp']==st
        assert all(0<b['stamp']-a['stamp']<=50_000_000 and all(b['cameras'][v]['sequence']==a['cameras'][v]['sequence']+1 for v in ('wrist','external')) for a,b in zip(win,win[1:]))
        return np.stack([read_frame(key,w) for w in win]),win
    refst=indexes[RUNS[1]][0]['st']
    calibration=scene(RUNS[1],refst)[0][-1,1].transpose(1,2,0).copy()
    source=imgs[c+16,1].transpose(1,2,0).copy()
    scenes={};info={};extra={}
    for key in RUNS:
        path,sent,start,qs,near,groups=logs[key]
        j=-1 if key==RUNS[1] else 0
        b=indexes[key][j];g=b['st']
        assert qs[g]['plan']['recomputed']
        near_record=sent[near]
        manual=HANDLE[key][j]
        if not deployed_block and key in ('185124','185443'):
            g=near_record['stamp']
            if key=='185124':
                manual=(105,90,126,98,126,104,129)
        f,win=scene(key,g)
        state=np.array(qs[g]['q'],np.float32)
        edit=f.copy();main=f.copy()
        anchors={s['st']:read_frame(key,qs[s['st']]['window'][-1])[1].transpose(1,2,0).copy() for s in indexes[key]}
        bank=load_bank([dict(v,reference=calibration) for v in indexes[key]],anchors)
        for t,w in enumerate(win):
            im=f[t,1].transpose(1,2,0).copy()
            h,edges=protect_handle(f[-1,1].transpose(1,2,0).copy(),im,manual,margin=2,return_placement=True)
            h=cv2.dilate(h,np.ones((3,3),np.uint8))
            v,_,_=render(im,calibration,source,float(qs.get(w['stamp'],{}).get('q',state)[6]),h,bank,edges)
            main[t,1]=v[0].transpose(2,0,1);edit[t,1]=v[1].transpose(2,0,1)
        scenes[key]=(f,edit,main,state)
        en=sent[near];qn=np.array(en['measured_at_send'],float)
        closest_field,_=scene(key,en['stamp'])
        extra[key]=(closest_field,np.array(qs[en['stamp']]['q'],np.float32))
        history=[qs.get(w['stamp'],{}).get('q') for w in win]
        first=next((q for q in history if q is not None),None)
        hist_valid=[np.asarray(v,float) for v in history if v is not None]
        p0=fk(hist_valid[0][:6])[0] if hist_valid else fk(state[:6].astype(float))[0]
        dp=fk(state[:6].astype(float))[0]-p0
        info[key]=dict(history_side_out_z_change_mm=arr([dp[:2]@side,dp[:2]@axis,dp[2]]),window_stamp=g,window_end_s=arr((g-start)*1e-9),first_state_lag_frames=next((i for i,v in enumerate(history) if v is not None),None),
                       first_width_mm=None if first is None else arr(first[6]),model_anchor=pose(state),
                       nearest_actual_s=arr((en['mono_ns']-start)*1e-9),nearest_to_ref_mm=arr(np.linalg.norm(fk(qn[:6])[0]-ref)),
                       nearest_actual=pose(qn),nearest_stamp=en['stamp'],record_sha256=digest(path),
                       nearest_offset=qs[en['stamp']]['plan']['offset'],inputs_sha256=digest(path.with_suffix('')/'inputs.jsonl'))
    f=imgs[d-7:d+1].copy()
    scenes['demo']=(f,f,f,np.array(states[d],np.float32))
    info['demo']=dict(episode=REF,source_row=int(d-ep['start']+ep['source_rows_inclusive'][0]),visual_closing_source_row=marks[REF]['closing'],
       delta_from_closing_s=arr((ns[d]-ns[c])*1e-9),onset_offsets_by_threshold={str(v):onset(v) for v in (.25,.4,.5,1.)},
       measured_next8_mm=arr((pd[d-c+8,:2]-pd[d-c,:2])@axis),width_start_mm=arr(states[d-7,6]),model_anchor=pose(states[d]),
       observed_from_closing_mm=arr((pd[d-c,:2]-pd[0,:2])@axis),time_series=[[int(t),arr((pd[t,:2]-pd[0,:2])@axis),arr(states[c+t,6])] for t in range(d-c-8,d-c+9)])
    demo_dp=fk(states[d,:6].astype(float))[0]-fk(states[d-7,:6].astype(float))[0]
    info['demo']['history_side_out_z_change_mm']=arr([demo_dp[:2]@side,demo_dp[:2]@axis,demo_dp[2]])
    pixel_metrics={key:measure(key,np.ascontiguousarray(f[-1,1].transpose(1,2,0)[:,:,::-1])) for key,(f,ed,main,q) in scenes.items()} if not deployed_block else {}
    profile=catalog()[PROFILE]
    net=load(profile,torch.device("cuda"),work)[0]
    def predict(field,state,decode):
        pred=local_actions(net,field[None],state[None],use_state=True)[0]
        xyz=compose(decode[:6].astype(float),pred[:,:6])[0]-fk(decode[:6].astype(float))[0]
        return arr(xyz[:,:2]@axis)
    timeseries={}
    mix={}
    for dest,(native,strict,main,anchor) in scenes.items():
        timeseries[dest]={}
        for name,images in [('raw',native),('strict',strict),('filled',main)]:
            for tag,width in [('measured',anchor[6]),('14.5',14.5)]:
                q=anchor.copy();q[6]=width
                timeseries[dest][name+'_'+tag]=predict(images,q,anchor)
        if dest in extra:
            f,q=extra[dest]
            timeseries[dest]['sliding_at_nearest']=predict(f,q,q)
        contrasts={}
        q=anchor.copy();q[6]=14.5
        frozen=strict.copy()
        frozen[:,1]=strict[-1,1]
        timeseries[dest]['strict_14.5_frozen_last_wrist']=predict(frozen,q,anchor)
        repeat_checks={}
        for i in range(8):
            frozen[:,1]=strict[i,1]
            repeat_checks[str(i)]=predict(frozen,q,anchor)[-1]
        frozen[:,1]=strict[::-1,1]
        repeat_checks['reverse']=predict(frozen,q,anchor)[-1]
        info[dest]['wrist_history_probe_mm']=repeat_checks
        for donor,(orig,ed,ma,state) in scenes.items():
            im=strict.copy();im[:,1]=ed[:,1]
            joint=q.copy();joint[:6]=state[:6]
            per={}
            per['wrist_only']=predict(im,q,anchor)[-1]
            per['six_only']=predict(strict,joint,anchor)[-1]
            per['wrist_and_six']=predict(im,joint,anchor)[-1]
            ext=strict.copy();ext[:,0]=orig[:,0]
            per['external_only']=predict(ext,q,anchor)[-1]
            per['both_cameras']=predict(ed,q,anchor)[-1]
            per['all_inputs_fixed_recipient_decode']=predict(ed,joint,anchor)[-1]
            if (donor=='185250' or dest=='185250') and dest!=donor:
                per['local_image_swaps']={}
                for x0,x1,y0 in ((72,141,60),(77,136,66),(67,146,54)):
                    region=(slice(None),1,slice(None),slice(y0,144),slice(x0,x1))
                    inside=strict.copy();inside[region]=ed[region]
                    outside=im.copy();outside[region]=strict[region]
                    per['local_image_swaps'][f'{x0}_{x1}_{y0}']=[predict(inside,q,anchor)[-1],predict(outside,q,anchor)[-1]]
                per['one_joint_at_a_time']=[]
                for j in range(6):
                    single=q.copy();single[j]=joint[j]
                    per['one_joint_at_a_time'].append(predict(strict,single,anchor)[-1])
            contrasts[donor]=per
        mix[dest]=contrasts
    return dict(axis_xy=arr(axis),side_axis_xy=arr(side),weight_sha256=profile['sha256'],windows=info,
                pixel_metrics=pixel_metrics,forecasts_mm=timeseries,swaps_at_14_5_mm=mix)

if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1]),'--deployed-block' in sys.argv)))
