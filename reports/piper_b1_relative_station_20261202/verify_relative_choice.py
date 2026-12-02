"""Replay the console preview, isolated from all physical transports."""
from contextlib import ExitStack
from pathlib import Path
import json
import socket
import sys
import tempfile
import time

def forbid(event,args):
    if event=='socket.__new__' and args[1]==socket.AF_CAN:
        raise AssertionError('No CAN during archived verification')
    if event=='open' and isinstance(args[0],str) and args[0].startswith(('/dev/tty','/dev/video','/dev/serial')):
        raise AssertionError('Archived verification forbids device access')

sys.addaudithook(forbid)
import cv2
import numpy as np
import torch
import runner
from catalog import WORK,HERE,catalog
from capture import FrameArchive
from relative_policy import predict
from prepare_relative_choice import KEY,PREVIOUS,read,write

def verify():
    cv2.setNumThreads(1);torch.set_num_threads(4)
    profiles=catalog();profile=profiles[KEY];old=profiles[PREVIOUS]
    assert runner.uses_fixed_grip(KEY,profile) and profile['end_mode']=='stop'
    assert (runner.FRESH_NS,runner.SAFETY_NS)==(100_000_000,500_000_000)
    assert all(profile[k]==old[k] for k in ['fps','duration','start_range','end_mode'])
    assert profile['alignment']['spatial_envelope']==old['alignment']['spatial_envelope']
    directory=WORK/profile['dataset']; eps=read(directory/'metadata.json')['episodes']
    sel=read(WORK/old['dataset']/'../selection.json')
    sources={r['id']:r for r in sel['ranking']}
    maps={n:np.load(directory/(n+'.npy'),mmap_mode='r') for n in ('state','stamps_ns','head_camera','wrist_camera')}
    reports=[];stamp=1_000_000_000
    with ExitStack() as stack:
        model=runner.load_policy(profile);stack.callback(model.close)
        archive=stack.enter_context(FrameArchive(Path(stack.enter_context(tempfile.TemporaryDirectory()))/'capture'))
        reference_head=type(model.relative_head)().cuda().eval()
        reference_head.load_state_dict(model.relative_head.state_dict())
        for index,frac in ((0,0.),(6,.22),(31,.36),(50,.22),(60,.28),(72,.26)):
            ep=eps[index]; root=(WORK/'recordings'/ep['id'] if index>=50 else
                                 WORK/'batches/B1_20261123'/sources[ep['id']]['source'])
            lo=ep['start']+round((ep['stop']-ep['start'])*frac)
            stamp+=1_000_000_000;durations=[]
            for j in range(lo,lo+19):
                stamp+=33_333_333; q=np.array(maps['state'][j],np.float32)
                t=maps['stamps_ns'][j]
                imgs=[cv2.imread(str(root/'episode0/camera/color'/role/f'{t/1e9:.6f}.jpg')) for role in ('overhead','wrist')]
                assert all(x is not None for x in imgs),(root,t)
                pair=[dict(image=im,sequence=j,host_monotonic_ns=stamp,read_started_monotonic_ns=stamp-1_000_000) for im in imgs]
                query=dict(q=q.tolist(),execution=0,mode_at_query='preview',previous_sent=None,gripper_phase='approach',
                           feedback_ns=dict(joints_ns=stamp,gripper_ns=stamp))
                model.chunk=None
                tick=time.monotonic_ns()
                pixels=model.prepare_views(imgs)
                value,refs=archive.predict(model,pair,pixels,query,stamp)
                dt=(time.monotonic_ns()-tick)/1e6
                assert refs['model']==refs['scene'] and (archive.root/refs['model']).is_file()
                if j>=lo+7:
                    durations.append(dt)
                    assert model.trace['alignment']['phase']=='relative_position_ode'
                    assert np.array_equal(model.chunk[0],np.array(value,np.float32))
            obs={role:torch.as_tensor(np.array(maps[key][j-7:j+1]),device='cuda')[None].float()/255
                 for role,key in [('overhead','head_camera'),('wrist','wrist_camera')]}
            obs['agent_pos']=torch.as_tensor(np.array(maps['state'][j-7:j+1]),device='cuda')[None]
            anchor=torch.as_tensor(q[None],device='cuda')
            with torch.inference_mode():
                expected,f,_=predict(model.model,reference_head,obs,anchor)
            errors=abs(model.chunk-expected[0].cpu().numpy())
            jd=float(np.degrees(errors[:,:6]).max());gd=float(errors[:,6].max())
            assert jd<=.001 and gd<=.001,(jd,gd)
            diag=model.trace['alignment']['relative_position']
            row=dict(episode=ep['id'],shape=[8,7],joint_error_deg=jd,grip_error_mm=gd,includes_image_archive=True,
                     policy_ms_p50=float(np.median(durations)),policy_ms_max=max(durations),
                     corrected_from_base_deg=float(np.degrees(abs(model.chunk[:,:6]-f['plan'][0,:,:6].cpu().numpy())).max()),
                     minimum_ik_fraction=min(diag['solved_fraction']))
            reports.append(row);print(row,flush=True)
        assert any(r['corrected_from_base_deg']>.01 for r in reports)
    write(HERE/('verified-'+KEY+'.json'),dict(profile=KEY,sha256=profile['sha256'],windows=reports))

if __name__=='__main__':
    verify()
