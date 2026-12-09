"""Exercise runner.infer using original JPEGs and feedback; substitute only camera streams and control IPC."""
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch
import hashlib
import importlib.util
import json
import os
import sys
import time
import traceback

import cv2
import numpy as np

station,run,out=map(Path,sys.argv[1:4])
kind=sys.argv[4]
sys.path.insert(0,str(station))
import runner
sys.path.insert(0,str(runner.SYNC))
import cameras

def read(p):return json.loads(p.read_bytes())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
meta=read(run/'cache/metadata.json')
ep=next(e for e in meta['episodes'] if e['reverse_rank']==34 and e['split']=='test')
j=ep['start']
u=np.load(run/'cache/test.npy')
valid=set(map(int,u[(u>=j)&(u<ep['stop'])]))
anchor=next(i for i in sorted(valid) if all(i+t in valid for t in range(8)))
raw_idx=ep['source_rows_inclusive'][0]+anchor-j
source=station.parent/'recordings'/ep['episode_id']
rows=[json.loads(x) for x in (source/'alignment.jsonl').read_bytes().splitlines()][raw_idx-7:raw_idx+8]
camera=source/'episode0/camera/color'
names=[p.name for p in sorted((camera/'overhead').glob('*.jpg'),key=lambda p:Decimal(p.stem))][raw_idx-7:raw_idx+8]
rolemap={'external':'overhead','wrist':'wrist'}
q=np.load(run/'cache/state.npy',mmap_mode='r')
imgs={k:[cv2.imread(str(camera/k/n),cv2.IMREAD_COLOR) for n in names] for k in rolemap.values()}
assert all(x.shape==(480,640,3) for g in imgs.values() for x in g)
offset=lambda i,role:rows[i]['cameras'][role]['monotonic_ns']-rows[0]['sample_monotonic_ns']
messages=[];outputs=[];idx=0;first=False;start=None
class Camera:
    def __init__(self,role):self.role=rolemap[role]
    def close(self):pass
    def item(self,i,stamp):
        return dict(sequence=rows[i]['cameras'][self.role]['sequence'],host_monotonic_ns=stamp,
                read_started_monotonic_ns=stamp,image=imgs[self.role][i])
    def latest(self):return self.item(7+min(idx,7),time.monotonic_ns())
    def frames(self):
        global start
        if start is None:start=time.monotonic_ns()-600_000_000
        return [self.item(i,start+offset(i,self.role)) for i in range(idx,idx+8)]
class Finished(BaseException):pass
def send(sock,msg):
    global idx
    messages.append(msg['op'])
    if msg['op']=='predict':
        assert msg['full'] and msg['i1_plan']['offset']==idx
        assert msg['i1_plan']['recomputed']==(idx==0)
        outputs.append(msg['p'])
        idx+=1
        if idx==8:raise Finished
def receive(sock):
    if messages[-1]=='cameras':return dict(op='prepare')
    assert messages[-1]=='query'
    return dict(q=q[anchor+idx].tolist(),feedback_ns=time.monotonic_ns(),mode_at_query='preview',execution=0)

def package(name):
    spec=importlib.util.find_spec(name)
    return spec.origin if spec else None

cap=out/('capture_'+kind)
report=dict(key='B1-Train50-D25-20261209',python=sys.executable,pythonpath=os.environ.get('PYTHONPATH'),
       libs={k:package(k) for k in ('numpy','torch','torchvision','cv2','sympy','pyrealsense2')},
       camera_module_path=cameras.__file__,camera_backend='synchronized_capture.cameras.CameraStream; file-backed substitution',
       source=ep['episode_id'],raw_rows_inclusive=[raw_idx-7,raw_idx+7],sha256_runner=digest(station/'runner.py'))
try:
    with patch.object(cameras,'configured_cameras',return_value={r:r for r in rolemap}),patch.object(cameras,'CameraStream',Camera),patch.object(runner,'send',send),patch.object(runner,'receive',receive):
        try:runner.infer(None,report['key'],cap)
        except Finished:pass
    assert idx==8
    sys.path[:0]=[str(run/'code')]
    import b1train as bt
    bt.initialize(run.parent/'i1_ode_v3_bc_20261207',run.parent/'i1_train50_ode_eef_abcd_20261208')
    ds=bt.Dataset(run/'cache');ref=bt.load_ema(ds,run/'D/ema_025.pt',read(run/'preflight.json'))
    arr=np.load(run/'cache/images.npy',mmap_mode='r')
    hist=np.array(arr[anchor-7:anchor+1])
    log=[json.loads(x) for x in (cap/'inputs.jsonl').read_bytes().splitlines()]
    assert len(log)==8 and all(len(x['window'])==8 for x in log)
    for i,x in enumerate(log[0]['window']):
        joined=cv2.imread(str(cap/x['images']['model']))
        got=np.stack(np.split(joined[:,:,::-1],2,axis=1)).transpose(0,3,1,2)
        np.testing.assert_array_equal(got,hist[i])
    ref_p,ref_r,ref_w=bt.E.predict(ref,'D',hist[None],q[anchor:anchor+1],q[anchor:anchor+1])
    from i1_eef_ik import fk
    result=np.array(outputs)
    p,r=fk(result[:,:6])
    err=(float(np.max(np.linalg.norm(p-ref_p[0],axis=-1))),float(np.max(bt.E.G.rotation_deg(r,ref_r[0]))),float(np.max(abs(result[:,6]-ref_w[0]))))
    assert max(err)<.001
    report.update(ok=True,view_bytes_match=True,max_position_delta_mm=err[0],max_rotation_delta_deg=err[1],max_gripper_delta_mm=err[2])
except Exception as e:
    report.update(ok=False,error=str(e),traceback=traceback.format_exc())
report.update(messages=messages,predictions=len(outputs),preview_image=(cap/'preview.jpg').exists(),hardware_handles_opened=0)
(out/(kind+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({'kind':kind,'ok':report['ok'],'predictions':len(outputs),'error':report.get('error')}),flush=True)
