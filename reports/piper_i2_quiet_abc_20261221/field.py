"""Read-only GPU experiments. No camera, gripper or actuator process is constructed."""
from pathlib import Path
import sys,json,hashlib,os,time,functools
import numpy as np,cv2,torch
D=Path(__file__).resolve().parent
W=D.parent.parent
S=W/'piper_test_console_pika_b1_full_v1'
F=D.parent/'i2_front_recovery_20261221'
sys.path[:0]=[str(S),str(F)]
from quiet_predictor import Quiet
from sync_predictor import Sync
from i1_eef_ik import fk
import common41 as c
from archive41 import rows
from project41 import trace,dispatch
c.KEYS=['20261221_'+v for v in '230058 230203 230829 231031 231151 231306 231515'.split()]
torch.set_num_threads(1);cv2.setNumThreads(1)
ID=c.ID.replace('2100-','2100-Sync-')
profiles=c.read(S/'profiles.json')
cfg=profiles[ID]
assert [cfg['duration'],cfg['gripper_transport'],cfg['gripper_close_mm'],cfg['field_m6']['cube_mm'],cfg['gripper_open_mm']]==[60,'pika_usb17',5,30,55]
def write(name,data):
 with (D/(name+'.json')).open('x')as f:json.dump(data,f,default=c.conv,allow_nan=False)
def buffered(i):
 import queue,threading
 ring=queue.Queue(6)
 def prefetch():
    try:
        for j,r,plan,(pix,q,h,seq),repair,fix,t,mh in rows(i):
            assert not fix
            q['state_feedback_ns']=plan['state_feedback_ns']
            ring.put((pix,q,h,seq,r,plan))
    except BaseException as ex:ring.put(ex)
    ring.put(None)
 threading.Thread(target=prefetch,daemon=True).start()
 while True:
    obj=ring.get()
    if obj is None:break
    if isinstance(obj,BaseException):raise obj
    yield obj
def run(model,name,i,n=None):
 model.reset_history()
 ts=[];output=[];modes=[];cols=[];aux=[]
 for j,(pixels,q,h,seq,r,plan) in enumerate(buffered(i)):
    tic=time.perf_counter_ns()
    y=model.predict_window(pixels,q,h,seq)
    ts.append((time.perf_counter_ns()-tic)*1.e-6)
    tr=model.trace
    assert tr['ready'] and len(h)==8 and np.isfinite(y).all() and y[6]in(5,30,55) and tr['jaw_goal_mm']==y[6]
    output.append(y)
    modes.append(tr['arm_model'])
    cols.append([tr.get('sync_mix',0),tr['m6_stage'],tr.get('pick4_parent_goal',-1)])
    aux.append(tr.get('guide',[0.]*5))
    if n and j+1>=n:break
 a=np.asarray(output);b=trace(i)
 assert n or len(a)==len(b['raw'])
 z,f=dispatch(b,a,True)
 step,g=dispatch(b,a,False)
 ref=b['raw'][:len(a)]
 idx=np.r_[0,np.flatnonzero(np.diff(a[:,6]))+1]
 result=dict(n=len(a),timing=np.percentile(ts[4:],[50,95,99]),mean=np.mean(ts[4:]),arm_error=float(abs(a[:,:6]-ref[:,:6]).max()),
    jaw_diff=int(sum(a[:,6]!=ref[:,6])),bounded=f,local=g,switches=[[int(v),round(b['t'][v],3),int(a[v,6])] for v in idx],hash=c.hasharray(a))
 print(name,i,len(a),'timing',np.round(result['timing'],2),'error',result['arm_error'],'jaw',result['jaw_diff'],'bounded',f['ok'],flush=True)
 if not n:
    file=D/(name+str(i)+'.npz')
    assert not file.exists()
    np.savez(file,p=a,ts=ts,mode=modes,cols=cols,aux=aux,sent=z,local=step)
    write(name+str(i),result)
 return result
def init():
 torch.cuda.set_per_process_memory_fraction(.19)
 assert c.sha(W/cfg['sync']['path'])==cfg['sync']['sha256']
 for k,v in c.get('sync_manifest')['files'].items():assert c.sha(F/k)==v
if __name__=='__main__':
 init()
 name=sys.argv[1]
 obj=Quiet(dict(profiles[c.ID],duration=60)) if name=='A' else Sync(cfg)
 print('loaded',name,flush=True)
 with torch.inference_mode():
    for i in list(map(int,sys.argv[2:]))or [1,5,6,2,7,4,3]:run(obj,name,i)
