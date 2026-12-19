"""Hardware-free console integration with mocked USB and arm sinks."""
import sys,time,json,hashlib,copy,struct
from types import SimpleNamespace as NS
from unittest.mock import patch
from pathlib import Path
from functools import lru_cache
import cv2,numpy as np,torch
s=Path(sys.argv[1])
D=Path(__file__).resolve().parent
sys.path.insert(0,str(s))
import runner
from ready_predictor import I2Ready
from i2_m6_motion import split_goal
from catalog import outside_start
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def rows(p):return [json.loads(x)for x in p.read_bytes().splitlines()if x]
def save(k,x):(D/(k+'.json')).write_text(json.dumps(x,allow_nan=False,separators=(',',':'))+'\n')
def configuration(name):
    meta=read(D/('compiled_'+name+'.json'))
    p=copy.deepcopy(next(p for p in runner.PROFILES.values()if p.get('incremental_i2')and p['epoch']==1))
    head=D/('step_'+name+'.pt')
    cp=D.parent/'incremental_i2_original_20261217'/'epoch015.pt'
    assert sha(cp)==meta['base']and sha(head)==meta['step']
    p.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(s.parent)),sha256=meta['base'],
        label='I2 E15 + '+name+' / Pika USB 0x17 / 5-30-55 mm',
        jaw_step=dict(model=name,sha256=meta['step'],path=str(head.relative_to(s.parent))))
    return p
def packet_test(station):
    import pika_usb17 as usb
    from pika17_guard.boundary import width
    link=usb.SerialLink(None)
    link.fd=-1
    frames=[]
    def record(fd,data):
        assert fd==-1
        frames.append(data)
        return len(data)
    with patch.object(link,'open',return_value=None),patch.object(usb.os,'write',side_effect=record):
        for goal in [55,5,55,30,55]:link.request(dict(op='move',width_mm=goal))
    assert frames==[usb.POSITION[k]for k in (55,5,55,30,55)]
    decoded=[]
    for packet in frames:
        cmd,rad,tail=struct.unpack('<Bf2s',packet)
        assert cmd==0x17 and tail==b'\r\n'
        decoded.append(round(width(rad),5))
    assert all(abs(x-y)<.021 for x,y in zip(decoded,[55,5,55,30,55]))
    return decoded

def dispatch_test(p,model):
    y=[.10,.55,-.63,.08,1.15,.1,55.]
    state=NS(active=True,ready=lambda now:None,observation_sample=lambda now:(y,now))
    arm=[];usb=[]
    sess=runner.Session(state,NS(command=lambda a,log:arm.append(a)),lambda a:None,0,b3_tracking=True,profile=p)
    assert sess.i1_pika_usb17 and sess.m6 and sess.m5_open is not None
    sess.previous=y.copy()
    sess.started=sess.last_sent=1000000000
    sess.gripper=NS(move=lambda goal:usb.append(goal) or now)
    for j,(stage,width)in enumerate([(0,50.),(0,49.99),(4,42.),(3,50.),(4,49.9),(7,17.),(7,50.)]):
        now=sess.last_sent+33333333
        sess.beat=sess.requested=now
        msg=dict(stamp=now,q=y,p=y[:6]+[width],full=True,i1_plan=dict(m5_weight=0.,m6_stage=stage),
            gripper_at_image=dict(stamp_ns=now,width_mm=55.,current_ma=0,status=0))
        with patch.object(runner,'time',NS(monotonic_ns=lambda:now)):
            log=sess.prediction(msg,now)
        assert np.allclose(arm[-1],y[:6]+[0.]) and log['sent'][6]==[55,5,5,55,30,30,55][j]
    assert usb==[55,5,55,30,55]
    sess.predicted=sess.beat=sess.started+30000000000
    sess.watchdog(sess.beat-1)
    try:sess.watchdog(sess.beat)
    except RuntimeError as e:assert '30.0' in str(e)
    else:raise AssertionError('duration')
    return usb

def loadcase(file):
    a=[v for v in rows(file)if v.get('sent')]
    folder=file.with_suffix('')
    h={u['stamp']:u for u in rows(folder/'inputs.jsonl')}
    @lru_cache(maxsize=64)
    def image(n):
        bgr=cv2.imread(str(folder/n))
        return np.stack(np.hsplit(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),2))
    def load(j,session):
        obs=h[a[j]['stamp']]
        pix=np.stack([image(v['images']['model'])for v in obs['window']])
        query=dict(q=obs['q'],state_rows=obs['plan']['state_rows'],execution=session)
        return pix,query,obs['history'],list(range(8))
    return a,load
def smoke(name,path,save_name):
    p=configuration(name)
    print('profile',name,p['duration'],flush=True)
    assert runner.uses_i1_pika_usb17(p) and p['duration']==30 and p['gripper_close_mm']==5 and p['gripper_open_mm']==55
    assert p['field_m6']['cube_mm']==30 and not outside_start([0.]*7,p)
    goals=dispatch_test(p,None)
    packet=packet_test(s)
    print('mock',goals,packet,flush=True)
    model=I2Ready(p)
    a,get=loadcase(path)
    pix,q,h,idx=get(0,0)
    for n in range(1,8):
        item=dict(q,state_rows=q['state_rows'][:n])
        y=model.predict_window(pix[:n],item,h[:n],idx[:n])
        assert y==item['q']and not model.trace['ready']
    expected=None
    for execution in [0,112,0,113]:
        xs=[]
        for j in range(8):
            args=get(j,execution)
            y=model.predict_window(*args)
            assert model.trace['ready']and model.trace['history']==8
            xs.append((y,model.trace['m6_stage'],model.trace['jaw_logits']))
        if expected is None:expected=xs
        else:assert expected==xs
    assert model.trace['jaw_goal_mm']==55.
    save(save_name,dict(model=name,profile_hash=hashlib.sha256(json.dumps(p,sort_keys=True).encode()).hexdigest(),
        predictor=sha(D/'ready_predictor.py'),source=sha(Path(__file__)),arm_sink='mock',usb_sink='mock',goals=goals,
        code='0x17',decoded=packet,duration=p['duration'],short_windows=7,prefix_repeats=4,repeat_equal=True))
    print('done')
if __name__=='__main__':smoke(sys.argv[2],Path(sys.argv[3]),sys.argv[4])
