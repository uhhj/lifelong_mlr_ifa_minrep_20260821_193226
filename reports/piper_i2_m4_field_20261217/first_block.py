from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M4-5-20261217'
files=[f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[9:15] in ['154455','154701','154754','154856']]
from scipy.spatial.transform import Rotation
from contextlib import redirect_stdout
from io import StringIO
import runner,torch
from bus import TargetGuardFault
from i1_native_can import bounded_i1_target
@torch.inference_mode()
def check():
    torch.cuda.set_per_process_memory_fraction(.22)
    torch.set_num_threads(3)
    net=runner.load_policy(runner.PROFILES[key])
    data=[]
    for f in files:
        t,q,p,x,c,g,a,h=calc(f)
        data.append((rgb(f,h[0]),np.array(h[0]['plan']['state_rows'],np.float32),q[0].astype('f'),p[:8]))
    result=[]
    for k,(images0,st,q,p) in enumerate(data):
        matched=1 if k in (0,3)else 0
        images1,st1,q1,_=data[matched]
        t,qraw,raw,x,c,g,a,h=calc(files[k])
        begin=get(files[k])[1]
        def one(view,rows,current):
            net.reset_history()
            net.rows=rows.copy()
            y=net._rollout(view[None],current,current)
            xyz,rot=fk(y[-1,:6])
            angles=Rotation.from_matrix(rot@fk(q[:6])[1].T).as_rotvec()*180/np.pi
            prev=begin['initial']
            last=begin['mono_ns']
            sent=[]
            fault=None
            for b,row in zip(y,a[:8]):
                delta=(row['mono_ns']-last)*1e-9
                try:prev=bounded_i1_target(b.tolist(),row['measured_at_send'],prev,delta,b3_tracking=True,arm_only=True)+[55.]
                except TargetGuardFault as exc:
                    fault=str(exc)
                    break
                last=row['mono_ns']
                sent.append(prev[:6])
            initial=fk(q[:6])[0]
            return y,dict(arm=field(np.rad2deg(y[-1,:6]-q[:6])),desired=field(xyz-initial),
                limited=field(fk(np.array(prev[:6]))[0]-initial)if not fault else None,first4=field(fk(np.array(sent[3]))[0]-initial)if len(sent)>=4 else None,rotvec=field(angles),fault=fault,
                max_delta_rad=round(float(np.max(abs(np.array(sent)-np.array([v['sent'][:6]for v in a[:len(sent)]])))),8))
        baseline,target=one(images0,st,q)
        assert np.max(abs(baseline-p))<1.e-5
        assert target['max_delta_rad']<1e-5,target
        variants=dict(original=target)
        for name in ['external','wrist','width','both','wrist_upper','wrist_lower','allq','constant55','shift_up','shift_down']:
            frames=images0.copy()
            v=st.copy()
            cur=q.copy()
            if name in ('external','both'):frames[:,0]=images1[:,0]
            if name in ('wrist','both'):frames[:,1]=images1[:,1]
            if name.startswith('shift_'):
                dy=-30 if name=='shift_up' else 30
                for n in range(8):
                    y=frames[n,1].transpose(1,2,0)
                    frames[n,1]=cv2.warpAffine(y,np.float32([[1,0,0],[0,1,dy]]),(192,144),borderMode=cv2.BORDER_REFLECT_101).transpose(2,0,1)
            if name=='width':v[:,6]=st1[:,6];cur[6]=q1[6]
            if name=='constant55':v[:,6]=55;cur[6]=55
            if name=='allq':v=st1.copy();cur=q1.copy()
            if name=='wrist_upper':frames[:,1,:,:100]=images1[:,1,:,:100]
            if name=='wrist_lower':frames[:,1,:,100:]=images1[:,1,:,100:]
            variants[name]=one(frames,v,cur)[1]
        result.append(dict(run=k+1,donor=matched+1,variants=variants))
    return result
if __name__=='__main__':
    with redirect_stdout(StringIO()):data=check()
    print(json.dumps(data))