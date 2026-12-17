from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M4-5-20261217'
files=[f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[9:15] in ['154455','154701','154754','154856']]
from scipy.spatial.transform import Rotation
def rot_deg(R):
    return float(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())*180/np.pi)
def inspect():
    out=[]
    ref=None
    hands=fk(state[np.array([m['hold']for m in train]),:6].astype(float))[1]
    origin=fk(state[np.array([m['start']for m in train]),:6].astype(float))[1]
    for k,f in enumerate(files,1):
        t,q,p,x,c,g,a,h=calc(f)
        R=fk(q[:,:6])[1]
        if ref is None:ref=R
        motor=np.array(rd(f.with_suffix('')/'pika_motor_history.json')['rows'])
        times=np.array([v['gripper_at_image']['stamp_ns']for v in a])
        bad=np.flatnonzero(motor[:,1]<1)
        qplan=np.array([v['plan']['state_rows']for v in h])
        out.append(dict(k=k,angles=field(np.rad2deg(q[0,:6])),xyz=field(x[0]),
            diff=[[j,field(t[j]),field(rot_deg(R[j]@ref[j].T)),field(q[j,6]),field(x[j])]for j in [0,8,24,48,72,96,104]],
            goal=field(h[0]['plan']['initial_uv']),
            near_hold=stat([rot_deg(r@R[g[1]+14].T)for r in hands]),near_start=stat([rot_deg(r@R[0].T)for r in origin]),
            min_in_window=field(qplan[:,:,6].min()),zero=[[int(z),round((motor[z,0]-a[0]['send_started_ns'])*1e-9,4),field(motor[z-1:z+2,1]),bool(motor[z,0]in times)]for z in bad[:6]]))
    return out
if __name__=='__main__':print(json.dumps(inspect()))