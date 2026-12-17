from inputs import *
import time,hashlib
key='I2-Drawer-J35-E03-M4-5-20261217'
files=[f for f in sorted(logs.glob('20261217_*'+key+'.jsonl')) if f.name[9:15] in ['154455','154701','154754','154856']]
from scipy.spatial.transform import Rotation
def rot_deg(R):
    return float(np.linalg.norm(Rotation.from_matrix(R).as_rotvec())*180/np.pi)
def compare():
    items=[]
    for k,f in enumerate(files,1):
        t,q,p,x,c,g,a,h=calc(f)
        R=fk(q[:,:6])[1]
        for i,j in zip(g[1::2],g[2::2]):
            if i>350:continue
            ids=np.arange(i,j)
            n=ids[np.argmin(abs(q[ids,6]-16))]
            middle=ids[np.argmin(abs(q[ids,6]-31))]
            items.append((k,i,n,x[n],R[n],R[i],q[i],x[i],middle,q[n],x[middle],R[middle]))
    s=items[0]
    data=[]
    for k,i,n,pos,r,rop,op,xyz,mid,qn,pm,rm in items:
        data.append(dict(trial=k,at=int(i),at16=int(n),mid=int(mid),q=field(np.rad2deg(op[:6])),close_xyz=field(xyz),
            xyz=field(pos),mid_xyz=field(pm),orientation=field(r),vs1=field(rot_deg(r@s[4].T)),initial_vs1=field(rot_deg(rop@s[5].T)),
            relative_pos=field(pos-s[3]),rotation_close_to_16=field(rot_deg(r@rop.T))))
    return data
if __name__=='__main__':print(json.dumps(compare()))