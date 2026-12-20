"""Relative pose and short motion changes before grip. Uses the same private inputs as geometry.py."""
from geometry import parse, get_train, np, n1, show, fk

def rotation_deg(a,b):
 v=(np.einsum('...ij,...ij->...',a,b)-1)*.5
 return np.degrees(np.arccos(np.clip(v,-1,1)))

def compare():
 q0,x0,starts,marks,stamps=get_train()
 targets=range(5,10)
 def by_depth(n):
  a,t,ts,q,p,u,m,w,intents,xyz,R,c=parse(n)
  idx=[int(np.argmin(abs(xyz[:c+1,1]-v)))for v in (70,90,110,130,140,150,160)]
  return xyz[idx],R[idx],xyz[c],R[c],R[0],q[idx,:6]
 refs=[by_depth(n)for n in targets]
 result=[]
 for n in [0,1]:
  x,r,xc,rc,initial,qs=by_depth(n)
  a,t,ts,q,p,u,m,w,intents,xyz,R,c=parse(n)
  i=[92,87][n]
  lo=int(np.argmin(abs(xyz[:i,1]-130)))
  inds=np.arange(lo,i)
  raw=fk(p[:,:6])[0]-xyz
  send=fk(u[:,:6])[0]-xyz
  def describe(u):
   vec=u[inds]
   return dict(n=len(vec),positive_x=int((vec[:,0]>0).sum()),negative_z=int((vec[:,2]<0).sum()),mean_mm=n1(vec.mean(0),3))
  alt=refs[0]
  cand=fk(q0[marks[:,0],:6])[1]
  result.append(dict(depths=[70,90,110,130,140,150,160],
   start_deg=n1(rotation_deg(alt[4],initial),2),
   angle_deg=n1(rotation_deg(r,alt[1]),2),at_close_deg=n1(rotation_deg(rc,alt[3]),2),
   delta_to_m7_xyz=n1(x-alt[0],2),delta_to_m7_xyz_close=n1(xc-alt[2],2),
   at160_joints_delta_deg=n1(np.degrees(qs[-1]-alt[5][-1]),2),
   xz_vs_m7_refs_at160=n1(np.array([x[-1]-v[0][-1]for v in refs])[:,[0,2]],2),
   rotation_nearest_close_deg=n1(rotation_deg(rc,cand).min(),2),
   early_raw=describe(raw),early_sent=describe(send),
   traveled=n1(xyz[i]-xyz[lo],2),xyz_at_lowest=n1(xyz[np.argmin(xyz[:c,2])],2)))
 return result
if __name__=='__main__':show(compare())
