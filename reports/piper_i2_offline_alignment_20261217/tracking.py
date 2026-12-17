"""Short-window follower sensitivity, using only pre-window logged transitions."""
from common import *
from bus import bounded_target,TargetGuardFault

def analyze(k):
    _,_,a,h=get(files[k])
    sent=np.array([r['sent'][:6] for r in a])
    measured=np.array([r['measured_at_send'][:6] for r in a])
    def features(u,q,i):
        return np.column_stack([u[i-j]-q[i] for j in range(4)]+[q[i]-q[i-1]])
    # Fixed ridge, independent axes. No transfer into policy weights or input.
    coefs=[]
    for j in range(6):
        X=np.stack([features(sent,measured,i)[j]for i in range(4,63)])
        y=np.diff(measured[4:64,j])
        coefs.append(np.linalg.solve(X.T@X+1e-5*np.eye(X.shape[1]),X.T@y))
    coef=np.stack(coefs)
    res=[]
    anchors=fk(state[[m['close']for m in marks if m['split']=='train'],:6])[0]
    for label in ['old','aligned']:
        src=np.load(root/f'{label}_field{k}.npz')
        blocks=[]
        for i,rel in zip(src['ix'],src['rel']):
            if not 64<=i<=104:continue
            u=sent.copy()
            q=measured.copy()
            cmd=solve(np.array(a[i]['q'][:6]),rel)
            peak=0.
            for j in range(i,i+8):
                dt=(a[j]['mono_ns']-a[j-1]['mono_ns'])*1e-9
                peak=max(peak,float(np.rad2deg(abs(u[j-1]-q[j])).max()))
                try:
                    u[j]=bounded_target([*cmd[j-i],55],[*q[j],55],[*u[j-1],55],dt,b3_tracking=True,arm_only=True)
                except TargetGuardFault:
                    blocks.append([int(i),round(peak,3),None])
                    break
                q[j+1]=q[j]+(features(u,q,j)*coef).sum(1)
            else:
                xyz=fk(np.array([q[i],q[i+8],measured[i+8]]))[0]
                dist=np.linalg.norm(xyz[:,None]-anchors,axis=2).min(1)
                blocks.append([int(i),round(peak,3),np.round([*xyz[:,2],*dist,np.linalg.norm(xyz[1]-xyz[2])],3).tolist()])
        res.append(blocks)
    return res
if __name__=='__main__':
    save('tracking.json',[analyze(i)for i in range(2)])
