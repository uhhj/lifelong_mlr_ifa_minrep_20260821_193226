"""Replay the existing target calculation per block against the same feedback."""
from common import *
from bus import bounded_target,TargetGuardFault
def check(k):
    f=files[k]
    _,start,a,h=get(f)
    ref=fk(state[[m['close'] for m in marks if m['split']=='train'],:6])[0]
    result=[]
    for name in ['old','aligned']:
        data=np.load(root/f'{name}_field{k}.npz')
        ids=data['ix']
        peaks=[]
        rows=[]
        fails=[]
        one=[]
        for j,i in enumerate(ids):
            if not 64<=i<=104:continue
            refq=a[i-1]['sent']
            anchor=np.array(a[i]['q'][:6])
            targets=solve(anchor,data['rel'][j])
            ts=a[i-1]['mono_ns']
            for b in range(i,i+8):
                off=h[b]['plan']['offset']
                jaw=5 if data['jaw'][j,off] in [1,2] else 55
                goal=targets[off].tolist()+[jaw]
                dt=(a[b]['mono_ns']-ts)*1e-9
                ts=a[b]['mono_ns']
                if b==i:
                    single=bounded_target(goal,a[b]['measured_at_send'],refq,dt,b3_tracking=True,arm_only=True)
                    pair=fk(np.array([refq[:6],single]))[0]
                    one.append([int(i),*np.round(pair[:,2],3).tolist(),*np.round(np.linalg.norm(pair[:,None]-ref,axis=2).min(1),3).tolist()])
                try:
                    out=bounded_target(goal,a[b]['measured_at_send'],refq,dt,b3_tracking=True,arm_only=True)
                except TargetGuardFault as exc:
                    fails.append([int(i),int(b),str(exc)])
                    break
                peaks.append(np.max(abs(np.array(out)-a[b]['sent'][:6])))
                refq=out+[jaw]
            if fails and fails[-1][0]==i:continue
            z=fk(np.array([anchor,out]))[0]
            dist=np.linalg.norm(z[:,None]-ref,axis=2).min(1)
            rows.append([int(i),*np.round(z[:,2],3).tolist(),*np.round(dist,3).tolist()])
        result.append(dict(first=one,faults=fails,rows=rows,peak_rad=float(np.max(peaks))))
    return result
if __name__=='__main__':
    out=[check(k) for k in range(2)]
    save('command_test.json',out)
    print(out)
