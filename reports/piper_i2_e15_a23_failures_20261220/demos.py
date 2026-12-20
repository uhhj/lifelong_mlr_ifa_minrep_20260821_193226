"""Evaluate the unchanged arm policy on real training windows and grips.
Read-only replay with real or width-only replaced feedback.
"""
from replay import original, profile, torch, np, json, rnd, station, fk, motion, describe
from geometry import get_train
from collections import Counter

@torch.inference_mode()
def main():
    core=original.I2Ready(profile).core
    q,x,starts,marks,stamps=get_train()
    folder=station.parent.parent/'offline_diagnostics/i2_ode_wrist_20261216/cache'
    root=station.parent/'offline_training/incremental_i2_original_20261217'
    images=np.load(folder/'images.npy',mmap_mode='r')
    target=fk(np.load(folder/'command.npy')[:,:6])[0]
    ix=np.load(root/'windows.npz')['I2_train']
    valid=ix[ix[:,0]<len(q),-1]
    output={}
    def classify(rows):
        m=np.array(rows)
        return dict(n=len(m),gt=describe(m[:,:3]),pred=describe(m[:,3:6]),with_55=describe(m[:,7:10]),
                    modes=dict(Counter(m[:,6].astype(int).tolist())),modes55=dict(Counter(m[:,10].astype(int).tolist())),
                    x_error=rnd((m[:,3]-m[:,0]).mean()),z_error=rnd((m[:,5]-m[:,2]).mean()),
                    xyz_med=rnd(np.median(m[:,11:14],0),2),width_med=rnd(np.median(m[:,14]),2))
    for s,(close,release,cube,drop,push)in zip(starts,marks):
        good=valid[(valid>=s+7)&(valid<close)]
        area={str(y):int(good[np.argmin(abs(x[good,1]-y))]) for y in [110,130,140,150,160,170]}
        for name,start,stop in [('grab',close,release),('let_go',release,cube),('pick',cube,drop),('deposit',drop,push),('push',push,push+21)]:
            g=valid[(valid>=start)&(valid<stop)]
            if len(g):area[name]=int(g[0])
        for k,i in area.items():
            rows=q[i-7:i+1].copy()
            views=images[i-7:i+1].transpose(0,1,3,4,2)
            data=[*(target[i]-x[i])]
            for replace in [False,True]:
                if replace:rows[:,6]=55
                query=dict(q=rows[-1].tolist(),state_rows=rows.tolist(),execution=1)
                y=core.predict_window(views,query,stamps[i-7:i+1],list(range(8)))
                data.extend([*motion(y,q[i]),core.trace['component']])
            output.setdefault(k,[]).append(data+[*x[i],q[i,6]])
    print(json.dumps({k:classify(v)for k,v in output.items()},allow_nan=False))
if __name__=='__main__':main()
