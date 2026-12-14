"""Choose the withdrawal regressor on validation data alone."""
from core import *
from retreat import direction_features, forecast


def main(station):
    axes=setup(station)
    from i1_eef_ik import fk
    dg=station.parents[1]/'offline_diagnostics'
    data=dg/'b3_drawer_state4_20261209/cache'
    marks=read(dg/'b3_drawer_state5_20261213/variants/J/phase_marks.json')
    state,valid,gap=[np.load(data/(k+'.npy'),mmap_mode='r') for k in ['state','gripper_valid','gap_after']]
    pos=fk(state[:,:6].astype(float))[0]
    def samples(split):
        ids=set(np.load(data/(split+'.npy')).tolist())
        xx=[];yy=[];episodes=[]
        for m in marks:
            if m['split']!=split:continue
            u=m['release']
            for i in range(u,m['stop']-8):
                if i not in ids or gap[i-7:i+8].any() or not valid[i-7:i+9].all() or gap[u:i].any():
                    continue
                xx.append(direction_features(pos[u],pos[i],state[i,6],axes))
                yy.append(pos[i+1:i+9]-pos[i])
                episodes.append(m['rank'])
        return np.array(xx),np.array(yy),np.array(episodes)
    x,y,ids=samples('train')
    va=samples('val')
    def assess(bank,ds):
        a,b,e=ds
        pred=np.stack([forecast(z,bank) for z in a])
        error=np.linalg.norm(pred-b,axis=-1)
        tail=np.linalg.norm(b[:,-1],axis=-1)
        means=[error[e==k].mean() for k in np.unique(e)]
        return dict(episodes=len(means),n=len(a),mm=r(np.mean(means)),
                    upward_steps=int(np.sum(pred[:,-1,2]>0)),mean_actual=vec(np.mean(b[:,-1],axis=0)@axes),
                    mean_pred=vec(np.mean(pred[:,-1],axis=0)@axes),mean_norm=r(tail.mean()))
    table={}
    for sigma in [.2,.35,.5,.75,1.]:
        bank=dict(x=x,y=y,sigma=sigma,axes=axes)
        table[sigma]=assess(bank,va)
    bank['sigma']=min(table,key=lambda s:table[s]['mm'])
    np.savez(ROOT/'retreat.npz',**bank)
    stats=dict(train_rows=len(x),train_demos=len(set(ids)),val=table,selected=bank['sigma'],
               sha=digest(ROOT/'retreat.npz'),test=assess(bank,samples('test')))
    save(ROOT/'retreat_scores.json',stats)
    print(stats['train_rows'],stats['train_demos'],stats['selected'],stats['test'])

if __name__=='__main__':main(Path(sys.argv[1]))
