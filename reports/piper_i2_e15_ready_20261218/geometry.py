"""Distance to a recorded training handle-close pose, not finger-to-handle distance."""
from optimize import *
from archived import boundaries
@torch.inference_mode()
def run(s):
    src.ch.setup();audit(s)
    ctx=init_stage(s)
    data,d=split('train')
    def position(x):return ctx[0].fk(array(x)[...,-7:-1].astype(float))[0]
    ii=[k[np.where(d['j'][k]>=e[0])[0][0]]for k,e,_ in d['es']]
    b=position(data['x'][0,ii])
    offsets=[int(d['j'][q]-r[1][0])for q,r in zip(ii,d['es'])]
    logs=[]
    for i in range(8):
        db=database(i,True);k=boundaries(array(db['cmd']))[0]
        a=position(db['x'][0])
        dist=np.linalg.norm(a[:,None]-b,axis=2).min(1)
        logs.append(dict(i=i,ref=int(k),at_mm=float(dist[k]),leading_18_min=float(dist[k-18:k].min()),
                   next_18_min=float(dist[k:min(len(dist),k+18)].min())))
    stats=[]
    for order in range(5):
        cols=[]
        for k,e,o in d['es']:
            j=e[order];w=d['q'][j:j+45,6]
            delta=(w-w[0])*(1 if order%2 else -1.)
            cols.append([w[0],field.first(delta>=1.)if np.max(delta)>=1 else 45.])
        stats.append(np.percentile(cols,[0,10,50,90,100],axis=0).round(2).tolist())
    save('geometry',dict(training_poses=len(b),offsets=offsets,field=logs,opening_lag=stats))
    print('done',flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
