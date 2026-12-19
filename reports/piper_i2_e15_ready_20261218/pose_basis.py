"""Fit a small continuous pose basis using only 50 training episodes."""
from optimize import *
def basis(s):
    src.ch.setup()
    audit(s);ctx=init_stage(s)
    data,d=split('train')
    assert len(d['es'])==50
    x=array(data['x'][0,:,271:277])
    rows=[]
    for h in range(5):
        groups=[]
        for k,e,_ in d['es']:
            local=k[(d['ok'][k])&(abs(d['j'][k]-e[h])<=3)]
            if len(local):groups.append(x[local].mean(0))
        assert len(groups)>=45
        groups=np.stack(groups).astype('f')
        center=np.median(groups,axis=0)
        scale=np.sqrt(groups.var(0)+np.array([.065,.065,.08,.18,.18,.18])**2)
        rows.append((center,scale))
    mu,sigma=np.transpose(np.asarray(rows,dtype=np.float32),(1,0,2))
    h=private('moments',dict(center=torch.from_numpy(mu),scale=torch.from_numpy(sigma)))
    save('basis',dict(model=h,code=sha(Path(__file__)),data=read(ROOT/'preflight.json')['train']['window_hash'],
                       source='train',episodes=50))
    print('done',flush=True)
if __name__=='__main__':basis(Path(sys.argv[1]))
