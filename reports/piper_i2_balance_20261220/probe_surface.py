"""Offline sensitivity of causal label regressions on replay, before fitting the GMM.
Do not use these annotated segments during inference or gradient training."""
from origin import *
from derivatives import design
from references import *
def evaluate_labels():
    begin(False)
    params,_=kernel(samples('train'))
    reads=[Recorded(i) for i in range(6)]
    models=result('surface')['coeffs'][1]
    archive=val('aligned_series_private')['profiles']
    rows=[]
    for i,r in enumerate(reads):
        b=Trace(r.sent,archive[i]['windows']['gripped'])
        a=cached('aligned',i)
        q=b.q
        h=numpy(frozen(i)['q'])[:,:,:6].astype(float)
        x0=fk(q)[0]
        f=np.c_[x0,x0-fk(h[:,-3])[0],x0-fk(h[:,-6])[0],np.degrees(q)]
        raw=numpy(a['p'])[:,:6]-q
        d=geom(q,q+raw)
        curves=[]
        for term in models:
            z=design(f,term['method'])@np.asarray(term['coefs'])
            target=d.copy()
            target[:,2]+=z
            goal=objective_shift(q,raw,target)
            pred=dict(a,p=torch.tensor(np.c_[goal,numpy(a['p'])[:,6]]))
            w=forecast(b,pred,params,6,'paired',b.segment)
            assert w['ok'].all()
            curves.append(w['measured'])
        rows.append(curves)
    for j,term in enumerate(models):
        tr=np.vstack([entries[j]for entries in rows[:5]])
        a=indicators(tr);b=indicators(rows[-1][j])
        print(term['method'],term['ridge'],[a[k]for k in ['down','up','straight','side']],indicators(rows[4][j])['down'],b['down'],b['up'],flush=True)
    print('PASS LABEL PROBES')
if __name__=='__main__':evaluate_labels()
