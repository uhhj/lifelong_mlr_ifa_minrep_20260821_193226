"""Interpret real-data extrapolation and the neutral reference in development."""
from origin import *
from derivatives import design
from references import *
def inspect():
    begin(False)
    params,_=kernel(samples('train'))
    reads=[Recorded(i)for i in range(6)]
    models=result('surface')['coeffs'][1]
    archive=val('aligned_series_private')['profiles']
    for i,r in enumerate(reads):
        if i==3:continue
        b=Trace(r.sent,archive[i]['windows']['gripped'])
        a=cached('aligned',i);q=b.q
        h=numpy(frozen(i)['q'])[:,:,:6].astype(float)
        x0=fk(q)[0]
        f=np.c_[x0,x0-fk(h[:,-3])[0],x0-fk(h[:,-6])[0],np.degrees(q)]
        z=np.stack([design(f,v['method'])@np.asarray(v['coefs'])for v in models[1::3]],1)
        ix=b.windows(6)
        raw=forecast(b,a,params,6,'paired',b.segment)['measured']
        zero=forecast(b,dict(a,p=torch.tensor(np.c_[q,numpy(a['p'])[:,6]])),params,6,'paired',b.segment)['measured']
        xv=x0[ix]
        dt=(b.t[ix]-b.stamp[ix])/1.e6
        for label,lo,hi in [('late',0,110),('mid',110,175),('deep',175,208),('near',208,235)]:
            k=np.flatnonzero((xv[:,1]>lo)&(xv[:,1]<=hi))
            if len(k)<3:continue
            j=ix[k]
            print(i+1,label,len(k),rnd([np.mean(r) for r in [xv[k,2],raw[k,2],zero[k,2],f[j,3],f[j,4],f[j,5],dt[k]]],2),
               rnd(z[j].mean(0),2))
    print('PASS UNDERSTAND')
if __name__=='__main__':inspect()
