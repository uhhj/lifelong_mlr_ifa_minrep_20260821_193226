"""Identify local projected motion using within-demonstration differences only."""
from anchors import *
from sight import bands
from scipy.optimize import least_squares
def solve():
    b=frames();q=b['state'][:,:6];p,R=fk(q)
    w=b['state'][:,6]
    rows=[]
    e=read(D/'anchors_train_private.json')
    for z in e:
        if not z:continue
        j=np.arange(z['c']-13,z['peak']+3)
        c=bands(b['images'][j,1])
        x=c[:,[3,6,9]].mean(1)
        for h in (2,5,9):
            if len(j)<=h:continue
            ix=j[:-h];iy=j[h:]
            u=np.swapaxes(R[ix],-1,-2)
            r=u@R[iy];v=.5*(r-r.transpose(0,2,1))[:,[2,0,1],[1,2,0]]
            dx=(u@(p[iy]-p[ix])[...,None])[...,0]
            support=(w[iy]>28)&(p[ix,1]>160)&(p[iy,1]>170)
            line=np.c_[dx,v*100,x[h:]-x[:-h],p[iy]-p[ix]]
            rows.extend(line[support])
    a=np.array(rows)
    def run(v):
        x=a[:,v]
        y=a[:,6]
        def f(q):return x@q-y
        r=least_squares(f,np.zeros(len(v)),loss='soft_l1',f_scale=1.)
        return dict(slopes=r.x.round(4),residual=np.percentile(abs(f(r.x)),[50,90]).round(3))
    info=dict(n=len(a),local=run([0,1,2,3,4,5]),world=run([7,8,9,3,4,5]),dense=run([7,8,9]))
    save('calibration.json',info)
    log(info)
if __name__=='__main__':solve()
