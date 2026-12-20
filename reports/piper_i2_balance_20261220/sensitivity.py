"""Diagnostic intervention on archived target vectors only. These are not policies."""
from origin import *
from baseline import *
from short_response import displacement
from collections import Counter
from motion_history import describe
from response_data import xyz
from scipy.stats import spearmanr
def assess():
    begin(False)
    params,stat=kernel(samples('train'))
    views=val('aligned_series_private')['profiles']
    cases=[]
    table={}
    for i,g in enumerate(views):
        r=Recorded(i);b=Trace(r.sent,g['windows']['gripped'])
        ref=cached('aligned',i)
        p=numpy(ref['p'])[:,:6]
        x=fk(b.q)[0]
        h=numpy(frozen(i)['q'])[:,:,:6].astype(float)
        v=geom(b.q,p)
        dx=np.stack([displacement(h[:,j],b.q) for j in (-2,-3,-4,-6,-8)],1)
        if i==3:
            area='empty'
            seg=g['windows']['slip']
        else:
            area='m7' if i==5 else 'hold'
            seg=b.segment
        ix=b.windows(6,seg)
        table[i]=dict()
        for a,bias in [('source',0.),('joint_zero',0.),('vertical_half',.5),('vertical_one',1.),('vertical_1.5',1.5),('vertical_minus',-.5),
                       ('pure',0.),('faster',0.),('ease',0.),('elastic',0.),('mild',0.)]:
            new=v.copy()
            if a=='joint_zero':new[:]=0
            elif a=='elastic':new[:,2]+=-.38*dx[:,1,2]
            elif a=='mild':new[:,2]+=-.18*dx[:,1,2]
            elif a=='pure':new[:,[0,2,3,4,5]]=0.
            elif a=='faster':new[:,1]*=1.17
            elif a=='ease':new[:,1]*=.81
            else:new[:,2]+=bias
            incs=inverse(b.q,new-v)
            goal=p+incs
            goal=goal+inverse(goal,new-geom(b.q,goal))
            if a=='joint_zero':goal=b.q
            if a=='source':goal=p
            ar=dict(ref,p=torch.tensor(np.c_[goal,numpy(ref['p'])[:,6]]))
            res=forecast(b,ar,params,6,'paired',seg)
            table[i][a]=[describe(res[k]) for k in ['measured','command']]
        print(i+1,[(k,o[0][1:6],o[0][6][2]) for k,o in table[i].items()],flush=True)
        fr=forecast(b,ref,params,6,'paired',seg)
        z=fr['measured'][:,2]
        j=ix[z<-2.]
        dd=fk(b.m[ix+6])[0]-fk(b.m[ix])[0]
        q=b.q[ix]
        if i==4 or i==5:
            out=np.c_[ix,x[ix],np.degrees(q),dx[ix,1,2],dd[:,2],z]
            print('down',rnd(out[np.isin(ix,j)].mean(0),2),'others',rnd(out[~np.isin(ix,j)].mean(0),2))
    write('sensitivity',dict(trials=table,at=clock()))
    print('PASS SENSITIVITY')
if __name__=='__main__':assess()
