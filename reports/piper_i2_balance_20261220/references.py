"""Training-label and neutral references for diagnosing replay residuals.
These interventions require offline event alignment. None is a runtime policy."""
from origin import *
from field import *
def objective_shift(q,v,r):
    m=geom(q,q+v)
    d=r-m
    sol=q+v+inverse(q+v,d)
    sol+=inverse(sol,r-geom(q,sol))
    return sol
def analyze():
    begin(False)
    w,stats0=kernel(samples('train'))
    info=val('aligned_series_private')['profiles']
    table=result('training_response')['kernel']['7']
    all0=[]
    for i in range(6):
        r=Recorded(i);seg=info[i]['windows']
        b=Trace(r.sent,seg['gripped'])
        s=seg['slip']if i==3 else b.segment
        a=cached('aligned',i)
        q=b.q
        p=numpy(a['p'])[:,:6]
        intent=geom(q,p)
        xyz=fk(q)[0]
        corr=np.interp(xyz[:,1],table['depth'],table['fit'])
        hist=numpy(frozen(i)['q'])[:,:,:6].astype(float)
        diff=displacement(hist[:,-3],q)
        all0.append({})
        methods={'zero':(0,0),'old':(0,0)}
        if i==3:
            methods.update({'in':(.4,0),'back':(-.4,0),'delay':(0,.18),
                'follow':(0,.32),'slow':(-.13,.06),'reduce':(.16,.08)})
        else:
            methods.update({'a':(.6,0),'b':(1.,0),'c':(1.6,0),'d':(1.,.18),'e':(1.,.30),'f':(1.45,.16)})
        for key,(p0,p1) in methods.items():
            new=intent.copy()
            if i==3:
                new*=0
                new[:,1]=p0+diff[:,1]*p1
                goal=objective_shift(q,np.zeros_like(q),new)
            else:
                new[:,2]=intent[:,2]*.52+p0*corr-p1*diff[:,2]
                goal=objective_shift(q,p-q,new)
            if key=='old':goal=p
            if key=='zero':goal=q
            a1=dict(a,p=torch.tensor(np.c_[goal,numpy(a['p'])[:,6]]))
            x=forecast(b,a1,w,6,'paired',s)
            assert x['ok'].all()
            all0[i][key]=x['measured'],x['command']
    agg={}
    for label,rows in [('hold',[0,1,2,3+1]),('fifth',[4]),('m7',[5]),('slip',[3])]:
        agg[label]={}
        for k in all0[rows[0]]:
            g,h=[indicators(np.vstack([all0[i][k][j] for i in rows]))for j in range(2)]
            keylist=['down','up','side','out','straight']
            if label!='slip':
                print(label,k,[g[x]for x in keylist])
            else:print(label,k,[z[x]for z in (h,g) for x in ('push','out')],[z['mean'][1]for z in [h,g]])
            agg[label][k]=[g,h]
    assert verify()
    write('targets_development',dict(data=agg,kind='diagnostic',hold_ids=[1,2,3,5],at=clock()))
    print('PASS REFERENCE')
if __name__=='__main__':analyze()
