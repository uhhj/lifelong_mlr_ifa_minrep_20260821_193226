"""Fit the displacement and pose channels to both slow and high frequency trajectories.
Models are immutable. Calibration and ranking use only the original train/validation tensors."""
from joint5 import *
def examples(sp,m):
    b=bank(sp)
    raw=dense(b)
    t=prior_table(m,raw);z=[]
    for e,ix in enumerate(episodes(b)):
        ids=ix[(b['j'][ix]>=b['landmarks'][e,2])&(b['j'][ix]<b['landmarks'][e,6])]
        out,cc,p=autoreg(t,ids)
        q=b['q'][ids,-1,:6]
        tp=decode(q,out)
        for r in np.split(np.arange(len(ids)),np.where((np.diff(b['j'][ids])!=1)|~b['valid'][ids[:-1]]|~b['valid'][ids[1:]])[0]+1):
            if len(r)>=17:z.append((q[r],tp[r],p[r,1],e))
    return z
def scales(sp,m):
    points=examples(sp,m)
    if sp=='train':assert len(set(x[3]for x in points))==50
    return points
def covs(segments,n):
    x=np.concatenate([np.c_[roll(q,n),roll(t-q,n)]for q,t,*_ in segments])
    x[:,:n]-=x[:,:1]
    x=np.rad2deg(x)
    return x.T@x/len(x)
def coefficients(cov,sigma,ratio,beta,side=4.):
    n=12
    a=np.arange(n)
    f=np.linspace(side,13.7,100)
    z=np.exp(2j*np.pi*f[:,None]*a/29)
    ant=(z.conj().T@z).real/len(z)
    kernel=cov.copy()
    kernel[:n,:n]+=sigma**2*(ant+.08*np.eye(n))
    kernel[n:,n:]+=(sigma*ratio)**2*(ant+.16*np.eye(n))
    moments=[np.r_[a*0+1,a*0],np.r_[a,a*0],np.r_[a*0,a*0+1]]
    v=[1.,0.,1.]
    if beta!=None:
        moments.append(np.r_[a*0,a]);v.append(beta)
    c=np.stack(moments,1)
    goal=cov[:,0]+cov[:,n]
    mat=np.block([[kernel,c],[c.T,np.zeros((len(v),len(v)))]])
    return np.linalg.solve(mat,np.r_[goal,v])[:2*n].reshape(2,n)
def generate(model):
    cv=covs(scales('train',model),12)
    c2=covs([(q[:-3],q[3:])for q,t,_ in runs('train')if len(q)>=15],12)
    raw=get('joint_val')['val']['spec']
    for sigma in [.55,1.1,1.9,3.5]:
        for ratio in [.7,1.65,3.]:
            for beta in [None,.30,1.]:
                for w in [.2,.8]:
                    for slope in [1.,3.]:
                        ab=coefficients(w*cv+(1-w)*c2,sigma,ratio,beta)
                        yield dict(raw,weights=ab,from_cov=[sigma,ratio,beta,w,slope],d_weight=slope,
                                   q_weight=.62/slope)
def prepare(sp,m):
    rs=multi=[]
    for i,(q,t,p,e)in enumerate(scales(sp,m)):
        v=np.arange(len(q))[:,None];a=np.arange(6)[None]
        for j in (0,1,2,3):
            delta=np.sin(2*np.pi*v*[5.,6.,7.,8.][i%4]/29.+a*.52+.1)
            d=np.sin(2*np.pi*v*[7.,5.,6.,7.][i%4]/29.+a*.69-.3)
            h=np.deg2rad(np.array([.13,.33,.2,.32,.55,.21]))
            u=q+(delta*h if j in (1,2)else 0.)
            a0=u+t-q+(h*(d*2.1+1.3*delta)if j in (2,3)else 0.)
            b=channels(u,a0,12)
            multi.append(tuple([r[11:]for r in b]+[t[11:],np.full(len(t)-11,j),p[11:]]))
    return [np.concatenate([r[i]for r in multi])for i in range(9)]
def fidelity(x,s):
    q=mix(x[:6],s)
    u,k,w=x[6:]
    err=np.rad2deg(np.linalg.norm(q-u,axis=1))
    vals=[]
    for j in range(4):
        idx=k==j
        vals.append(np.sqrt(np.mean(err[idx]**2)))
    xy=pose(q[k==0])-pose(u[k==0])
    e=np.linalg.norm(xy[:,:3],axis=1)
    wm=w[k==0]
    return dict(rms=vals,shift=np.percentile(e,[50,95]),at_wait=np.sum(wm*e)/np.sum(wm))
def metrics(s,x,y):
    t=fidelity(x,s);p=grade(s,y)
    r=p['rms'];u=t['rms'];c=p['clean']
    z=(c[0]+.18*c[1]+10*p['reverse']+.5*t['shift'][0]+.12*t['shift'][1]+.55*t['at_wait']+
         9*(r[2]+r[3])+10*(u[2]+u[3])+4*(r[1]+u[1]))
    return dict(demo=p,model=t,score=z,spec=s)
def main():
    init();m=restore();x=prepare('val',m);y=validation('val')
    scores=[metrics(s,x,y)for s in generate(m)]
    prev=metrics(get('joint_val')['val']['spec'],x,y)
    scores.append(prev)
    scores.sort(key=lambda a:a['score'])
    best=scores[0];s=best['spec']
    out('spectral_val',dict(val=best,count=len(scores),original=prev,leaders=scores[:3],lock=sha(D/'choice.json')))
    emit('VAL',s['from_cov'],best['score'],prev['score'],best['demo']['clean'],best['model']['shift'],best['model']['at_wait'])
    emit('control',prev['demo']['clean'],prev['model']['shift'],prev['model']['at_wait'])
    probe(s,'spectral_archive')
    emit('DONE')
if __name__=='__main__':main()
