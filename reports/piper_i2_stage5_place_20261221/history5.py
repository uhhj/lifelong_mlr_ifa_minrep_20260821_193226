"""Causal eight-frame state estimation for the fifth-stage motion branch.
Use all eight measured samples to estimate pose differences with a preserved DC and linear trend.
The original classification and timing always come from the unmodified observed history."""
from joint5 import *
from replay5 import arcs
def matrix(data,err,beg,reg,degree=1):
    a=np.arange(8,dtype=float)
    linear=np.stack([a**k for k in range(degree+1)],1)
    z=np.exp(2j*np.pi*np.linspace(beg,11.,120)[:,None]*a[None]/30.)
    cov=(z.conj().T@z).real/len(z)
    h=data+err**2*(cov+reg*np.eye(8))
    tgt=data[:,[0,4,7]]
    M=np.block([[h,linear],[linear.T,np.zeros((len(linear.T),len(linear.T)))]])
    v=np.linalg.solve(M,np.vstack([tgt,linear[[0,4,7]].T]))[:8]
    assert np.max(abs(linear.T@v-linear[[0,4,7]].T))<1.e-8
    return v
def choices():
    b=bank('train')
    z=np.rad2deg(b['q'][b['valid'],:,:6]).transpose(0,2,1).reshape(-1,8)
    z-=z.mean(1,keepdims=True)
    C=z.T@z/len(z)
    yield dict(name='identity',coef=np.eye(8)[:,[0,4,7]])
    for deg in [1,2]:
        for std in [.08,.20,.5,1.,2.]:
            for floor in [4.8,6.]:
                for reg in [.04,.30]:
                    yield dict(name='estimated',degree=deg,std=std,start=floor,regularizer=reg,coef=matrix(C,std,floor,reg,deg))
def history_view(obs,mat):
    return np.einsum('nkj,ks->nsj',obs[:,:,:6],np.asarray(mat))
def dyn(h,mat):
    return pose(history_view(h,mat).reshape(-1,6)).reshape(-1,3,6)
def motion(net,h,mat,goal,base,scores,prev,vis,s):
    f=pack_input(dyn(h,mat),h[:,:,6],goal,base,scores,prev,vis)
    with torch.inference_mode():
        aa,_=net(torch.from_numpy(f))
        return np.sum(aa.numpy()*s[:,:,None],axis=1)
def draws(b,x,net):
    f=feature(x)
    table=prior_table(net,f)
    p=[];prev=[];which=[]
    for e,ix in enumerate(episodes(b)):
        j=ix[(ix>x['starts'][e])&(b['j'][ix]<b['landmarks'][e,6])]
        d,c,s=autoreg(table,j)
        which.extend(j);p.extend(s);prev.extend([0]+list(c[:-1]))
    v=np.asarray(which)
    val=b['valid'][v]
    v=v[val]
    return v,np.array(p)[val],np.array(prev)[val]
def learn():
    init()
    b=bank('val')
    m=restore()
    u=prefix('val');x=prior_data(b,u)
    i,p,c=draws(b,x,m)
    q=b['q'][i]
    def predict(x0,t):
        return motion(m,x0,t,x['goal'][i],x['base'][i],x['jaw'][i],c,x['vis'][i],p)
    target=predict(q,np.eye(8)[:,[0,4,7]])
    y=[]
    for f in [4.6,5.7,6.6,7.4,8.4,9.2]:
        ht=np.arange(8)[None,:,None]+b['j'][i,None,None]
        w=np.sin(ht*2*np.pi*f/30.+np.arange(6)[None,None,:]*.53)
        h=q.copy();h[:,:,:6]+=w*np.deg2rad(np.array([.12,.30,.26,.30,.54,.17]))
        y.append(h)
    info=[]
    for spec in choices():
        mat=spec['coef']
        clean=predict(q,mat)
        err=np.linalg.norm(clean[:,:3]-target[:,:3],axis=1)
        z=np.stack([predict(x1,mat)for x1 in y])
        rms=np.sqrt(np.mean(np.sum((z-target[None])**2,axis=2)))
        high=np.sqrt(np.mean(np.sum((z-clean[None])**2,axis=2)))
        dev=np.percentile(err,[50,95])
        truth=np.linalg.norm(clean[:,:3]-b['teacher'][i,:3],axis=1)
        score=2.*high+rms+dev[0]+.18*dev[1]+.25*np.mean(truth)
        info.append(dict(score=score,clean=dev,combined=rms,noise=high,observed=np.mean(truth),spec=spec))
    base=info[0];info.sort(key=lambda a:a['score'])
    top=info[0];v=dict(best=top,raw=base,count=len(info),motion=sha(D/'joint_val.json'),head=sha(D/'choice.json'))
    out('history_val',v)
    emit('base',base['noise'],base['observed'],'best',top['noise'],top['observed'],top['clean'])
def combine(u,x,n,spec,history):
    i=x['pick']
    z=composed(u,x,n,get('stability')['design'])
    c=history['coef']
    p=z['unsmoothed'].copy();j=z['ix'];s=z['probs']
    v=np.r_[0,[int(np.argmin(abs(MM-k)))for k in p[j[:-1],6]]]
    d=motion(n,x['q'][j],c,x['goal'][j],x['base'][j],x['jaw'][j],v,x['vis'][j],s)
    q=x['q'][j,-1,:6]
    y=decode(q,d)
    blend=np.where(u['jointview'][j],u['blend'][j],1.)
    p[j,:6]=u['p'][j,:6]+blend[:,None]*(y-u['core'][j])
    final=full(u,p,spec)
    return dict(smoothed=final,unsmoothed=p,ix=j,delta=d,probs=s)
def assess():
    s=get('joint_val')['val']['spec'];hist=get('history_val')['best']['spec'];net=restore()
    r=[]
    for i in range(3):
        b=cached(i);x=field_data(b);z=combine(b,x,net,s,hist);p=z['smoothed']
        a,c=cumulative(b,p);band=arcs(b,a)
        r.append(dict(native=c,emulated=band))
        emit(i,c,[(k,float(round(d['x'],3)),float(round(d['total_deg'],3)))for k,d in band.items()])
    out('history_archive',r)
if __name__=='__main__':learn();assess()
