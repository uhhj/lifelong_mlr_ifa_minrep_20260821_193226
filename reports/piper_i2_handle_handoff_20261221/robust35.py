"""Matched-history sensitivity. Frozen upstream features, no actions applied. No fitting imports are run."""
from paired_path import *
from scene35 import width
def run(model,i,net,tag):
    report=read(D/(tag+'_field_%d.json'%i))
    tr=dict(np.load(D/(tag+'_%d.npz'%i)))
    assert sha(D/(tag+'_%d.npz'%i))==report['private_digest']
    candidate=tr['candidate'];old=tr['base']
    last=[42,560,898,212][i]
    model.reset_history()
    features=[];q=[]
    for j,(_,args,msg,u)in enumerate(scan(i)):
        y=model.predict_window(*args)
        assert np.max(abs(old[j]-np.array(y)))<.00002
        x=model.first._input()[0]
        features.append(causal_input(x,args[0][-1,0],model.pick4.cp))
        if j==last:break
    data=np.concatenate(features);n=len(data)
    prev=np.r_[55.,old[:n-1,6]]
    ac=(prev==5.)
    prog=tr['travel'][:n].astype('f')
    def pred(x=data,p=prog):
        z=array(net(torch.tensor(x),torch.tensor(p),torch.tensor(x[:,22])))[:,0]
        pos=np.flatnonzero(ac&(z>0))
        posall=np.flatnonzero(ac)
        vv=dict(first=int(pos[0])if len(pos)else None,n=len(pos),best=round(float(z[ac].max()),4))
        if len(pos):
            r=int(pos[0]);vv['t']=round(tr['dt'][r],4);vv['mm']=round(float(p[r]),3)
        return vv
    none=pred()
    assert none['first']==(report['releases'][0]['idx'] if report['releases']else None)
    x=data.copy();x[:,15:23]=3.
    scores={'matched':none,'empty':pred(x)}
    for value in [-.4,.4]:
        x=data.copy();x[:,15:23]+=value
        scores['width_%g'%value]=pred(x)
    for value in [-2.,2.]:
        scores['travel_%g'%value]=pred(p=prog+float(value))
    for b in [-7,7]:
        x=data.copy();x[:,23:95]+=b
        scores['top_brightness_%g'%b]=pred(x)
    for b in [-1,1]:
        x=data.copy();x[:,23:95]=data[:,23:95].reshape(n,2,36)[:,:,np.clip(np.arange(36)-b,0,35)].reshape(n,72)
        scores['top_rows_%g'%b]=pred(x)
    p,d=record(i);msgs=[z for z in rows(p)if z.get('sent')]
    gap={}
    def check_width(j):
        w=np.array([width(cv2.imread(str(d/msgs[t]['images']['scene'])))for t in range(j-5,j+1)])
        return round(float(np.nanmedian(w)),3)if np.isfinite(w).sum()>=3 else None
    for k,m in [('first',none['first']),('original',last),('M7',210 if i==3 else None)]:
        if m is None:continue
        gap[k]=check_width(m)
    meta=dict(i=i+1,n=n,measurements=gap,cases=scores)
    print(i,meta,flush=True)
    return meta
@torch.inference_mode()
def main():
    init();torch.set_num_threads(1);tag=sys.argv[1];net=chosen(tag)
    model=JointView(read(S/'profiles.json')[ID])
    with torch.jit.optimized_execution(False):checks=[run(model,i,net,tag)for i in (1,2,3)]
    save(tag+'_sensitivity',dict(field=checks,locked=read(D/(tag+'_lock.json'))['sha']))
    print('PASS')
if __name__=='__main__':main()