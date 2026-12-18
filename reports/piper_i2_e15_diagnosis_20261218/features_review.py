"""Contrast canonical hidden inputs within the same log. Never train on these examples."""
from archived import *
import copy,cv2,torch,math
from functools import lru_cache
station=Path(sys.argv[1])
sys.path.insert(0,str(station))
sys.path.insert(0,str(PREV))
from replay import CacheCore,PROFILES
sys.path.insert(0,str(CHAIN))
from chain_utils import setup,audit,original,features,branches,selected
from i2_m6_motion import split_goal
field=np.load(CHAIN/'field_private.npz')
refs=read(CHAIN/'comparison.json')['chain']
def pairs(i):
    g=goals(refs[i])
    real=field[f'g{i}']
    change=np.flatnonzero((g!=55)&np.r_[True,g[:-1]==55])
    events=boundaries(real)
    for j in change[change<events[0]]:
        if j>0:yield 'approach',j-1,j
    if i<3:return
    for name,(c,j,b) in profile(events).items():
        part=refs[i]['handle'if name=='handle'else 'cube']
        if not part['qualified']:continue
        l=j+np.flatnonzero(g[j:b]==55)[0]
        r=change[(change>l)&(change<min(b,j+45))]
        if len(r)>0:yield 'reclose_'+name,l,r[0]
        # Intentional next closing interval, used only as a comparison.
        # Require at least eight consecutive matching target values.
        for h in change[(change>=b-8)&(change<b+16)]:
            if (g[h:h+8]==(30 if name=='handle'else 5)).all():
                yield 'next_'+name,l,h
                break
# Exact sum of marginal contributions over the six input groups.
def contrast(m,mu,sd,x0,x1):
    dims=[512]*5+[56]
    assert sum(dims)==x0.numel()
    mask=np.arange(64)[:,None]&(1<<np.arange(6))
    take=torch.from_numpy(np.repeat(mask>0,dims,axis=1)).cuda()
    mix=torch.where(take,x1[None],x0[None])
    # Calculate the close margin with identical previous target, 55 mm.
    z=m((mix-mu)/sd,torch.full((len(mix),),2,device='cuda'))
    margin=(z[:,0]-z[:,1:].amax(1)).double().cpu().numpy()
    shares=[]
    for h in range(6):
        terms=[]
        for j in range(64):
            if j&(1<<h):continue
            terms.append((margin[j+(1<<h)]-margin[j])/(6*math.comb(5,j.bit_count())))
        shares.append(sum(terms))
    assert abs(sum(shares)-(margin[-1]-margin[0]))<1e-5
    # Set both direct feature groups of one camera to their earlier values.
    neg=dict(fused=1,external=2+8,wrist=4+16,latest=2+4,change=8+16,states=32,direct_views=2+4+8+16)
    return dict(from_margin=rounded(margin[0]),to_margin=rounded(margin[-1]),
        contribution=list(map(rounded,shares)),after_swap={k:rounded(margin[63-mask])for k,mask in neg.items()})
@torch.inference_mode()
def main():
    validate();setup();audit();cv2.setNumThreads(1)
    prof=copy.deepcopy(next(v for v in PROFILES.values()if v.get('incremental_i2') and v['epoch']==1))
    cp=INC/'epoch015.pt'
    prof.update(epoch=15,updates=6855,checkpoint=str(cp.relative_to(station.parent)),sha256=sha(cp))
    core=CacheCore(prof);net=original();head=selected()
    out=[]
    paths=list(map(Path,sys.argv[2:]))
    for i,a,h in get_logs(paths):
        folder=paths[i].with_suffix('')
        @lru_cache(maxsize=36)
        def rgb(name):
            im=cv2.imread(str(folder/name))
            return np.stack(np.hsplit(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),2))
        tests=list(pairs(i));indices=sorted({j for _,j,k in tests}|{k for _,j,k in tests})
        tokens=[]
        for j in indices:
            obs=h[j]
            images=np.stack([rgb(frame['images']['model'])for frame in obs['window']])
            query=dict(q=obs['q'],state_rows=obs['plan']['state_rows'])
            y=core.predict_window(images,query,obs['history'],list(range(8)))
            assert abs(y[6]-field[f'base{i}'][j])<1e-5
            tokens.append(core.frozen[0].view(8,4,512).clone())
        q=torch.tensor(np.array([h[j]['plan']['state_rows']for j in indices]),device='cuda',dtype=torch.float32)
        # Reproduce archived BF16 matrix sizes. Other windows in a batch
        # are independent and may use a duplicate pad for these probes.
        collected={};cache={}
        for batch in sorted({int(j)//128 for j in indices}):
            size=min(128,len(a)-128*batch)
            ix=[indices.index(j) if j in indices else 0 for j in range(128*batch,128*batch+size)]
            xx=features(net,torch.stack(tokens)[ix],q[ix],False)
            pp=branches(head,xx)
            for j in indices:
                if j//128==batch:collected[j]=xx[j%128];cache[j]=pp[j%128]
        x=torch.stack([collected[j]for j in indices])
        prob=np.stack([cache[j]for j in indices])
        err=float(abs(prob-field[f'chain{i}'][indices]).max())
        assert err<1e-5,err
        # Verify the target at the two unmodified endpoints.
        assert (prob[:,2].argmax(1)==field[f'chain{i}'][indices,2].argmax(1)).all(),err
        for name,j,k in tests:
            r=contrast(*head,x[indices.index(j)],x[indices.index(k)])
            assert r['to_margin']>=0
            out.append(dict(i=i,event=name,dt=int(k-j),max_probability_error=err,**r))
        print(i,len(indices),err)
    dump('features_review.json',out);print('done')
if __name__=='__main__':main()
