"""Choose once by validation episodes, never by the recorded failures."""
from inputs import *
def pred(key,name):
    return dict(np.load(root/f'{key}_{name}.npz'))
def one(k,name):
    a=pred(k,name)
    m=marks[k]
    i=a['ix']
    x,r=fk(state[i,:6])
    xyz=x[:,None]+a['rel'][:,:,:3]@r.transpose(0,2,1)
    true=positions(i[:,None]+np.arange(1,9))
    err=np.linalg.norm(xyz-true,axis=2)
    xy=np.linalg.norm(xyz[:,-1,:2]-true[:,-1,:2],axis=1)
    j=i[:,None]+np.arange(8)
    p=a['closed']
    desired=np.isin(phase(m,j),[1,2,4,5,7])
    close,hold,release=m['close'],m['hold'],m['release']
    cube,stable,_,_,leave=m['second']
    def stats(mask):
        if not mask.any():return [np.nan]*3
        return [float(err[mask,-1].mean()),float(xy[mask].mean()),float((p[mask]==desired[mask]).mean())]
    passage=(i>=cube-48)&(i<cube)
    def event(t,lo,hi,flag):
        flagarr=p.ravel()
        pos=j.ravel()
        hits=pos[1:][(np.diff(pos)==1)&(flagarr[1:]!=flagarr[:-1])&(flagarr[1:]==flag)]
        hits=hits[(hits>lo)&(hits<hi)]
        return int(hits[0]-t) if hits.size else None
    events=[event(release,(close+release)//2,(release+cube)//2,False),
        event(cube,(release+cube)//2,(cube+leave)//2,True),
        event(leave,(cube+leave)//2,(leave+m['push'])//2,False)]
    return dict(n=len(i),all=stats(i>=0),front=stats(i<hold),pull=stats((i>=hold)&(i<release)),
        opening=stats((i>=release-12)&(i<release+24)),cube=stats(passage),
        carry=stats((i>=cube)&(i<leave)),push=stats(i>=m['push']),events=events,
        object_score=float(a['stage'][(i>=stable)&(i<leave),5].mean()))
def evaluate(split,name):
    items=[one(k,name)for k,m in enumerate(marks)if m['split']==split]
    out={k:np.nanmean([v[k]for v in items],axis=0).round(5).tolist()
         for k in ['all','front','pull','opening','cube','carry','push','object_score']}
    out['episodes']={key:sum(int(np.isfinite(v[key][0]))for v in items)for key in ['push','cube','carry','opening','pull','front']}
    out['n']=sum(v['n']for v in items)
    out['events']=[list(v['events'])for v in items]
    out['timing']=[[sum(t is not None for t in row),round(float(np.mean([abs(t)for t in row if t is not None])),3) if any(t is not None for t in row) else None]for row in zip(*out['events'])]
    delay=np.mean([abs(t)if t is not None else 30 for e in out['events']for t in e])
    score=out['cube'][1]+.40*out['all'][0]+.3*out['carry'][0]+.46*delay
    score+=24*(1-out['opening'][2])+16*(1-out['pull'][2])+14*(1-out['carry'][2])
    out['cost']=round(float(score),4)
    return out
if __name__=='__main__':
    if sys.argv[2]=='val':
        grid=rd(root/'grid.json')
        result={name:evaluate('val',name)for name in grid}
        best=min([k for k in grid if k!='old'],key=lambda k:result[k]['cost'])
        save('selected.json',dict(name=best,params=grid[best],validation=result))
        print(best,{k:v['cost']for k,v in result.items()})
    else:
        save('test.json',{k:evaluate('test',k)for k in ('old','candidate')})
